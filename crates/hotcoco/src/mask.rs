//! Pure Rust implementation of COCO mask operations: RLE encoding and decoding, IoU, merge, and area.
//!
//! This is a faithful port of the C `maskApi.c` from pycocotools/cocoapi.
//! The scan-line polygon rasterization and LEB128-like string encoding match
//! the original exactly to ensure metric parity.
//!
//! # Mechanics, not formulas
//!
//! This module owns the RLE *mechanics* — codec, area, `intersection_area`. The
//! IoU *formulas* live in [`crate::primitives::sim`]; [`iou`] and [`bbox_iou`]
//! below are re-exports of them, kept here so `hotcoco::mask::*` keeps mirroring
//! `pycocotools.mask.*`. The re-export is one-way path sugar, never the
//! definition.

use rayon::prelude::*;

use crate::primitives::sim::ForkSafe;

use crate::error::Error;
use crate::primitives::sim::worth_parallel;
use crate::types::Rle;

pub use crate::primitives::sim::{bbox_iou, mask_iou as iou};

/// Total pixel count `h * w`, or an error when it exceeds `u32::MAX`.
///
/// RLE run counts are 32-bit (matching the C `maskApi`), so a mask with more
/// than `u32::MAX` pixels is unrepresentable. Dimensions arrive here straight
/// from untrusted JSON, so the product is taken in `u64` and checked: `h * w` in
/// `u32` overflows to a debug panic and to wrapped garbage in release.
fn checked_hw(h: u32, w: u32) -> crate::error::Result<u32> {
    let hw = h as u64 * w as u64;
    u32::try_from(hw).map_err(|_| {
        Error::InvalidInput(format!(
            "image dimensions {h}x{w} = {hw} pixels exceed u32::MAX (RLE run counts are 32-bit)"
        ))
    })
}

/// Encode a column-major binary mask into RLE.
///
/// `mask` is stored in column-major order (Fortran order): pixel (x, y) is at index `y + h * x`.
/// Any nonzero byte is foreground, so `bool`, `0`/`1`, `0`/`255`, and `int8` `-1` masks
/// all encode the same.
///
/// Errors when `mask.len() != h * w`, or when `h * w` exceeds `u32::MAX`.
pub fn encode(mask: &[u8], h: u32, w: u32) -> crate::error::Result<Rle> {
    let n = checked_hw(h, w)? as usize;
    if mask.len() != n {
        return Err(Error::InvalidInput(format!(
            "encode: mask length {} must equal h*w = {n}",
            mask.len()
        )));
    }

    // Runs alternate background, foreground, background, ... and start with
    // background, so a mask whose first pixel is foreground opens with a 0.
    // The last run ends at the end of the mask, which also makes an empty
    // mask `[0]`, as in maskApi.c.
    let mut counts = Vec::with_capacity(h.min(w) as usize * 2);
    let mut start = 0;
    let mut foreground = false;
    loop {
        let end = if foreground {
            run_end::<true>(mask, start)
        } else {
            run_end::<false>(mask, start)
        };
        // Only the first run can be empty; every later one starts on a byte
        // of its own class. A scan that broke this would never reach `n`.
        debug_assert!(end > start || counts.is_empty(), "empty run at {start}");
        counts.push((end - start) as u32);
        if end == n {
            break;
        }
        start = end;
        foreground = !foreground;
    }

    Ok(Rle { h, w, counts })
}

/// `0x01` in every byte of a word.
const LOW_BITS: u64 = u64::from_le_bytes([0x01; 8]);
/// `0x80` in every byte of a word.
const HIGH_BITS: u64 = u64::from_le_bytes([0x80; 8]);

/// Eight mask bytes as one word, first byte in the low bits on every platform.
#[inline]
fn word(chunk: &[u8]) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(chunk);
    u64::from_le_bytes(bytes)
}

/// Marks the bytes of `x` that would end a run: nonzero bytes in a background
/// run, zero bytes in a foreground run. Only the lowest mark is meaningful,
/// and it is exact.
///
/// The foreground test is the classic has-zero-byte trick,
/// `(x - 0x0101..) & !x & 0x8080..`, which sets the high bit of every zero
/// byte. A borrow out of a zero byte can also mark a `0x01` byte above it, but
/// never one below, so the lowest mark is always the first zero byte.
#[inline]
fn run_ends<const FOREGROUND: bool>(x: u64) -> u64 {
    if FOREGROUND {
        x.wrapping_sub(LOW_BITS) & !x & HIGH_BITS
    } else {
        x
    }
}

/// Where the run starting at `mask[from]` ends: the index of the first byte
/// of the other class, or `mask.len()`.
///
/// Skips 32-byte blocks that lie wholly inside the run — four words, one
/// branch — then finds the end word by word: a marked word's lowest set bit,
/// divided by 8, is the end's offset within it. Against a byte-at-a-time
/// loop this is about 30× faster on typical masks, whose long background runs
/// are almost all skipping, and still 2.5× faster on salt-and-pepper noise,
/// where every run is one byte.
#[inline]
fn run_end<const FOREGROUND: bool>(mask: &[u8], from: usize) -> usize {
    let mut at = from;
    for block in mask[from..].chunks_exact(32) {
        let marks = block
            .chunks_exact(8)
            .fold(0, |acc, w| acc | run_ends::<FOREGROUND>(word(w)));
        if marks != 0 {
            break;
        }
        at += 32;
    }
    let mut words = mask[at..].chunks_exact(8);
    for w in &mut words {
        let marks = run_ends::<FOREGROUND>(word(w));
        if marks != 0 {
            return at + (marks.trailing_zeros() / 8) as usize;
        }
        at += 8;
    }
    let tail = words.remainder();
    at + tail
        .iter()
        .position(|&b| (b != 0) != FOREGROUND)
        .unwrap_or(tail.len())
}

/// Which way a mask's pixels run in memory.
///
/// COCO's runs go down each column, so [`encode`] reads a column-major mask as
/// it lies and [`encode_rows`] reads a row-major one row by row. Both give the
/// same RLE for the same mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Pixel `(x, y)` at `y * w + x`: numpy's C order, as torch stores a mask.
    RowMajor,
    /// Pixel `(x, y)` at `x * h + y`: numpy's Fortran order, as [`encode`] takes it.
    ColumnMajor,
}

/// Encode a row-major binary mask into RLE, given as its rows top to bottom,
/// with no transposed copy: the RLE [`encode`] gives the same mask in
/// column-major order.
///
/// `rows` is each row's `w` bytes — `mask.chunks_exact(w)` for a contiguous
/// buffer, or the rows of a crop of a larger one. Any nonzero byte is
/// foreground, as in [`encode`].
///
/// Down a column, a run ends exactly where a pixel differs from the one above
/// it. So each row is binarized and compared with the row above, eight bytes
/// at a time, and every column where they differ is recorded with the row;
/// the row above the first is background, so a column whose top pixel is
/// foreground records row 0. A row that matches the one above is skipped
/// after one vectorized pass, which is most rows of a typical mask. A
/// counting sort on the column puts the changes in column-major order, and
/// the runs are the gaps between them. The one boundary the rows cannot see
/// is between the bottom of one column and the top of the next: the run in
/// progress carries over when the two pixels match and ends when they differ.
///
/// About 10 µs for a 426×640 val2017 mask on an M1, against about 75 µs for
/// an 8×8 blocked transpose to column-major order followed by [`encode`].
///
/// Errors when `h * w` exceeds `u32::MAX`, as [`encode`] does and before a row
/// is read, when there are not `h` rows, or when a row is not `w` bytes long.
pub fn encode_rows<'a>(
    rows: impl IntoIterator<Item = &'a [u8]>,
    h: u32,
    w: u32,
) -> crate::error::Result<Rle> {
    checked_hw(h, w)?;
    let (rows_expected, w) = (h as usize, w as usize);
    // Both rows are padded to whole words with background that never changes.
    let padded = w.next_multiple_of(8);
    let (mut above, mut row01) = (vec![0u8; padded], vec![0u8; padded]);
    // `(x, y)` where pixel `(x, y)` differs from `(x, y - 1)`, and how many
    // changes each column has, at `per_column[x + 1]`.
    let mut changes: Vec<(u32, u32)> = Vec::with_capacity(2 * w);
    let mut per_column = vec![0usize; w + 1];
    let mut h = 0;
    for row in rows {
        if h == rows_expected {
            return Err(Error::InvalidInput(format!(
                "encode_rows: more than h = {rows_expected} rows"
            )));
        }
        if row.len() != w {
            return Err(Error::InvalidInput(format!(
                "encode_rows: row {h} is {} bytes, expected w = {w}",
                row.len()
            )));
        }
        let mut differs = 0;
        for ((bit, &px), &up) in row01.iter_mut().zip(row).zip(&above) {
            *bit = u8::from(px != 0);
            differs |= *bit ^ up;
        }
        if differs != 0 {
            for (i, (now, up)) in row01.chunks_exact(8).zip(above.chunks_exact(8)).enumerate() {
                let mut d = word(now) ^ word(up);
                while d != 0 {
                    let x = i * 8 + (d.trailing_zeros() / 8) as usize;
                    changes.push((x as u32, h as u32));
                    per_column[x + 1] += 1;
                    d &= d - 1;
                }
            }
        }
        std::mem::swap(&mut above, &mut row01);
        h += 1;
    }
    if h != rows_expected {
        return Err(Error::InvalidInput(format!(
            "encode_rows: {h} rows, expected h = {rows_expected}"
        )));
    }

    // Counting sort on the column, stable, so each column's rows stay in
    // order. `per_column[x]` starts as column `x`'s first slot in `ys` and,
    // used as the write cursor, ends as its last slot plus one.
    for x in 0..w {
        per_column[x + 1] += per_column[x];
    }
    let mut ys = vec![0u32; changes.len()];
    for &(x, y) in &changes {
        let slot = &mut per_column[x as usize];
        ys[*slot] = y;
        *slot += 1;
    }

    // Runs alternate background, foreground, ... from background, so a mask
    // whose first pixel is foreground opens with a 0, as `encode`'s do.
    let mut counts = Vec::with_capacity(changes.len() + 2);
    let (mut last, mut foreground) = (0, false);
    let mut first = 0;
    for x in 0..w {
        let base = x * h;
        let column = &ys[first..per_column[x]];
        first = per_column[x];
        let top = column.first() == Some(&0);
        if top != foreground {
            counts.push((base - last) as u32);
            last = base;
            foreground = top;
        }
        for &y in &column[usize::from(top)..] {
            let at = base + y as usize;
            counts.push((at - last) as u32);
            last = at;
            foreground = !foreground;
        }
    }
    counts.push((h * w - last) as u32);
    Ok(Rle {
        h: h as u32,
        w: w as u32,
        counts,
    })
}

/// How many bytes of mask make one unit of work for [`worth_parallel`]: the
/// scale at which scanning a mask costs about what one item of the crate's
/// per-annotation passes does.
const MASK_BYTES_PER_WORK: usize = 1 << 10;

/// Encode `masks`, each `h × w` and contiguous in `order`, into one RLE each,
/// in order. The masks are encoded in parallel once there is enough of them
/// to pay for it (about 1 MiB of pixels).
///
/// Each result is [`encode`]'s or [`encode_rows`]'s for that mask alone, so a
/// mask of the wrong length is an error in its own place and the others still
/// encode. Every run list is held until the call returns.
pub fn encode_each(
    masks: &[&[u8]],
    h: u32,
    w: u32,
    order: Order,
) -> Vec<crate::error::Result<Rle>> {
    let one = |mask: &&[u8]| match order {
        Order::ColumnMajor => encode(mask, h, w),
        // `encode` owns the length and size checks; a mask of no width has no
        // rows to read, and its RLE is the empty one either way.
        Order::RowMajor if mask.len() != h as usize * w as usize || w == 0 => encode(mask, h, w),
        Order::RowMajor => encode_rows(mask.chunks_exact(w as usize), h, w),
    };
    let bytes = masks.len().saturating_mul(h as usize * w as usize);
    if worth_parallel(bytes / MASK_BYTES_PER_WORK) {
        masks.par_iter().fork_safe().map(one).collect()
    } else {
        masks.iter().map(one).collect()
    }
}

/// A C-order `(h, w, n)` stack, numpy's default layout for a stack of masks,
/// whose masks interleave byte by byte, rewritten as the `n` masks back to
/// back, each column-major: the same stack in Fortran order, ready for
/// [`encode_each`] with [`Order::ColumnMajor`].
///
/// # Errors
///
/// If `stack` is not `h * w * n` bytes.
pub fn to_fortran_stack(stack: &[u8], h: u32, w: u32, n: usize) -> crate::error::Result<Vec<u8>> {
    let (h, w) = (h as usize, w as usize);
    let hw = h * w;
    if hw.checked_mul(n) != Some(stack.len()) {
        return Err(Error::InvalidInput(format!(
            "to_fortran_stack: {} bytes, expected h * w * n = {h} * {w} * {n}",
            stack.len()
        )));
    }
    let mut out = vec![0; stack.len()];
    if out.is_empty() {
        return Ok(out);
    }
    // For each column `x`, the `(h, n)` matrix of `(y, i)` bytes sits at
    // `x * n` with row stride `w * n`, and its transpose belongs at `x * h`
    // with row stride `h * w`: slice `i`'s column `x`.
    for x in 0..w {
        transpose_into(&stack[x * n..], w * n, &mut out[x * h..], hw, h, n);
    }
    Ok(out)
}

/// Write the `rows × cols` byte matrix `src` into `dst` transposed: element
/// `(r, c)`, read from `src[r * src_stride + c]`, lands at
/// `dst[c * dst_stride + r]`.
///
/// Works in 8×8 blocks, eight 8-byte rows in and eight 8-byte columns out, so
/// both sides move a word at a time and the destination's cache lines are
/// reused by the next block down instead of each byte landing on its own
/// line. A stack of C-order masks reads every byte from a different line
/// otherwise, which made it about 7× slower than a Fortran-order stack. The
/// ragged right and bottom edges go byte by byte.
fn transpose_into(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let (rows8, cols8) = (rows - rows % 8, cols - cols % 8);
    for r0 in (0..rows8).step_by(8) {
        for c0 in (0..cols8).step_by(8) {
            let mut block = [0u64; 8];
            for (i, row) in block.iter_mut().enumerate() {
                let at = (r0 + i) * src_stride + c0;
                *row = word(&src[at..at + 8]);
            }
            for (j, col) in transpose_8x8(block).into_iter().enumerate() {
                let at = (c0 + j) * dst_stride + r0;
                dst[at..at + 8].copy_from_slice(&col.to_le_bytes());
            }
        }
        for c in cols8..cols {
            for r in r0..r0 + 8 {
                dst[c * dst_stride + r] = src[r * src_stride + c];
            }
        }
    }
    for r in rows8..rows {
        for c in 0..cols {
            dst[c * dst_stride + r] = src[r * src_stride + c];
        }
    }
}

/// Transpose an 8×8 byte matrix held as eight little-endian rows.
///
/// Three swap rounds, each exchanging the off-diagonal blocks of every
/// diagonal block pair: 4×4 blocks, then 2×2, then single bytes.
fn transpose_8x8(mut m: [u64; 8]) -> [u64; 8] {
    for (shift, mask) in [
        (32, 0x0000_0000_FFFF_FFFF_u64),
        (16, 0x0000_FFFF_0000_FFFF),
        (8, 0x00FF_00FF_00FF_00FF),
    ] {
        let step = shift / 8;
        for i in (0..8).filter(|i| i & step == 0) {
            let t = ((m[i] >> shift) ^ m[i + step]) & mask;
            m[i] ^= t << shift;
            m[i + step] ^= t;
        }
    }
    m
}

/// Decode an RLE to a column-major binary mask of size `h * w`.
pub fn decode(rle: &Rle) -> Vec<u8> {
    let mut mask = vec![0u8; rle.h as usize * rle.w as usize];
    decode_into(rle, &mut mask);
    mask
}

/// [`decode`] into `mask`, `h * w` bytes of background: only the foreground
/// runs are written, and a run past the end stops there.
fn decode_into(rle: &Rle, mask: &mut [u8]) {
    let n = mask.len();
    let mut at = 0usize;
    for (i, &c) in rle.counts.iter().enumerate() {
        let end = at.saturating_add(c as usize).min(n);
        if i % 2 == 1 {
            mask[at..end].fill(1);
        }
        at = end;
    }
}

/// Decode an RLE to a row-major binary mask of size `h * w`: pixel (x, y) at
/// index `x + w * y`, the order numpy's C layout and torch store a mask in.
/// The mirror of [`encode_rows`].
pub fn decode_rows(rle: &Rle) -> Vec<u8> {
    let (h, w) = (rle.h as usize, rle.w as usize);
    let columns = decode(rle);
    let mut rows = vec![0u8; h * w];
    // The column-major mask is a row-major `w × h` matrix, a row per column.
    transpose_into(&columns, h, &mut rows, w, w, h);
    rows
}

/// Decode RLEs of one size into one buffer: the masks back to back, each
/// column-major, which is the `(h, w, n)` Fortran-order array
/// `pycocotools.mask.decode` returns for a list. An empty list is an empty
/// buffer. A large stack decodes in parallel.
///
/// # Errors
///
/// An RLE whose size differs from the first one's, naming it. pycocotools
/// reads the size off the first RLE alone and returns a scrambled or padded
/// array instead. Also a stack too large to address.
pub fn decode_stack(rles: &[Rle]) -> crate::error::Result<Vec<u8>> {
    let Some(first) = rles.first() else {
        return Ok(Vec::new());
    };
    let (h, w) = (first.h, first.w);
    if let Some((i, other)) = rles.iter().enumerate().find(|(_, r)| (r.h, r.w) != (h, w)) {
        return Err(Error::InvalidInput(format!(
            "RLE {i} is {}×{}, but RLE 0 is {h}×{w}; masks in one stack must be the same size",
            other.h, other.w
        )));
    }
    let hw = h as usize * w as usize;
    // Past `isize::MAX` bytes `vec!` panics on the capacity; `vec!` stays,
    // since its zeroed allocation costs no pass over the stack.
    let bytes = hw
        .checked_mul(rles.len())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "{} masks of {h}×{w} are more bytes than one buffer can hold",
                rles.len()
            ))
        })?;
    let mut stack = vec![0u8; bytes];
    if hw == 0 {
        return Ok(stack);
    }
    if worth_parallel(bytes / MASK_BYTES_PER_WORK) {
        stack
            .par_chunks_mut(hw)
            .fork_safe()
            .zip(rles)
            .for_each(|(mask, rle)| decode_into(rle, mask));
    } else {
        for (mask, rle) in stack.chunks_mut(hw).zip(rles) {
            decode_into(rle, mask);
        }
    }
    Ok(stack)
}

/// Decode RLEs of one size into one buffer: the masks back to back, each
/// row-major, which is a C-order `(n, h, w)` array, the layout numpy and
/// torch give a batch of masks. The row-major sibling of [`decode_stack`]:
/// mask `i` is [`decode_rows`] of `rles[i]`. An empty list is an empty
/// buffer. A large stack decodes in parallel.
///
/// # Errors
///
/// An RLE whose size differs from the first one's, naming it, as
/// [`decode_stack`] does. Also a stack too large to address.
pub fn decode_stack_rows(rles: &[Rle]) -> crate::error::Result<Vec<u8>> {
    let Some(first) = rles.first() else {
        return Ok(Vec::new());
    };
    let (h, w) = (first.h, first.w);
    if let Some((i, other)) = rles.iter().enumerate().find(|(_, r)| (r.h, r.w) != (h, w)) {
        return Err(Error::InvalidInput(format!(
            "RLE {i} is {}×{}, but RLE 0 is {h}×{w}; masks in one stack must be the same size",
            other.h, other.w
        )));
    }
    let (h, w) = (h as usize, w as usize);
    let hw = h * w;
    let bytes = hw
        .checked_mul(rles.len())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "{} masks of {h}×{w} are more bytes than one buffer can hold",
                rles.len()
            ))
        })?;
    let mut stack = vec![0u8; bytes];
    if hw == 0 {
        return Ok(stack);
    }
    // The runs go down the columns, so each mask is decoded column-major into
    // `columns` and transposed into its place: a row-major `w × h` matrix, a
    // row per column, as in `decode_rows`. `columns` is reused from one mask
    // to the next, and `decode_into` writes only foreground, so it is cleared.
    let one = |columns: &mut Vec<u8>, (mask, rle): (&mut [u8], &Rle)| {
        columns.fill(0);
        decode_into(rle, columns);
        transpose_into(columns, h, mask, w, w, h);
    };
    if worth_parallel(bytes / MASK_BYTES_PER_WORK) {
        stack
            .par_chunks_mut(hw)
            .fork_safe()
            .zip(rles)
            .for_each_init(|| vec![0u8; hw], one);
    } else {
        let mut columns = vec![0u8; hw];
        for pair in stack.chunks_mut(hw).zip(rles) {
            one(&mut columns, pair);
        }
    }
    Ok(stack)
}

/// Compute the area (number of foreground pixels) of an RLE mask.
///
/// Only sums the odd-indexed runs (which represent 1s).
#[inline]
pub fn area(rle: &Rle) -> u64 {
    counts_area(&rle.counts)
}

/// [`area`] of a run list that is not in an [`Rle`], so a caller holding
/// only the counts does not copy them into one.
#[inline]
fn counts_area(counts: &[u32]) -> u64 {
    counts
        .iter()
        .skip(1)
        .step_by(2)
        .map(|&c| u64::from(c))
        .sum()
}

/// Compute the bounding box `[x, y, w, h]` of an RLE mask.
#[inline]
pub fn to_bbox(rle: &Rle) -> [f64; 4] {
    runs_bbox(&rle.counts, rle.h, rle.w)
}

/// [`to_bbox`] of a run list that is not in an [`Rle`].
fn runs_bbox(counts: &[u32], h: u32, w: u32) -> [f64; 4] {
    if h == 0 || w == 0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut extent = Extent::new(h, w);
    for &count in counts {
        extent.push(count);
    }
    extent.bbox()
}

/// The area and bounding box of a mask, folded one run at a time: the one
/// implementation behind [`to_bbox`] on a run list and
/// [`area_and_bbox_from_string`] on a compressed string. `h` must be nonzero.
struct Extent {
    h: usize,
    /// Column-major index of the next run's first pixel.
    pos: usize,
    foreground: bool,
    area: u64,
    xs: usize,
    xe: usize,
    ys: usize,
    ye: usize,
}

impl Extent {
    fn new(h: u32, w: u32) -> Self {
        Extent {
            h: h as usize,
            pos: 0,
            foreground: false,
            area: 0,
            xs: w as usize,
            xe: 0,
            ys: h as usize,
            ye: 0,
        }
    }

    #[inline]
    fn push(&mut self, count: u32) {
        let c = count as usize;
        // Skip zero-length foreground runs: they contribute no pixels, and
        // `pos + c - 1` below would underflow on one (untrusted RLE strings can
        // legally decode to zero-length runs).
        if self.foreground && c > 0 {
            let h = self.h;
            self.area += u64::from(count);
            let (x1, y1) = (self.pos / h, self.pos % h);
            let end = self.pos + c - 1; // last pixel (inclusive)
            let (x2, y2) = (end / h, end % h);
            self.xs = self.xs.min(x1);
            self.xe = self.xe.max(x2 + 1);
            self.ys = self.ys.min(y1);
            self.ye = self.ye.max(y2 + 1);
            // A run that spans columns covers every row in between.
            if x1 != x2 {
                self.ys = 0;
                self.ye = h;
            }
        }
        self.pos += c;
        self.foreground = !self.foreground;
    }

    fn bbox(&self) -> [f64; 4] {
        if self.area == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        [
            self.xs as f64,
            self.ys as f64,
            (self.xe - self.xs) as f64,
            (self.ye - self.ys) as f64,
        ]
    }
}

/// What the mask IoU kernel needs of one mask, from one walk of its runs.
pub(crate) struct MaskStats {
    /// [`area`].
    pub(crate) area: u64,
    /// The half-open range of columns the foreground spans, `None` for an
    /// empty mask. Two masks whose spans are apart share no pixel — the span
    /// covers every foreground pixel — so their [`intersection_area`] is 0
    /// without walking either.
    pub(crate) columns: Option<(usize, usize)>,
    /// Whether the runs end within `h * w`, as every decoded or encoded mask's
    /// do: then [`intersection_within`] is its [`intersection_area`].
    pub(crate) within: bool,
}

/// [`MaskStats`] of a mask.
pub(crate) fn mask_stats(rle: &Rle) -> MaskStats {
    let h = rle.h as usize;
    let (mut pos, mut area) = (0usize, 0u64);
    let (mut first, mut end) = (None, 0usize);
    for (i, &count) in rle.counts.iter().enumerate() {
        let c = count as usize;
        if i % 2 == 1 && c > 0 {
            area += u64::from(count);
            first.get_or_insert(pos);
            end = pos + c;
        }
        pos += c;
    }
    let columns = match first {
        Some(first) if h > 0 => Some((first / h, (end - 1) / h + 1)),
        _ => None,
    };
    let hw = (rle.h as u64) * (rle.w as u64);
    MaskStats {
        area,
        columns,
        within: pos as u64 <= hw,
    }
}

/// Whether two [`MaskStats::columns`] spans share a column.
pub(crate) fn columns_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
        _ => false,
    }
}

/// Merge multiple RLE masks with union (intersect=false) or intersection (intersect=true).
///
/// Errors when the masks do not all share the same dimensions (the result
/// would silently be stamped with the first mask's dims), or when `h * w`
/// exceeds `u32::MAX`.
pub fn merge(rles: &[Rle], intersect: bool) -> crate::error::Result<Rle> {
    if rles.is_empty() {
        return Ok(Rle {
            h: 0,
            w: 0,
            counts: vec![0],
        });
    }

    let h = rles[0].h;
    let w = rles[0].w;
    checked_hw(h, w)?;
    if let Some(bad) = rles[1..].iter().find(|r| r.h != h || r.w != w) {
        return Err(Error::InvalidInput(format!(
            "merge: mismatched RLE dimensions — first mask is {h}x{w}, another is {}x{}",
            bad.h, bad.w
        )));
    }

    if rles.len() == 1 {
        return Ok(rles[0].clone());
    }

    // Merge pairwise
    let mut result = rles[0].clone();
    for rle in &rles[1..] {
        result = merge_two(&result, rle, intersect);
    }
    // Ensure h/w stay correct
    result.h = h;
    result.w = w;
    Ok(result)
}

/// Merge two RLE masks using a two-pointer walk over both run streams.
///
/// At each step, consumes the shorter remaining run from either stream,
/// combining the current foreground/background values with AND (intersect=true)
/// or OR (intersect=false). Runs of equal output value are coalesced.
fn merge_two(a: &Rle, b: &Rle, intersect: bool) -> Rle {
    let h = a.h;
    let w = a.w;
    let n = (h as u64) * (w as u64);

    let mut counts = Vec::with_capacity(a.counts.len() + b.counts.len());
    let mut ca = 0u64; // remaining in current run of a
    let mut cb = 0u64; // remaining in current run of b
    let mut va = false; // current value of a
    let mut vb = false; // current value of b
    let mut ai = 0usize; // index in a.counts
    let mut bi = 0usize; // index in b.counts
    let mut total = 0u64;

    let mut v_prev: Option<bool> = None;

    while total < n {
        // Refill a (skip 0-length runs)
        while ca == 0 && ai < a.counts.len() {
            ca = a.counts[ai] as u64;
            va = ai % 2 == 1;
            ai += 1;
        }
        // Refill b (skip 0-length runs)
        while cb == 0 && bi < b.counts.len() {
            cb = b.counts[bi] as u64;
            vb = bi % 2 == 1;
            bi += 1;
        }
        // A stream whose counts sum to less than `h * w` is exhausted here; its
        // remaining pixels are background, exactly as `decode` zero-fills them.
        // Without this reset the last run's value would leak over the tail.
        if ca == 0 {
            va = false;
        }
        if cb == 0 {
            vb = false;
        }

        let step = if ca > 0 && cb > 0 {
            ca.min(cb)
        } else if ca > 0 {
            ca
        } else if cb > 0 {
            cb
        } else {
            break;
        };
        // The output represents exactly `n` pixels; cap the step so run counts
        // (including coalesced sums) stay within `n ≤ u32::MAX` even when an
        // unvalidated input's counts over-run its own `h * w`.
        let step = step.min(n - total);

        let v = if intersect { va && vb } else { va || vb };

        match v_prev {
            Some(prev) if prev == v => {
                // Extend the last run
                if let Some(last) = counts.last_mut() {
                    debug_assert!(u32::try_from(step).is_ok(), "RLE run exceeds u32::MAX");
                    *last += step as u32;
                }
            }
            _ => {
                // If we need to start with 1 but there's no leading 0 run, add a 0-length run
                if counts.is_empty() && v {
                    counts.push(0);
                }
                debug_assert!(u32::try_from(step).is_ok(), "RLE run exceeds u32::MAX");
                counts.push(step as u32);
            }
        }
        v_prev = Some(v);

        if ca > 0 {
            ca -= step;
        }
        if cb > 0 {
            cb -= step;
        }
        total += step;
    }

    if counts.is_empty() {
        debug_assert!(u32::try_from(n).is_ok(), "RLE total pixels exceed u32::MAX");
        counts.push(n as u32);
    }

    Rle { h, w, counts }
}

/// Compute the intersection area of two RLE masks without allocating.
///
/// Walks both RLE streams simultaneously (same logic as `merge_two` with intersect=true)
/// but only accumulates the count where both masks are foreground.
///
/// RLE *mechanics* — the IoU formula built on it lives in
/// [`crate::primitives::sim::mask_iou`].
#[inline]
pub(crate) fn intersection_area(a: &Rle, b: &Rle) -> u64 {
    let n = (a.h as u64) * (a.w as u64);
    let mut ca = 0u64;
    let mut cb = 0u64;
    let mut va = false;
    let mut vb = false;
    let mut ai = 0usize;
    let mut bi = 0usize;
    let mut total = 0u64;
    let mut count = 0u64;

    while total < n {
        // Advance past 0-length runs
        while ca == 0 && ai < a.counts.len() {
            ca = a.counts[ai] as u64;
            va = ai % 2 == 1;
            ai += 1;
        }
        while cb == 0 && bi < b.counts.len() {
            cb = b.counts[bi] as u64;
            vb = bi % 2 == 1;
            bi += 1;
        }
        // A stream whose counts sum to less than `h * w` is exhausted here, and
        // its tail is background (see `merge_two`), so nothing past this point
        // can be in the intersection.
        if ca == 0 || cb == 0 {
            break;
        }

        let step = ca.min(cb);
        if va && vb {
            count += step;
        }
        ca -= step;
        cb -= step;
        total += step;
    }

    count
}

/// [`intersection_area`] of two masks whose runs both end within `h * w`
/// ([`MaskStats::within`]): their foreground runs as position intervals,
/// merged two-pointer, the overlap of each pair added. Half the items of the
/// run-by-run walk — background runs only move a position — and no branch
/// on which stream to advance past a zero-length run. For runs that end
/// within `h * w` the two walks count the same pixels; past it the run-by-run
/// walk counts the whole step that crosses the end, which is why only masks
/// that stay within it come here.
pub(crate) fn intersection_within(a: &Rle, b: &Rle) -> u64 {
    let (mut fa, mut fb) = (
        ForegroundRuns::new(&a.counts),
        ForegroundRuns::new(&b.counts),
    );
    let (mut x, mut y) = (fa.next(), fb.next());
    let mut count = 0u64;
    while let (Some((xs, xe)), Some((ys, ye))) = (x, y) {
        let (lo, hi) = (xs.max(ys), xe.min(ye));
        if lo < hi {
            count += hi - lo;
        }
        if xe <= ye {
            x = fa.next();
        } else {
            y = fb.next();
        }
    }
    count
}

/// A run list's foreground runs as half-open position intervals, in order,
/// zero-length ones left out.
struct ForegroundRuns<'a> {
    counts: &'a [u32],
    /// The next background run's index.
    i: usize,
    /// Where it starts.
    pos: u64,
}

impl<'a> ForegroundRuns<'a> {
    fn new(counts: &'a [u32]) -> Self {
        ForegroundRuns {
            counts,
            i: 0,
            pos: 0,
        }
    }
}

impl Iterator for ForegroundRuns<'_> {
    type Item = (u64, u64);

    #[inline]
    fn next(&mut self) -> Option<(u64, u64)> {
        while let [background, foreground, ..] = self.counts[self.i..] {
            let start = self.pos + u64::from(background);
            let end = start + u64::from(foreground);
            self.i += 2;
            self.pos = end;
            if end > start {
                return Some((start, end));
            }
        }
        None
    }
}

/// `base + s * t`, rounded the way the pycocotools wheel for this architecture
/// rounds it: one fused multiply-add on arm64, two roundings everywhere else.
/// See the comment in [`fr_poly`] for why the choice is per-target.
#[inline]
fn interp(s: f64, t: f64, base: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        s.mul_add(t, base)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        s * t + base
    }
}

/// Convert a polygon (flat list of `[x0, y0, x1, y1, ...]`) to RLE.
///
/// Faithful port of `rleFrPoly` from maskApi.c.
/// Uses upsampling by 5x, Bresenham-like edge walking, y-boundary detection,
/// and differential RLE encoding — exactly matching the C implementation.
///
/// Boundary pixels round the way the pycocotools wheel for the same
/// architecture rounds them: the edge interpolation is one fused multiply-add on
/// arm64 and two roundings on x86-64, because that is what the C compiler emits
/// for each. A mask can therefore differ by a boundary pixel between an arm64
/// and an x86-64 machine — exactly as pycocotools' own output does.
///
/// Errors when `h * w` exceeds `u32::MAX`. Vertices far outside the image are
/// kept where they are, so edge slopes match the reference; the boundary walk
/// skips the stretches that cannot reach the image, so its cost is bounded by
/// the image size rather than the polygon's. Only coordinates beyond ±2²²
/// pixels are clamped, where maskApi.c's own integer arithmetic overflows.
pub fn fr_poly(xy: &[f64], h: u32, w: u32) -> crate::error::Result<Rle> {
    let hw = checked_hw(h, w)?;
    Ok(POLY_SCRATCH.with(|s| fr_poly_impl(&mut s.borrow_mut(), xy, h, w, hw)))
}

/// Reusable buffers for [`fr_poly`]'s three rasterization stages.
///
/// Every field is scratch — cleared on entry, meaningless after return. Only
/// the `counts` vector of the produced [`Rle`] is allocated per call, because
/// it is the value handed back. Rasterizing a val2017 segm run makes ~10⁵
/// `fr_poly` calls from rayon workers, and the five buffers below were five
/// mallocs each against one process-wide allocator lock; per-thread reuse
/// leaves each buffer sized for the largest polygon its thread has seen
/// (kilobytes) and takes the rasterizer off the lock entirely.
#[derive(Default)]
struct PolyScratch {
    x_int: Vec<i32>,
    y_int: Vec<i32>,
    u: Vec<i32>,
    v: Vec<i32>,
    a: Vec<u32>,
}

thread_local! {
    static POLY_SCRATCH: std::cell::RefCell<PolyScratch> =
        std::cell::RefCell::new(PolyScratch::default());
}

fn fr_poly_impl(scratch: &mut PolyScratch, xy: &[f64], h: u32, w: u32, hw: u32) -> Rle {
    let k = xy.len() / 2;
    if k < 3 {
        return Rle {
            h,
            w,
            counts: vec![hw],
        };
    }

    // Stage 1: upsample the vertices by `SCALE` and walk each edge.
    //
    // Untrusted coordinates like ±1e9 would overflow the i32 edge subtractions
    // in the walk (a debug panic), so vertices are clamped to ±2²² pixels — far
    // beyond any real annotation, and the bound that keeps every edge length
    // inside i32. pycocotools' `(int)` cast is undefined behavior past i32
    // anyway. Float-to-int casts saturate and NaN casts to 0, so no coordinate
    // value can panic here. The clamp is the only place a vertex moves: the walk
    // bounds its own length by the image (see `walk_edge`), not by bending
    // edges, so every polygon inside the ceiling rasterizes like the reference.
    const MAX_ABS_UPSAMPLED: f64 = SCALE * (1u32 << 22) as f64;
    let x_int = &mut scratch.x_int;
    let y_int = &mut scratch.y_int;
    x_int.clear();
    y_int.clear();
    for j in 0..k {
        let up = |c: f64| (SCALE * c + 0.5).clamp(-MAX_ABS_UPSAMPLED, MAX_ABS_UPSAMPLED) as i32;
        x_int.push(up(xy[j * 2]));
        y_int.push(up(xy[j * 2 + 1]));
    }
    // Close the polygon by repeating the first vertex
    x_int.push(x_int[0]);
    y_int.push(y_int[0]);

    let u = &mut scratch.u;
    let v = &mut scratch.v;
    u.clear();
    v.clear();
    let bands = Bands::new(h, w);
    for j in 0..k {
        walk_edge(
            (x_int[j], y_int[j]),
            (x_int[j + 1], y_int[j + 1]),
            &bands,
            u,
            v,
        );
    }

    boundary_to_rle(u, v, &mut scratch.a, h, w, hw)
}

/// `rleFrPoly`'s upsampling factor.
const SCALE: f64 = 5.0;

/// The upsampled coordinate ranges outside which a boundary point cannot change
/// [`boundary_to_rle`]'s output, inclusive.
///
/// Stage 2 emits a crossing for consecutive points `(u₀, v₀) → (u₁, v₁)` with
/// `u₀ ≠ u₁` only when the crossed boundary `min(u₀, u₁)` (or `u₁ − 1` when
/// rising) is `5·xd + 2` for a column `xd` in `0..w` — so only in
/// `[2, 5w − 3]`. A point outside `[−5, 5w + 5]` is more than two steps past
/// that range, and consecutive points are at most two apart in `u` (one along
/// an edge, one more where `(int)(x + 0.5)` truncates a negative vertex toward
/// zero), so no pair touching it crosses, and dropping a run of such points
/// joins two points that cross nothing either. `v` never gates a crossing — it
/// only places it, clamped to row `0` at or below `v = 2` and to row `h` at or above
/// `v = 5h + 2` — so points beyond `[−5, 5h + 5]` matter only through their
/// `u`: one point per distinct `u` reproduces every crossing they make.
struct Bands {
    u: (i64, i64),
    v: (i64, i64),
}

impl Bands {
    fn new(h: u32, w: u32) -> Self {
        let band = |extent: u32| (-(SCALE as i64), SCALE as i64 * (i64::from(extent) + 1));
        Bands {
            u: band(w),
            v: band(h),
        }
    }
}

/// The first `t` in `lo..hi` for which `pred` holds, or `hi` if none does.
/// `pred` must be monotone over the range: false, then true.
fn first_true(mut lo: i32, mut hi: i32, pred: impl Fn(i32) -> bool) -> i32 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Stage 1 for one edge: append its upsampled boundary points to `u`/`v`,
/// minus the points [`Bands`] proves cannot change the mask.
///
/// The points are maskApi.c's — `t` steps along the longer axis and the other
/// coordinate is interpolated with [`interp`] — and so are their values; only
/// which of them are materialized differs. A vertex at `x = 10⁶` on a 640 px
/// image is a five-million-point edge in maskApi.c and a few thousand here.
/// Both coordinates are monotone in `t` along one edge (a rounded linear
/// function), which is what lets the band edges and the `u`-steps be found by
/// bisection instead of by walking.
fn walk_edge(
    start: (i32, i32),
    end: (i32, i32),
    bands: &Bands,
    u: &mut Vec<i32>,
    v: &mut Vec<i32>,
) {
    let ((mut xs, mut ys), (mut xe, mut ye)) = (start, end);
    let dx = (xe - xs).unsigned_abs() as i32;
    let dy = (ys - ye).unsigned_abs() as i32;
    // If the edge runs "backwards" (right-to-left or bottom-to-top), flip the
    // direction so `t` always steps forward, then reverse the traversal order.
    let flip = (dx >= dy && xs > xe) || (dx < dy && ys > ye);
    if flip {
        std::mem::swap(&mut xs, &mut xe);
        std::mem::swap(&mut ys, &mut ye);
    }
    let x_major = dx >= dy;
    let len = if x_major { dx } else { dy };
    // Slope of the minor axis per step along the major axis
    let s: f64 = match (x_major, len) {
        (_, 0) => 0.0,
        (true, _) => (ye - ys) as f64 / dx as f64,
        (false, _) => (xe - xs) as f64 / dy as f64,
    };
    // `interp`, not a bare `base + s * t`, reproduces the reference's
    // arithmetic *per architecture*. maskApi.c writes `(int)(ys+s*t+.5)`;
    // whether the compiler fuses `s*t+ys` into one FMA (one rounding) or
    // leaves it as two roundings depends on the target: arm64 has an FMA
    // instruction and clang/gcc contract by default there, while the x86_64
    // wheels on PyPI are built for baseline x86-64, which has none. Rust never
    // contracts implicitly, so a single fixed choice matches one platform's
    // pycocotools and disagrees with the other's on boundary pixels (~2 of 400
    // random polygons — the first v1.0.0 tag failed CI on Linux for exactly
    // this after passing on an arm64 Mac). This path builds every segm GT
    // mask, so mirroring the platform is what keeps segmentation parity exact
    // wherever hotcoco and pycocotools are compared on the same machine.
    let at = |t: i32| -> (i32, i32) {
        if x_major {
            (t + xs, (interp(s, t as f64, ys as f64) + 0.5) as i32)
        } else {
            ((interp(s, t as f64, xs as f64) + 0.5) as i32, t + ys)
        }
    };

    // The `t` range whose `u` lies in the band, as a half-open `[lo, hi)`.
    // `key` turns a falling `u` into a rising one so one bisection serves both.
    let (u0, u1) = (at(0).0, at(len).0);
    let key = |t: i32| -> i64 {
        let ut = i64::from(at(t).0);
        if u1 >= u0 { ut } else { -ut }
    };
    let (band_lo, band_hi) = if u1 >= u0 {
        bands.u
    } else {
        (-bands.u.1, -bands.u.0)
    };
    let lo = first_true(0, len + 1, |t| key(t) >= band_lo);
    let hi = first_true(lo, len + 1, |t| key(t) > band_hi);

    // Inside `[v_in_lo, v_in_hi)` every point is kept; outside it, one point
    // per distinct `u`. An x-major edge keeps everything: `u = t + xs` is
    // already one point per `u`. A y-major edge has `v = t + ys`, so the
    // range is where `v` lies in its band.
    let (v_in_lo, v_in_hi) = if x_major {
        (lo, hi)
    } else {
        let clip = |t: i64| t.clamp(i64::from(lo), i64::from(hi)) as i32;
        (
            clip(bands.v.0 - i64::from(ys)),
            clip(bands.v.1 - i64::from(ys) + 1),
        )
    };
    let first = u.len();
    let mut t = lo;
    while t < hi {
        let (ut, vt) = at(t);
        u.push(ut);
        v.push(vt);
        t = if (v_in_lo..v_in_hi).contains(&t) {
            t + 1
        } else {
            let run_end = if t < v_in_lo { v_in_lo } else { hi };
            first_true(t + 1, run_end, |t2| at(t2).0 != ut)
        };
    }
    if flip {
        u[first..].reverse();
        v[first..].reverse();
    }
}

/// Stages 2 and 3 of `rleFrPoly`: turn the upsampled boundary `u`/`v` into the
/// RLE of the polygon's interior. `a` is scratch.
fn boundary_to_rle(u: &[i32], v: &[i32], a: &mut Vec<u32>, h: u32, w: u32, hw: u32) -> Rle {
    let h_s = h as i64;
    let w_s = w as i64;

    // Stage 2: Detect column transitions (x-boundary crossings) in the upsampled
    // boundary, downsample back to original resolution, and convert directly to
    // column-major flat indices (skipping intermediate bx/by storage).
    let m = u.len();
    a.clear();
    a.reserve(m);

    for j in 1..m {
        // Only process points where the x-coordinate changed (column crossing)
        if u[j] != u[j - 1] {
            // Determine which column boundary was crossed and downsample
            let xd_raw = if u[j] < u[j - 1] { u[j] } else { u[j] - 1 };
            let xd: f64 = (xd_raw as f64 + 0.5) / SCALE - 0.5;
            // Skip if this doesn't land on an integer column boundary within image bounds
            if xd != xd.floor() || xd < 0.0 || xd > (w_s - 1) as f64 {
                continue;
            }
            // Downsample the y-coordinate and clamp to image bounds
            let yd_raw = if v[j] < v[j - 1] { v[j] } else { v[j - 1] };
            let mut yd: f64 = (yd_raw as f64 + 0.5) / SCALE - 0.5;
            if yd < 0.0 {
                yd = 0.0;
            } else if yd > h_s as f64 {
                yd = h_s as f64;
            }
            yd = yd.ceil();
            // Convert (column, row) directly to column-major flat index
            a.push((xd as u32) * h + (yd as u32));
        }
    }

    // Stage 3: Sort flat indices, compute successive differences to get run lengths,
    // then merge any zero-length runs (which arise when two boundary points land on
    // the same pixel).
    // Sentinel: total pixel count marks the end of the mask
    a.push(hw);
    a.sort_unstable();

    // Convert sorted positions to run lengths via successive differences
    let mut prev: u32 = 0;
    for val in a.iter_mut() {
        let t = *val;
        *val = t - prev;
        prev = t;
    }

    // Merge zero-length runs (two boundary points at the same position cancel out)
    let mut counts: Vec<u32> = Vec::with_capacity(a.len());
    let mut i = 0;
    if !a.is_empty() {
        counts.push(a[0]);
        i = 1;
    }
    while i < a.len() {
        if a[i] > 0 {
            counts.push(a[i]);
            i += 1;
        } else {
            i += 1; // skip zero
            if i < a.len() {
                if let Some(last) = counts.last_mut() {
                    *last += a[i];
                }
                i += 1;
            }
        }
    }

    Rle { h, w, counts }
}

/// Convert a bounding box `[x, y, w, h]` to an RLE mask.
///
/// The box's four corners are rasterized as a polygon through [`fr_poly`], as
/// pycocotools' `rleFrBbox` does, so a box and the equivalent polygon produce
/// the same pixels. That matters for fractional boxes: filling
/// `floor(x)..ceil(x + w)` analytically rounds every edge outward and gives
/// `[0.5, 0.5, 2, 2]` an area of 9 where the reference gives 4 — and inside
/// an evaluation a box-only ground truth took that path while the detection
/// it was meant to match went through `fr_poly`, so identical fractional
/// boxes scored IoU 4/9 against each other.
///
/// Errors when `h * w` exceeds `u32::MAX`. Non-finite or far out-of-range
/// coordinates are handled as [`fr_poly`] handles them.
pub fn fr_bbox(bb: &[f64; 4], h: u32, w: u32) -> crate::error::Result<Rle> {
    fr_poly(&crate::types::Segmentation::rect_corners(bb), h, w)
}

/// Compress an RLE into the LEB128-like string format used by COCO.
///
/// This matches the `rleToString` function in maskApi.c exactly,
/// including delta encoding for indices > 2 (stride-2 differencing).
pub fn rle_to_string(rle: &Rle) -> String {
    let mut s = String::with_capacity(rle.counts.len() * 3);
    for (i, &cnt) in rle.counts.iter().enumerate() {
        // maskApi.c: x = (long) cnts[i]; if(i>2) x -= (long) cnts[i-2];
        let x = if i > 2 {
            (cnt as i64).wrapping_sub(rle.counts[i - 2] as i64)
        } else {
            cnt as i64
        };
        rle_encode_i64(&mut s, x);
    }
    s
}

/// [`rle_to_string`] in a string of exactly its length: the characters are
/// counted first, so a string kept for long holds no spare capacity and is
/// never reallocated to shed it.
pub(crate) fn rle_to_boxed_str(rle: &Rle) -> Box<str> {
    let delta = |i: usize, cnt: u32| {
        if i > 2 {
            i64::from(cnt).wrapping_sub(i64::from(rle.counts[i - 2]))
        } else {
            i64::from(cnt)
        }
    };
    let len = (rle.counts.iter().enumerate())
        .map(|(i, &cnt)| encoded_len(delta(i, cnt)))
        .sum();
    let mut s = String::with_capacity(len);
    for (i, &cnt) in rle.counts.iter().enumerate() {
        rle_encode_i64(&mut s, delta(i, cnt));
    }
    debug_assert_eq!(s.len(), len);
    s.into_boxed_str()
}

/// Encode a single (possibly negative) value to the COCO LEB128-like format.
///
/// From maskApi.c `rleToString`:
/// ```c
/// c = x & 0x1f; x >>= 5;
/// more = (c & 0x10) ? x != -1 : x != 0;
/// if(more) c |= 0x20; c += 48; *s++ = c;
/// ```
fn rle_encode_i64(s: &mut String, mut x: i64) {
    loop {
        let c = (x & 0x1f) as u8;
        x >>= 5;
        let more = if c & 0x10 != 0 { x != -1 } else { x != 0 };
        let mut c = c;
        if more {
            c |= 0x20;
        }
        c += 48;
        s.push(c as char);
        if !more {
            break;
        }
    }
}

/// Decompress a COCO LEB128-like string back to an RLE.
///
/// Matches `rleFrString` from maskApi.c, including stride-2 delta
/// accumulation for indices > 2.
///
/// Returns an error if the decoded counts sum exceeds `h * w`.
pub fn rle_from_string(s: &str, h: u32, w: u32) -> crate::error::Result<Rle> {
    // Every run takes at least one character, so `s.len()` bounds the run
    // count. Capped at `h * w + 1`, the most runs a mask can hold, so a long
    // malformed string cannot reserve more than its mask could need.
    let max_runs = (h as usize).saturating_mul(w as usize).saturating_add(1);
    let mut counts = Vec::with_capacity(s.len().min(max_runs));
    fr_string_runs(s, h, w, |count| counts.push(count))?;
    Ok(Rle { h, w, counts })
}

/// [`rle_from_string`], and whether `s` is the string [`rle_to_string`]
/// writes for the runs it decodes to, without writing it: a value's
/// characters are fixed by the value and their number, so `s` is that string
/// exactly when every run took as few characters as the encoder uses.
pub(crate) fn rle_from_string_written(
    s: &str,
    h: u32,
    w: u32,
) -> crate::error::Result<(Rle, bool)> {
    let max_runs = (h as usize).saturating_mul(w as usize).saturating_add(1);
    let mut counts: Vec<u32> = Vec::with_capacity(s.len().min(max_runs));
    let mut written = true;
    fr_string_runs_sized(s, h, w, |count, chars| {
        let m = counts.len();
        // The value the encoder writes: the run, or after the third its
        // difference from the run two before.
        let x = if m > 2 {
            i64::from(count).wrapping_sub(i64::from(counts[m - 2]))
        } else {
            i64::from(count)
        };
        written &= chars == encoded_len(x);
        counts.push(count);
    })?;
    Ok((Rle { h, w, counts }, written))
}

/// How many characters [`rle_encode_i64`] writes for `x`.
fn encoded_len(mut x: i64) -> usize {
    let mut n = 1;
    loop {
        let c = x & 0x1f;
        x >>= 5;
        let more = if c & 0x10 != 0 { x != -1 } else { x != 0 };
        if !more {
            return n;
        }
        n += 1;
    }
}

/// The area of the RLE a compressed `counts` string encodes, without
/// decoding it into a run list first.
///
/// Equal to `area(&rle_from_string(s, h, w)?)`, and fails on exactly the
/// strings `rle_from_string` rejects. Use it when the area is all you need —
/// `pycocotools.mask.area` on an RLE dict, say — since it skips allocating
/// and filling the counts vector.
pub fn area_from_string(s: &str, h: u32, w: u32) -> crate::error::Result<u64> {
    let mut area = 0u64;
    let mut foreground = false;
    fr_string_runs(s, h, w, |count| {
        if foreground {
            area += u64::from(count);
        }
        foreground = !foreground;
    })?;
    Ok(area)
}

/// The area and bounding box `[x, y, w, h]` of the RLE a compressed `counts`
/// string encodes, in one pass and without decoding it into a run list first.
///
/// Equal to `(area(&rle), to_bbox(&rle))` for `rle = rle_from_string(s, h, w)?`,
/// and fails on exactly the strings `rle_from_string` rejects. When the area
/// is all you need, [`area_from_string`] is cheaper.
pub fn area_and_bbox_from_string(s: &str, h: u32, w: u32) -> crate::error::Result<(u64, [f64; 4])> {
    if h == 0 || w == 0 {
        // `to_bbox`'s empty box. Any foreground pixel overruns a 0-pixel mask,
        // so the area is 0 or the string is rejected.
        return Ok((area_from_string(s, h, w)?, [0.0; 4]));
    }
    let mut extent = Extent::new(h, w);
    fr_string_runs(s, h, w, |count| extent.push(count))?;
    Ok((extent.area, extent.bbox()))
}

/// [`area_and_bbox_from_string`] for the runs a string decodes to: the same
/// fold over the same runs, so the same numbers. The runs fit the canvas.
pub(crate) fn area_and_bbox_of_runs(counts: &[u32], h: u32, w: u32) -> (u64, [f64; 4]) {
    if h == 0 || w == 0 {
        return (counts_area(counts), [0.0; 4]);
    }
    let mut extent = Extent::new(h, w);
    for &count in counts {
        extent.push(count);
    }
    (extent.area, extent.bbox())
}

/// Check that a run list fits an `h × w` mask: an error when the runs sum past
/// `h * w`, with the message [`rle_from_string`] gives for a compressed string
/// that does.
///
/// Runs that stop short of `h * w` pass. The pixels they leave out are
/// background, as `pycocotools.mask.decode` reads them.
pub fn check_counts(counts: &[u32], h: u32, w: u32) -> crate::error::Result<()> {
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let hw = u64::from(h) * u64::from(w);
    if total > hw {
        return Err(FrStringError::Overrun { total, hw }.into());
    }
    Ok(())
}

/// One RLE in either of COCO's spellings, borrowed from wherever it is held:
/// a compressed `counts` string or a run list, with the mask's `h` and `w`.
///
/// The one owner of what both spellings mean. A
/// [`Segmentation`](crate::types::Segmentation) RLE
/// ([`Segmentation::rle_ref`](crate::types::Segmentation::rle_ref)) and an RLE
/// dict read from Python both become one of these, so the area, box, and run
/// list of either spelling come from one place. Every method validates as
/// [`rle_from_string`] does: a string that does not decode, or runs that sum
/// past `h * w` ([`check_counts`]), is an error.
#[derive(Clone, Copy, Debug)]
pub enum RleRef<'a> {
    /// The LEB128-like `counts` string of a compressed RLE.
    Compressed { counts: &'a str, h: u32, w: u32 },
    /// The run list of an uncompressed RLE.
    Runs { counts: &'a [u32], h: u32, w: u32 },
}

impl RleRef<'_> {
    /// The foreground pixel count, read straight off either spelling.
    pub fn area(self) -> crate::error::Result<u64> {
        match self {
            RleRef::Compressed { counts, h, w } => area_from_string(counts, h, w),
            RleRef::Runs { counts, h, w } => {
                check_counts(counts, h, w)?;
                Ok(counts_area(counts))
            }
        }
    }

    /// The bounding box `[x, y, w, h]`, as [`to_bbox`] gives it.
    pub fn to_bbox(self) -> crate::error::Result<[f64; 4]> {
        self.area_and_bbox().map(|(_, bbox)| bbox)
    }

    /// The area and the bounding box, from one pass over a compressed string
    /// ([`area_and_bbox_from_string`]).
    pub fn area_and_bbox(self) -> crate::error::Result<(u64, [f64; 4])> {
        match self {
            RleRef::Compressed { counts, h, w } => area_and_bbox_from_string(counts, h, w),
            RleRef::Runs { counts, h, w } => {
                check_counts(counts, h, w)?;
                Ok((counts_area(counts), runs_bbox(counts, h, w)))
            }
        }
    }

    /// The run list, as an owned [`Rle`].
    pub fn to_rle(self) -> crate::error::Result<Rle> {
        match self {
            RleRef::Compressed { counts, h, w } => rle_from_string(counts, h, w),
            RleRef::Runs { counts, h, w } => {
                check_counts(counts, h, w)?;
                Ok(Rle {
                    h,
                    w,
                    counts: counts.to_vec(),
                })
            }
        }
    }
}

/// [`RleRef::area`] of every RLE, in order. Each mask decodes on its own, so a
/// batch past the crate's fan-out threshold decodes in parallel.
pub fn areas(rles: &[RleRef<'_>]) -> Vec<crate::error::Result<u64>> {
    each(rles, |rle| rle.area())
}

/// [`areas`] of compressed strings still held as bytes, each checked as UTF-8
/// on the worker that decodes it, for a caller that would otherwise check
/// every string on one thread first. The outer error is the UTF-8 check's,
/// the inner one the decode's.
#[doc(hidden)]
pub fn areas_from_bytes(
    items: &[(&[u8], u32, u32)],
) -> Vec<Result<crate::error::Result<u64>, std::str::Utf8Error>> {
    each(items, |&(bytes, h, w)| {
        std::str::from_utf8(bytes).map(|s| area_from_string(s, h, w))
    })
}

/// [`RleRef::to_bbox`] of every RLE, in order, in parallel as [`areas`] is.
pub fn bboxes(rles: &[RleRef<'_>]) -> Vec<crate::error::Result<[f64; 4]>> {
    each(rles, |rle| rle.to_bbox())
}

/// `f` of every item, in order: in parallel past the crate's fan-out
/// threshold, since each mask decodes on its own.
fn each<I: Sync, T: Send>(items: &[I], f: impl Fn(&I) -> T + Sync + Send) -> Vec<T> {
    if worth_parallel(items.len()) {
        items.par_iter().fork_safe().map(f).collect()
    } else {
        items.iter().map(f).collect()
    }
}

/// Why a compressed `counts` string failed to decode, or a run list
/// overran its mask ([`check_counts`]).
///
/// [`fr_string_runs`] only records what went wrong; the message is formatted
/// after it returns. A `format!` inside the decode loop borrows the loop's
/// counters, which keeps them on the stack instead of in registers — that
/// alone made decoding about 2.5× slower.
enum FrStringError {
    BelowZero { byte: u8, pos: usize },
    TooManyGroups { pos: usize },
    Negative { count: i64, index: usize },
    AboveU32 { count: i64, index: usize },
    Overrun { total: u64, hw: u64 },
}

impl From<FrStringError> for crate::error::Error {
    #[cold]
    fn from(err: FrStringError) -> Self {
        Error::InvalidInput(match err {
            FrStringError::BelowZero { byte, pos } => {
                format!("invalid RLE: byte value {byte} at position {pos} is below ASCII '0' (48)")
            }
            FrStringError::TooManyGroups { pos } => format!(
                "invalid RLE: run length at byte {pos} has too many continuation characters"
            ),
            FrStringError::Negative { count, index } => {
                format!("invalid RLE: negative count {count} at position {index}")
            }
            FrStringError::AboveU32 { count, index } => {
                format!("invalid RLE: count {count} at position {index} exceeds u32::MAX")
            }
            FrStringError::Overrun { total, hw } => {
                format!("invalid RLE: total counts {total} exceed h*w={hw}")
            }
        })
    }
}

/// The run lengths of a compressed `counts` string, handed to `run` one at a
/// time as they decode — maskApi.c's `rleFrString` without the array.
///
/// From the fourth run on, each value is a delta against the run two back
/// (`cnts[m-2]` in the C). Those two runs are carried in locals rather than
/// read back from an output buffer, so a caller that only folds the runs,
/// like [`area_from_string`], needs no buffer at all. The one decoder behind
/// both public entry points, so they cannot disagree on what a string means.
#[inline]
fn fr_string_runs(s: &str, h: u32, w: u32, mut run: impl FnMut(u32)) -> Result<(), FrStringError> {
    fr_string_runs_sized(s, h, w, |count, _| run(count))
}

/// [`fr_string_runs`], handing `run` each count and the number of
/// characters it was written in.
fn fr_string_runs_sized(
    s: &str,
    h: u32,
    w: u32,
    mut run: impl FnMut(u32, usize),
) -> Result<(), FrStringError> {
    let bytes = s.as_bytes();
    // `cnts[m-2]` and `cnts[m-1]`: the two runs before the current one.
    let (mut prev2, mut prev1) = (0u32, 0u32);
    let mut m = 0usize;
    let mut total = 0u64;
    let mut i = 0;

    while i < bytes.len() {
        let start = i;
        let mut x: i64 = 0;
        let mut shift = 0;
        let mut more = true;
        // A run of one group — no continuation bit — is most runs of a real
        // mask: the loop below's first pass with `more` false, without the
        // loop.
        let byte = bytes[i];
        if byte >= 48 && (byte - 48) & 0x20 == 0 {
            x = i64::from((byte - 48) & 0x1f);
            i += 1;
            shift = 5;
            more = false;
        }
        while more && i < bytes.len() {
            let byte = bytes[i];
            if byte < 48 {
                return Err(FrStringError::BelowZero { byte, pos: i });
            }
            // Bound the LEB-style shift: any valid u32 run length — even
            // delta-encoded, hence possibly negative — fits well within 11
            // five-bit groups. Unbounded, an untrusted string of continuation
            // bits grows `shift` past 63 and overflows the `<<` below (a debug
            // panic, a masked shift in release).
            if shift > 55 {
                return Err(FrStringError::TooManyGroups { pos: i });
            }
            let c = i64::from(byte - 48);
            i += 1;
            x |= (c & 0x1f) << shift;
            more = (c & 0x20) != 0;
            shift += 5;
        }
        // Sign extend if the highest bit (bit 4 of the last group) is set
        if shift > 0 && (x & (1 << (shift - 1))) != 0 {
            x |= !0i64 << shift;
        }
        // maskApi.c rleFrString: if(m>2) x += (long) cnts[m-2];
        if m > 2 {
            x = x.wrapping_add(i64::from(prev2));
        }
        if x < 0 {
            return Err(FrStringError::Negative { count: x, index: m });
        }
        // Validate before narrowing: `as u32` would silently truncate, letting
        // an oversized run wrap and pass the total-vs-h*w check below.
        let Ok(count) = u32::try_from(x) else {
            return Err(FrStringError::AboveU32 { count: x, index: m });
        };
        total += u64::from(count);
        run(count, i - start);
        (prev2, prev1) = (prev1, count);
        m += 1;
    }

    let hw = u64::from(h) * u64::from(w);
    if total > hw {
        return Err(FrStringError::Overrun { total, hw });
    }
    Ok(())
}

/// Convert multiple polygons for a single object to a single merged RLE.
///
/// This corresponds to what pycocotools does when converting polygon segmentation:
/// rasterize each polygon separately, then merge all with union.
///
/// Errors when `h * w` exceeds `u32::MAX` (see [`fr_poly`]).
pub fn fr_polys(polygons: &[Vec<f64>], h: u32, w: u32) -> crate::error::Result<Rle> {
    let hw = checked_hw(h, w)?;
    if polygons.is_empty() {
        return Ok(Rle {
            h,
            w,
            counts: vec![hw],
        });
    }
    if let [poly] = polygons {
        return fr_poly(poly, h, w);
    }
    let rles: Vec<Rle> = polygons
        .iter()
        .map(|p| fr_poly(p, h, w))
        .collect::<crate::error::Result<_>>()?;
    merge(&rles, false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_decode_roundtrip() {
        let mask = vec![0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0];
        let rle = encode(&mask, 3, 4).unwrap();
        let decoded = decode(&rle);
        assert_eq!(mask, decoded);
    }

    #[test]
    fn test_encode_all_zeros() {
        let mask = vec![0u8; 12];
        let rle = encode(&mask, 3, 4).unwrap();
        assert_eq!(rle.counts, vec![12]);
    }

    #[test]
    fn test_encode_all_ones() {
        let mask = vec![1u8; 12];
        let rle = encode(&mask, 3, 4).unwrap();
        assert_eq!(rle.counts, vec![0, 12]);
    }

    /// The byte-at-a-time loop `encode` used before the word scan: the
    /// reference the scan must match exactly.
    fn encode_reference(mask: &[u8]) -> Vec<u32> {
        let mut counts = Vec::new();
        let (mut foreground, mut run) = (false, 0u32);
        for &v in mask {
            if (v != 0) != foreground {
                counts.push(run);
                run = 0;
                foreground = !foreground;
            }
            run += 1;
        }
        counts.push(run);
        counts
    }

    /// `encode` agrees with the reference and round-trips through `decode`,
    /// with the mask laid out as a single column.
    fn check_encode(mask: &[u8]) {
        let n = mask.len() as u32;
        let rle = encode(mask, n, 1).unwrap();
        assert_eq!(rle.counts, encode_reference(mask), "mask {mask:?}");
        let binary: Vec<u8> = mask.iter().map(|&v| u8::from(v != 0)).collect();
        assert_eq!(decode(&rle), binary, "round trip of {mask:?}");
    }

    #[test]
    fn test_encode_scan_every_run_position() {
        // Every length up to 80 covers every tail length after the 32-byte
        // blocks and the 8-byte words, and a run starting and ending at every
        // offset crosses each word and block boundary from both sides.
        for n in 0..=80 {
            check_encode(&vec![0; n]);
            check_encode(&vec![1; n]);
            let alternating: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
            check_encode(&alternating);
            let inverted: Vec<u8> = alternating.iter().map(|v| 1 - v).collect();
            check_encode(&inverted);
            for start in 0..n {
                for end in start + 1..=n {
                    let mut run = vec![0; n];
                    run[start..end].fill(1);
                    check_encode(&run);
                    let mut gap = vec![1; n];
                    gap[start..end].fill(0);
                    check_encode(&gap);
                }
            }
        }
    }

    #[test]
    fn test_encode_scan_any_nonzero_byte_is_foreground() {
        // Every byte value as foreground, next to zeros on both sides. 0x01
        // above a zero byte is the has-zero-byte trick's false positive; 0x80
        // and 0xFF exercise the high bit it tests.
        for v in 1..=255u8 {
            for n in [1, 7, 8, 9, 31, 32, 33, 64] {
                for at in 0..n {
                    let mut single = vec![0; n];
                    single[at] = v;
                    check_encode(&single);
                    let mut hole = vec![v; n];
                    hole[at] = 0;
                    check_encode(&hole);
                }
            }
        }
        // Mixed nonzero values are one foreground run, not one run per value.
        let mixed = [0, 1, 2, 0x7F, 0x80, 0xFF, 0x01, 0, 0, 3];
        assert_eq!(encode(&mixed, 10, 1).unwrap().counts, vec![1, 6, 2, 1]);
    }

    #[test]
    fn test_encode_scan_random_masks_match_reference() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED_0E4C);
        for _ in 0..3000 {
            let n = rng.random_range(0..400);
            let density = [0.0, 0.02, 0.3, 0.5, 0.7, 0.98, 1.0][rng.random_range(0..7)];
            // Runs of random length, so long runs and one-byte runs both occur.
            let mut mask = Vec::with_capacity(n);
            while mask.len() < n {
                let len = rng.random_range(1..=48).min(n - mask.len());
                let foreground = rng.random_bool(density);
                for _ in 0..len {
                    mask.push(if foreground {
                        rng.random_range(1..=255)
                    } else {
                        0
                    });
                }
            }
            check_encode(&mask);
        }
    }

    #[test]
    fn test_encode_scan_full_size_mask() {
        // A 426×640 mask with a few rectangles, as column-major bytes.
        let (h, w) = (426usize, 640usize);
        let mut mask = vec![0u8; h * w];
        for &(y0, y1, x0, x1) in &[(10, 200, 30, 90), (0, 426, 300, 301), (425, 426, 0, 640)] {
            for x in x0..x1 {
                mask[x * h + y0..x * h + y1].fill(1);
            }
        }
        let rle = encode(&mask, h as u32, w as u32).unwrap();
        assert_eq!(rle.counts, encode_reference(&mask));
        assert_eq!(decode(&rle), mask);
    }

    /// The column-major bytes of a row-major `h × w` mask.
    fn transposed(rows: &[u8], h: usize, w: usize) -> Vec<u8> {
        let mut cols = vec![0; h * w];
        for y in 0..h {
            for x in 0..w {
                cols[x * h + y] = rows[y * w + x];
            }
        }
        cols
    }

    /// `encode_rows` on a row-major mask gives `encode`'s RLE of the same
    /// mask in column-major order.
    fn check_encode_rows(rows: &[u8], h: usize, w: usize) {
        let want = encode(&transposed(rows, h, w), h as u32, w as u32).unwrap();
        let got = encode_rows(rows.chunks_exact(w), h as u32, w as u32).unwrap();
        assert_eq!(got.counts, want.counts, "{h}x{w} {rows:?}");
        assert_eq!((got.h, got.w), (h as u32, w as u32));
    }

    /// Named `h × w` row-major masks aimed at the row scan: a column whose top
    /// pixel continues or ends the run of the column before it, rows that
    /// match the row above, and changes on and across 8-byte word edges.
    fn row_patterns(h: usize, w: usize) -> Vec<Vec<u8>> {
        let at = |f: &dyn Fn(usize, usize) -> bool| -> Vec<u8> {
            (0..h * w).map(|i| u8::from(f(i % w, i / w))).collect()
        };
        vec![
            at(&|_, _| false),
            at(&|_, _| true),
            at(&|_, y| y == 0),
            at(&|_, y| y == h - 1),
            at(&|_, y| y == 0 || y == h - 1),
            at(&|x, _| x == 0),
            at(&|x, _| x == w - 1),
            at(&|x, _| x % 3 == 0),
            at(&|_, y| y % 2 == 0),
            at(&|x, y| (x + y) % 2 == 0),
            at(&|x, y| (x + y * w) % 2 == 1),
            at(&|x, _| (5..11).contains(&x) || (14..18).contains(&x)),
            at(&|x, y| x == 0 && y == 0),
            at(&|x, y| x == w - 1 && y == h - 1),
        ]
    }

    #[test]
    fn test_encode_rows_matches_column_major_encode() {
        // Widths on both sides of every word edge up to 65, so a row ends
        // inside a word, on one, and one byte past one.
        for w in [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            for h in [1, 2, 3, 7, 8, 9, 33] {
                for rows in row_patterns(h, w) {
                    check_encode_rows(&rows, h, w);
                }
            }
        }
    }

    #[test]
    fn test_encode_rows_random_masks_and_bytes() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x0E4C_0DE5);
        for _ in 0..2000 {
            let (h, w) = (rng.random_range(1..40), rng.random_range(1..80));
            let density = [0.0, 0.03, 0.5, 0.97, 1.0][rng.random_range(0..5)];
            // Any nonzero byte is foreground, as in `encode`.
            let rows: Vec<u8> = (0..h * w)
                .map(|_| {
                    if rng.random_bool(density) {
                        rng.random_range(1..=255)
                    } else {
                        0
                    }
                })
                .collect();
            check_encode_rows(&rows, h, w);
        }
    }

    #[test]
    fn test_encode_rows_reads_a_crop_row_by_row() {
        // The rows of a crop are contiguous but further apart than the width.
        let (h, w, stride) = (9, 13, 20);
        let mut buf = vec![0u8; h * stride];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = u8::from((i * 7 + i / stride) % 5 == 0);
        }
        let crop: Vec<&[u8]> = (0..h)
            .map(|y| &buf[y * stride + 3..y * stride + 3 + w])
            .collect();
        let packed: Vec<u8> = crop.concat();
        let want = encode(&transposed(&packed, h, w), h as u32, w as u32).unwrap();
        assert_eq!(encode_rows(crop, h as u32, w as u32).unwrap(), want);
    }

    #[test]
    fn test_encode_rows_errors() {
        let rows = [0u8; 12];
        let err = |r: Result<Rle, Error>| match r {
            Err(Error::InvalidInput(msg)) => msg,
            other => panic!("expected InvalidInput, got {other:?}"),
        };
        // Fewer rows than `h`, more rows than `h`, a row of the wrong length.
        assert!(err(encode_rows(rows.chunks_exact(4), 4, 4)).contains("3 rows"));
        assert!(err(encode_rows(rows.chunks_exact(4), 2, 4)).contains("more than h = 2"));
        assert!(err(encode_rows(rows.chunks(5), 3, 5)).contains("row 2"));
        // More pixels than 32-bit runs can count: `encode`'s error, before a row is read.
        let too_big = err(encode_rows(std::iter::empty(), 70_000, 70_000));
        assert_eq!(too_big, err(encode(&[], 70_000, 70_000)));
        // No rows of no width is the empty mask.
        assert_eq!(
            encode_rows(std::iter::empty(), 0, 5).unwrap().counts,
            vec![0]
        );
        assert_eq!(
            encode_rows(std::iter::repeat_n(&[][..], 3), 3, 0)
                .unwrap()
                .counts,
            vec![0]
        );
    }

    fn views(masks: &[Vec<u8>]) -> Vec<&[u8]> {
        masks.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn test_encode_each_matches_encode_in_both_orders() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xEAC4);
        // A batch small enough to run on one thread and one large enough to
        // fan out, so both paths are held to `encode`.
        for (h, w, n) in [(5, 7, 4), (426, 640, 12)] {
            let row_major: Vec<Vec<u8>> = (0..n)
                .map(|_| {
                    let (y0, x0) = (rng.random_range(0..h), rng.random_range(0..w));
                    (0..h * w)
                        .map(|i| u8::from(i / w >= y0 && i % w >= x0 && rng.random_bool(0.9)))
                        .collect()
                })
                .collect();
            let col_major: Vec<Vec<u8>> = row_major.iter().map(|m| transposed(m, h, w)).collect();
            let want: Vec<Rle> = col_major
                .iter()
                .map(|m| encode(m, h as u32, w as u32).unwrap())
                .collect();
            for (order, masks) in [
                (Order::RowMajor, &row_major),
                (Order::ColumnMajor, &col_major),
            ] {
                let got: Vec<Rle> = encode_each(&views(masks), h as u32, w as u32, order)
                    .into_iter()
                    .map(Result::unwrap)
                    .collect();
                assert_eq!(got, want, "{h}x{w}x{n} {order:?}");
            }
        }
    }

    #[test]
    fn test_encode_each_reports_each_mask_on_its_own() {
        let good = vec![1u8; 6];
        let short = vec![1u8; 5];
        for order in [Order::RowMajor, Order::ColumnMajor] {
            let got = encode_each(&[&good, &short, &good], 2, 3, order);
            assert_eq!(got.len(), 3);
            assert!(got[0].is_ok() && got[2].is_ok(), "{order:?}");
            assert!(
                matches!(&got[1], Err(Error::InvalidInput(msg)) if msg.contains("mask length 5")),
                "{order:?}: {:?}",
                got[1]
            );
        }
        assert!(encode_each(&[], 3, 3, Order::RowMajor).is_empty());
    }

    /// Random column-major masks: a noisy corner block each, so runs start
    /// and end everywhere.
    fn random_masks(h: usize, w: usize, n: usize, seed: u64) -> Vec<Vec<u8>> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                let (y0, x0) = (rng.random_range(0..h.max(1)), rng.random_range(0..w.max(1)));
                (0..h * w)
                    .map(|i| {
                        u8::from(i % h.max(1) >= y0 && i / h.max(1) >= x0 && rng.random_bool(0.9))
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn test_decode_stack_matches_decode_one_at_a_time() {
        // One stack small enough for one thread and one large enough to fan out.
        for (h, w, n) in [(5, 7, 4), (426, 640, 12), (0, 3, 2), (3, 0, 2)] {
            let masks = random_masks(h, w, n, 0xDEC0);
            let rles: Vec<Rle> = masks
                .iter()
                .map(|m| encode(m, h as u32, w as u32).unwrap())
                .collect();
            assert_eq!(decode_stack(&rles).unwrap(), masks.concat(), "{h}x{w}x{n}");
        }
        assert_eq!(decode_stack(&[]).unwrap(), Vec::<u8>::new());
        // A run past the end stops there, as in `decode`.
        let long = Rle {
            h: 2,
            w: 2,
            counts: vec![1, 9],
        };
        assert_eq!(
            decode_stack(std::slice::from_ref(&long)).unwrap(),
            decode(&long)
        );
        assert_eq!(decode(&long), vec![0, 1, 1, 1]);
    }

    #[test]
    fn test_decode_stack_refuses_a_stack_too_large_to_address() {
        // About 2⁶⁴ bytes: past `isize::MAX`, where `vec!` panicked on the
        // capacity the error promises to refuse.
        let huge = Rle {
            h: u32::MAX,
            w: u32::MAX,
            counts: vec![],
        };
        let refused = decode_stack(&[huge]);
        assert!(
            matches!(&refused, Err(Error::InvalidInput(m)) if m.contains("more bytes")),
            "{refused:?}"
        );
    }

    #[test]
    fn test_decode_stack_refuses_masks_of_different_sizes() {
        let rle = |h, w| encode(&vec![1; (h * w) as usize], h, w).unwrap();
        for (rles, bad) in [
            (vec![rle(2, 3), rle(3, 2)], "RLE 1 is 3×2, but RLE 0 is 2×3"),
            (
                vec![rle(4, 4), rle(4, 4), rle(2, 3)],
                "RLE 2 is 2×3, but RLE 0 is 4×4",
            ),
        ] {
            match decode_stack(&rles) {
                Err(Error::InvalidInput(m)) => {
                    assert!(m.contains(bad) && m.contains("same size"), "{m}");
                }
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn test_decode_rows_is_decode_in_row_major_order() {
        for (h, w) in [
            (1, 1),
            (3, 5),
            (8, 8),
            (9, 17),
            (16, 3),
            (0, 4),
            (4, 0),
            (426, 640),
        ] {
            for (i, rows) in random_masks(h, w, 3, 0xD0E5).iter().enumerate() {
                let rle = encode(&transposed(rows, h, w), h as u32, w as u32).unwrap();
                assert_eq!(&decode_rows(&rle), rows, "{h}x{w} mask {i}");
            }
        }
    }

    #[test]
    fn test_to_fortran_stack_matches_a_naive_transpose() {
        // Sizes on and off the 8×8 blocks along every axis, and empty ones.
        for (h, w, n) in [
            (1, 1, 1),
            (3, 5, 8),
            (8, 8, 8),
            (9, 7, 17),
            (16, 3, 9),
            (0, 4, 9),
            (4, 0, 9),
            (4, 4, 0),
        ] {
            let c_order: Vec<u8> = (0..h * w * n).map(|i| (i * 37 % 251) as u8).collect();
            let mut want = vec![0; h * w * n];
            for y in 0..h {
                for x in 0..w {
                    for i in 0..n {
                        want[i * h * w + x * h + y] = c_order[(y * w + x) * n + i];
                    }
                }
            }
            let got = to_fortran_stack(&c_order, h as u32, w as u32, n).unwrap();
            assert_eq!(got, want, "{h}x{w}x{n}");
        }
        assert!(matches!(
            to_fortran_stack(&[0; 5], 2, 3, 1),
            Err(Error::InvalidInput(m)) if m.contains("5 bytes")
        ));
    }

    #[test]
    fn test_area() {
        let mask = vec![0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0];
        let rle = encode(&mask, 3, 4).unwrap();
        assert_eq!(area(&rle), 5);
    }

    #[test]
    fn test_to_bbox() {
        // 3 rows x 4 cols, column-major
        // Col 0: [0,0,0], Col 1: [1,1,1], Col 2: [0,0,1], Col 3: [1,0,0]
        let mask = vec![0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0];
        let rle = encode(&mask, 3, 4).unwrap();
        let bb = to_bbox(&rle);
        // x_min=1 (col 1), y_min=0 (row 0 in col 1), width=3, height=3
        assert_eq!(bb[0], 1.0);
        assert_eq!(bb[1], 0.0);
        assert_eq!(bb[2], 3.0);
        assert_eq!(bb[3], 3.0);
    }

    #[test]
    fn test_merge_union() {
        // Two masks
        let m1 = vec![0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0];
        let m2 = vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0];
        let r1 = encode(&m1, 3, 4).unwrap();
        let r2 = encode(&m2, 3, 4).unwrap();
        let merged = merge(&[r1, r2], false).unwrap();
        let decoded = decode(&merged);
        let expected = vec![0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0];
        assert_eq!(decoded, expected);
    }

    #[test]
    fn test_merge_intersection() {
        let m1 = vec![0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0];
        let m2 = vec![0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0];
        let r1 = encode(&m1, 3, 4).unwrap();
        let r2 = encode(&m2, 3, 4).unwrap();
        let merged = merge(&[r1, r2], true).unwrap();
        let decoded = decode(&merged);
        let expected = vec![0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0];
        assert_eq!(decoded, expected);
    }

    #[test]
    fn test_iou_basic() {
        let m1 = vec![0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0];
        let m2 = vec![0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0];
        let r1 = encode(&m1, 3, 4).unwrap();
        let r2 = encode(&m2, 3, 4).unwrap();
        let ious = iou(&[r1], &[r2], &[false]);
        // intersection = 2, union = 3 + 3 - 2 = 4
        assert!((ious[0][0] - 0.5).abs() < 1e-10);
    }

    /// An RLE whose counts stop short of `h * w` ends in a foreground run.
    /// `decode` renders the omitted tail as background; the run-stream walkers
    /// must agree, or the tail leaks the last run's value into every pixel of
    /// the other mask and IoU exceeds 1.
    #[test]
    fn test_short_rle_tail_is_background() {
        let short = Rle {
            h: 10,
            w: 1,
            counts: vec![0, 2],
        };
        let full = Rle {
            h: 10,
            w: 1,
            counts: vec![0, 10],
        };
        assert_eq!(intersection_area(&short, &full), 2);
        assert_eq!(intersection_area(&full, &short), 2);
        let ious = iou(
            std::slice::from_ref(&short),
            std::slice::from_ref(&full),
            &[false],
        );
        assert!((ious[0][0] - 0.2).abs() < 1e-12, "got {}", ious[0][0]);

        // merge agrees with decode on both the union and the intersection.
        let union = merge(&[short.clone(), full.clone()], false).unwrap();
        assert_eq!(decode(&union), decode(&full));
        let inter = merge(&[full, short.clone()], true).unwrap();
        assert_eq!(decode(&inter), decode(&short));
    }

    /// Reference values from `pycocotools.mask.frPyObjects([[box]], 10, 10)`:
    /// the analytic floor/ceil fill gave 9 and 12.
    #[test]
    fn test_fr_bbox_fractional_matches_polygon_rasterization() {
        let a = fr_bbox(&[0.5, 0.5, 2.0, 2.0], 10, 10).unwrap();
        assert_eq!(area(&a), 4);
        assert_eq!(to_bbox(&a), [1.0, 1.0, 2.0, 2.0]);
        let b = fr_bbox(&[1.2, 1.7, 3.3, 2.1], 10, 10).unwrap();
        assert_eq!(area(&b), 8);

        // A box and its own corner polygon are the same mask, so a box-only
        // ground truth and a box detection cannot disagree about their overlap.
        let poly = fr_poly(&[0.5, 0.5, 0.5, 2.5, 2.5, 2.5, 2.5, 0.5], 10, 10).unwrap();
        assert_eq!(a.counts, poly.counts);
        assert_eq!(iou(&[a], &[poly], &[false])[0][0], 1.0);
    }

    #[test]
    fn test_iou_mismatched_dims_is_minus_one() {
        // pycocotools `rleIou` returns -1 for masks on different canvases.
        let a = encode(&[1u8; 24], 4, 6).unwrap();
        let b = encode(&[1u8; 24], 6, 4).unwrap();
        let ious = iou(std::slice::from_ref(&a), &[b, a.clone()], &[false, false]);
        assert_eq!(ious[0][0], -1.0);
        assert_eq!(ious[0][1], 1.0);
    }

    #[test]
    fn test_bbox_iou() {
        let dt = [[0.0, 0.0, 10.0, 10.0]];
        let gt = [[5.0, 5.0, 10.0, 10.0]];
        let ious = bbox_iou(&dt, &gt, &[false]);
        // inter = 5*5 = 25, union = 100 + 100 - 25 = 175
        assert!((ious[0][0] - 25.0 / 175.0).abs() < 1e-10);
    }

    #[test]
    fn test_rle_string_roundtrip() {
        let rle = Rle {
            h: 10,
            w: 10,
            counts: vec![5, 3, 92],
        };
        let s = rle_to_string(&rle);
        let decoded = rle_from_string(&s, 10, 10).unwrap();
        assert_eq!(rle.counts, decoded.counts);
    }

    #[test]
    fn test_rle_string_large_counts() {
        let rle = Rle {
            h: 100,
            w: 100,
            counts: vec![100, 200, 9700],
        };
        let s = rle_to_string(&rle);
        let decoded = rle_from_string(&s, 100, 100).unwrap();
        assert_eq!(rle.counts, decoded.counts);
    }

    #[test]
    fn test_rle_string_zero_leading() {
        // Matches ppwwyyxx/cocoapi testZeroLeadingRLE:
        // An RLE starting with 0 (foreground at pixel 0) should roundtrip.
        let rle = Rle {
            h: 5,
            w: 5,
            counts: vec![0, 3, 22],
        };
        let s = rle_to_string(&rle);
        let decoded = rle_from_string(&s, 5, 5).unwrap();
        assert_eq!(rle.counts, decoded.counts);
        let mask = decode(&decoded);
        assert_eq!(mask[0], 1);
        assert_eq!(mask[1], 1);
        assert_eq!(mask[2], 1);
        assert_eq!(mask[3], 0);
    }

    #[test]
    fn test_rle_string_delta_encoding() {
        // Test that delta encoding works with many runs (i > 2 triggers delta).
        let rle = Rle {
            h: 100,
            w: 100,
            counts: vec![10, 20, 30, 40, 50, 60, 9790],
        };
        let s = rle_to_string(&rle);
        let decoded = rle_from_string(&s, 100, 100).unwrap();
        assert_eq!(rle.counts, decoded.counts);
    }

    #[test]
    fn test_rle_string_invalid_counts() {
        // Matches ppwwyyxx/cocoapi testInvalidRLECounts:
        // RLE counts exceeding h*w should return an error, not panic.
        let rle = Rle {
            h: 5,
            w: 5,
            counts: vec![10, 20], // sum=30 > 25
        };
        let s = rle_to_string(&rle);
        assert!(rle_from_string(&s, 5, 5).is_err());
    }

    #[test]
    fn test_decode_overflow_counts() {
        // Decode should not panic even if counts exceed h*w.
        let rle = Rle {
            h: 2,
            w: 2,
            counts: vec![3, 5], // sum=8 > 4
        };
        let mask = decode(&rle);
        assert_eq!(mask.len(), 4);
        // First 3 should be 0, but only 4 pixels total, so clamped
        assert_eq!(mask, vec![0, 0, 0, 1]);
    }

    #[test]
    fn test_fr_bbox() {
        let rle = fr_bbox(&[1.0, 1.0, 2.0, 2.0], 5, 5).unwrap();
        let mask = decode(&rle);
        // Column-major, 5x5
        // Col 0: [0,0,0,0,0], Col 1: [0,1,1,0,0], Col 2: [0,1,1,0,0], Col 3-4: zeros
        let expected = vec![
            0, 0, 0, 0, 0, // col 0
            0, 1, 1, 0, 0, // col 1
            0, 1, 1, 0, 0, // col 2
            0, 0, 0, 0, 0, // col 3
            0, 0, 0, 0, 0, // col 4
        ];
        assert_eq!(mask, expected);
    }

    #[test]
    fn test_fr_poly_triangle() {
        // Simple triangle in a 10x10 image
        // Vertices: (2,2), (7,2), (4,7)
        let poly = vec![2.0, 2.0, 7.0, 2.0, 4.0, 7.0];
        let rle = fr_poly(&poly, 10, 10).unwrap();
        let a = area(&rle);
        // pycocotools gives area=12 for this triangle
        assert_eq!(a, 12, "Triangle area should match pycocotools");
    }

    #[test]
    fn test_fr_poly_large_area() {
        // Ann 2551 from COCO val2017: 96 vertices, 612x612 image
        // pycocotools mask area = 79002
        let poly = vec![
            147.76, 396.11, 158.48, 355.91, 153.12, 347.87, 137.04, 346.26, 125.25, 339.29, 124.71,
            301.77, 139.18, 262.64, 159.55, 232.63, 185.82, 209.04, 226.01, 196.72, 244.77, 196.18,
            251.74, 202.08, 275.33, 224.59, 283.9, 232.63, 295.16, 240.67, 315.53, 247.1, 327.85,
            249.78, 338.57, 253.0, 354.12, 263.72, 379.31, 276.04, 395.39, 286.23, 424.33, 304.99,
            454.95, 336.93, 479.62, 387.02, 491.58, 436.36, 494.57, 453.55, 497.56, 463.27, 493.08,
            511.86, 487.02, 532.62, 470.4, 552.99, 401.26, 552.99, 399.65, 547.63, 407.15, 535.3,
            389.46, 536.91, 374.46, 540.13, 356.23, 540.13, 354.09, 536.91, 341.23, 533.16, 340.15,
            526.19, 342.83, 518.69, 355.7, 512.26, 360.52, 510.65, 374.46, 510.11, 375.53, 494.03,
            369.1, 497.25, 361.06, 491.89, 361.59, 488.67, 354.63, 489.21, 346.05, 496.71, 343.37,
            492.42, 335.33, 495.64, 333.19, 489.21, 327.83, 488.67, 323.0, 499.39, 312.82, 520.83,
            304.24, 531.02, 291.91, 535.84, 273.69, 536.91, 269.4, 533.7, 261.36, 533.7, 256.0,
            531.02, 254.93, 524.58, 268.33, 509.58, 277.98, 505.82, 287.09, 505.29, 301.56, 481.7,
            302.1, 462.41, 294.06, 481.17, 289.77, 488.14, 277.98, 489.74, 261.36, 489.21, 254.93,
            488.67, 254.93, 484.38, 244.75, 482.24, 247.96, 473.66, 260.83, 467.23, 276.37, 464.02,
            283.34, 446.33, 285.48, 431.32, 287.63, 412.02, 277.98, 407.74, 260.29, 403.99, 257.61,
            401.31, 255.47, 391.12, 233.8, 389.37, 220.18, 393.91, 210.65, 393.91, 199.76, 406.61,
            187.51, 417.96, 178.43, 420.68, 167.99, 420.68, 163.45, 418.41, 158.01, 419.32, 148.47,
            418.41, 145.3, 413.88, 146.66, 402.53,
        ];
        let rle = fr_poly(&poly, 612, 612).unwrap();
        let a = area(&rle);
        assert!(
            (a as i64 - 79002).abs() <= 2,
            "Area {} should be within 2 of 79002",
            a
        );
    }

    /// Regression test: fr_bbox at origin produces counts=[0, ...] which has
    /// a 0-length initial run. intersection_area and merge_two must use `while`
    /// (not `if`) to skip these, otherwise IoU computes incorrectly.
    #[test]
    fn test_iou_bbox_at_origin() {
        let r1 = fr_bbox(&[0.0, 0.0, 10.0, 10.0], 20, 20).unwrap();
        let r2 = fr_bbox(&[0.0, 0.0, 10.0, 10.0], 20, 20).unwrap();
        // Identical masks → IoU = 1.0
        let ious = iou(
            std::slice::from_ref(&r1),
            std::slice::from_ref(&r2),
            &[false],
        );
        assert!(
            (ious[0][0] - 1.0).abs() < 1e-10,
            "Identical origin bboxes should have IoU=1.0, got {}",
            ious[0][0]
        );

        // Partially overlapping at origin
        let r3 = fr_bbox(&[0.0, 0.0, 5.0, 10.0], 20, 20).unwrap();
        let ious2 = iou(
            std::slice::from_ref(&r3),
            std::slice::from_ref(&r1),
            &[false],
        );
        // intersection = 5*10 = 50, union = 50 + 100 - 50 = 100
        assert!(
            (ious2[0][0] - 0.5).abs() < 1e-10,
            "Origin bbox IoU should be 0.5, got {}",
            ious2[0][0]
        );

        // Verify the RLE starts with a 0-count (the bug trigger)
        assert_eq!(
            r1.counts[0], 0,
            "fr_bbox at origin should produce counts starting with 0"
        );
    }

    /// Regression test: merge of masks at origin (0-length initial runs).
    #[test]
    fn test_merge_bbox_at_origin() {
        let r1 = fr_bbox(&[0.0, 0.0, 10.0, 10.0], 20, 20).unwrap();
        let r2 = fr_bbox(&[5.0, 0.0, 10.0, 10.0], 20, 20).unwrap();
        // Union area = 15*10 = 150
        let union = merge(&[r1.clone(), r2.clone()], false).unwrap();
        assert_eq!(area(&union), 150, "Union of overlapping origin masks");
        // Intersection area = 5*10 = 50
        let inter = merge(&[r1, r2], true).unwrap();
        assert_eq!(area(&inter), 50, "Intersection of overlapping origin masks");
    }

    #[test]
    fn test_fr_poly_rect_nonsquare() {
        // 40x40 rectangle in a 200h x 100w image
        let poly = vec![10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0];
        let rle = fr_poly(&poly, 200, 100).unwrap();
        let a = area(&rle);
        // pycocotools gives area=1600 for this rect
        assert_eq!(a, 1600, "Rect area should match pycocotools");
    }

    #[test]
    fn test_rle_from_string_byte_below_48() {
        // Byte value below ASCII '0' (48) should return an error, not panic
        let bad = "\x1f"; // byte 31
        assert!(rle_from_string(bad, 10, 10).is_err());

        let bad2 = "\x00"; // null byte
        assert!(rle_from_string(bad2, 10, 10).is_err());
    }

    #[test]
    fn test_rle_from_string_negative_count() {
        // A crafted string that decodes to a negative run count should error.
        // Encode a valid RLE, then corrupt the string to produce a negative delta.
        // The simplest negative encoding: a single group with sign bit set and value -1.
        // bits: value=0x1f (all 5 bits set), no-more flag (bit 5 clear) → byte = 0x1f + 48 = 79 = 'O'
        // This decodes to raw=0x1f=31, sign-extended → -1
        let negative_one = "O"; // byte 79 = 48 + 31, decodes to x=31, sign-extended to -1
        assert!(rle_from_string(negative_one, 10, 10).is_err());
    }

    /// `rle_from_string` as it stood before the streaming decoder: a direct
    /// port of maskApi.c's `rleFrString` that collects into a vector and reads
    /// the delta back from it, plus the same validation. The reference the
    /// streaming decoder must reproduce, errors included.
    fn fr_string_reference(s: &str, h: u32, w: u32) -> Result<Vec<u32>, String> {
        let bytes = s.as_bytes();
        let mut counts: Vec<u32> = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let (mut x, mut shift, mut more) = (0i64, 0, true);
            while more && i < bytes.len() {
                if bytes[i] < 48 {
                    return Err(format!(
                        "invalid RLE: byte value {} at position {i} is below ASCII '0' (48)",
                        bytes[i]
                    ));
                }
                if shift > 55 {
                    return Err(format!(
                        "invalid RLE: run length at byte {i} has too many continuation characters"
                    ));
                }
                let c = (bytes[i] - 48) as i64;
                i += 1;
                x |= (c & 0x1f) << shift;
                more = (c & 0x20) != 0;
                shift += 5;
            }
            if shift > 0 && (x & (1 << (shift - 1))) != 0 {
                x |= !0i64 << shift;
            }
            if counts.len() > 2 {
                x = x.wrapping_add(counts[counts.len() - 2] as i64);
            }
            if x < 0 {
                return Err(format!(
                    "invalid RLE: negative count {x} at position {}",
                    counts.len()
                ));
            }
            if x > u32::MAX as i64 {
                return Err(format!(
                    "invalid RLE: count {x} at position {} exceeds u32::MAX",
                    counts.len()
                ));
            }
            counts.push(x as u32);
        }
        let total: u64 = counts.iter().map(|&c| c as u64).sum();
        let hw = h as u64 * w as u64;
        if total > hw {
            return Err(format!("invalid RLE: total counts {total} exceed h*w={hw}"));
        }
        Ok(counts)
    }

    /// A random run list covering every width the codec has: zero-length
    /// runs, the one- and two-character values that dominate real masks, and
    /// runs past 2^20 that need five or more groups. Long enough lists put
    /// most runs through the stride-2 delta, in both signs.
    fn random_rle(rng: &mut impl rand::Rng) -> Rle {
        let n = rng.random_range(0..300);
        let counts: Vec<u32> = (0..n)
            .map(|_| match rng.random_range(0..5) {
                0 => rng.random_range(0..3),
                1 => rng.random_range(0..40),
                2 => rng.random_range(0..2000),
                3 => rng.random_range(1 << 20..1 << 23),
                _ => rng.random_range(0..1 << 16),
            })
            .collect();
        let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        let w = rng.random_range(1..=640u32);
        let h = u32::try_from(total.div_ceil(u64::from(w)).max(1)).unwrap();
        Rle { h, w, counts }
    }

    #[test]
    fn test_rle_string_random_roundtrip_and_area() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED_A2EA);
        for case in 0..3000 {
            let rle = random_rle(&mut rng);
            let s = rle_to_string(&rle);
            let decoded = rle_from_string(&s, rle.h, rle.w).unwrap();
            assert_eq!(decoded.counts, rle.counts, "case {case}: {s}");
            assert_eq!(
                area_from_string(&s, rle.h, rle.w).unwrap(),
                area(&rle),
                "case {case}: {s}"
            );
            assert_eq!(
                area_and_bbox_from_string(&s, rle.h, rle.w).unwrap(),
                (area(&rle), to_bbox(&rle)),
                "case {case}: {s}"
            );
        }
    }

    /// The box the run fold finds against the one read off the decoded
    /// pixels, on small random masks whose runs include zero-length ones.
    #[test]
    fn test_bbox_matches_pixel_scan() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xB0B0_0001);
        for case in 0..5000 {
            let (h, w) = (rng.random_range(1..=12u32), rng.random_range(1..=12u32));
            let hw = h * w;
            let max_run = rng.random_range(1..=hw.min(30));
            let mut counts = Vec::new();
            let mut total = 0;
            while total < hw {
                let c = rng.random_range(0..=max_run).min(hw - total);
                counts.push(c);
                total += c;
            }
            let rle = Rle { h, w, counts };

            let (h, w) = (h as usize, w as usize);
            let pixels = decode(&rle);
            let (mut xs, mut ys, mut xe, mut ye) = (w, h, 0, 0);
            for (i, _) in pixels.iter().enumerate().filter(|&(_, &p)| p != 0) {
                let (x, y) = (i / h, i % h);
                (xs, ys, xe, ye) = (xs.min(x), ys.min(y), xe.max(x + 1), ye.max(y + 1));
            }
            let want = if xe == 0 {
                [0.0; 4]
            } else {
                [xs as f64, ys as f64, (xe - xs) as f64, (ye - ys) as f64]
            };
            assert_eq!(
                to_bbox(&rle),
                want,
                "case {case}: {:?} at {h}x{w}",
                rle.counts
            );
            let s = rle_to_string(&rle);
            assert_eq!(
                area_and_bbox_from_string(&s, rle.h, rle.w).unwrap(),
                (area(&rle), want),
                "case {case}: {:?} at {h}x{w}",
                rle.counts
            );
        }
    }

    /// Both spellings of one RLE give the same area, box, and runs through
    /// [`RleRef`], and the batches keep their order on both sides of the
    /// parallel threshold, with each RLE's error at its own index.
    #[test]
    fn test_rle_ref_spellings_agree_and_batches_keep_order() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x0BE0_11EF);
        let rles: Vec<Rle> = (0..2000).map(|_| random_rle(&mut rng)).collect();
        let strings: Vec<String> = rles.iter().map(rle_to_string).collect();
        let mut views = Vec::new();
        for (rle, s) in rles.iter().zip(&strings) {
            let (h, w) = (rle.h, rle.w);
            let runs = RleRef::Runs {
                counts: &rle.counts,
                h,
                w,
            };
            let compressed = RleRef::Compressed { counts: s, h, w };
            for view in [runs, compressed] {
                assert_eq!(view.area().unwrap(), area(rle));
                assert_eq!(view.to_bbox().unwrap(), to_bbox(rle));
                assert_eq!(view.to_rle().unwrap().counts, rle.counts);
            }
            views.extend([runs, compressed]);
        }
        // Runs past h * w, at a known index of each batch.
        let overrun = [5u32, 5];
        let bad = RleRef::Runs {
            counts: &overrun,
            h: 2,
            w: 2,
        };
        views.insert(1500, bad);

        for n in [10, views.len()] {
            let got = areas(&views[..n]);
            let boxes = bboxes(&views[..n]);
            assert_eq!(got.len(), n);
            for (i, view) in views[..n].iter().enumerate() {
                assert_eq!(got[i].is_err(), i == 1500, "area at {i}");
                assert_eq!(boxes[i].is_err(), i == 1500, "bbox at {i}");
                if i != 1500 {
                    assert_eq!(*got[i].as_ref().unwrap(), view.area().unwrap());
                    assert_eq!(*boxes[i].as_ref().unwrap(), view.to_bbox().unwrap());
                }
            }
        }
        assert!(bad.to_rle().is_err());
    }

    #[test]
    fn test_area_from_string_edge_masks() {
        // Long runs past 2^20, the second a negative multi-group delta.
        let long = vec![5, 1 << 21, 3, 1 << 20, 9];
        let cases: [(u32, u32, Vec<u32>, u64); 7] = [
            (4, 5, vec![20], 0),       // empty
            (4, 5, vec![0, 20], 20),   // full
            (4, 5, vec![7, 1, 12], 1), // one pixel
            (1, 1, vec![0, 1], 1),     // 1x1 full
            (4, 5, vec![], 0),         // no runs at all
            (4, 5, vec![1; 20], 10),   // every run one pixel
            (4096, 1024, long, (1 << 21) + (1 << 20)),
        ];
        for (h, w, counts, want) in cases {
            let rle = Rle { h, w, counts };
            let s = rle_to_string(&rle);
            assert_eq!(
                area_from_string(&s, h, w).unwrap(),
                want,
                "{:?}",
                rle.counts
            );
            assert_eq!(area(&rle), want);
        }
    }

    /// The streaming decoder against the collecting one it replaced, on valid
    /// strings and on corrupted ones: same runs, or the same error message.
    /// `area_from_string` must fail exactly where `rle_from_string` does.
    #[test]
    fn test_fr_string_matches_reference_on_valid_and_corrupt_input() {
        use rand::{Rng, SeedableRng};
        // One string per error, since random corruption rarely builds the
        // long runs the last two need.
        let mut inputs: Vec<(String, u32, u32)> = [
            ("\x1f", 10, 10),             // below '0'
            ("2O", 10, 10),               // negative
            ("5", 2, 2),                  // overrun
            ("PPPPPP8", 10, 10),          // past u32::MAX
            ("PPPPPPPPPPPPPPPP", 10, 10), // too many groups
        ]
        .into_iter()
        .map(|(s, h, w)| (s.to_owned(), h, w))
        .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0C0_57E1);
        for _ in 0..3000 {
            let rle = random_rle(&mut rng);
            let mut bytes = rle_to_string(&rle).into_bytes();
            // Corrupt about two thirds of the strings: overwrite characters
            // with any ASCII (below '0' included), or cut the string short so
            // it ends inside a continued run.
            match rng.random_range(0..3) {
                0 if !bytes.is_empty() => {
                    for _ in 0..rng.random_range(1..4) {
                        let at = rng.random_range(0..bytes.len());
                        bytes[at] = rng.random_range(0..128);
                    }
                }
                1 if !bytes.is_empty() => bytes.truncate(rng.random_range(0..bytes.len())),
                _ => {}
            }
            // A smaller canvas half the time, so overruns are exercised too.
            let h = if rng.random_bool(0.5) {
                rle.h
            } else {
                rng.random_range(0..=rle.h)
            };
            inputs.push((String::from_utf8(bytes).unwrap(), h, rle.w));
        }

        let mut errors = std::collections::BTreeSet::new();
        for (s, h, w) in &inputs {
            let (s, h, w) = (s.as_str(), *h, *w);
            let want = fr_string_reference(s, h, w);
            let got = rle_from_string(s, h, w)
                .map(|r| r.counts)
                .map_err(|e| e.to_string());
            assert_eq!(got, want, "{s:?} at {h}x{w}");
            let got_area = area_from_string(s, h, w).map_err(|e| e.to_string());
            assert_eq!(
                area_and_bbox_from_string(s, h, w)
                    .map(|(area, _)| area)
                    .map_err(|e| e.to_string()),
                got_area,
                "{s:?} at {h}x{w}"
            );
            let want_area = want
                .as_ref()
                .map(|c| c.iter().skip(1).step_by(2).map(|&c| u64::from(c)).sum());
            assert_eq!(
                got_area,
                want_area.map_err(Clone::clone),
                "{s:?} at {h}x{w}"
            );
            if let Err(e) = want {
                // The message up to its first number names the error.
                errors.insert(
                    e.split(|c: char| c.is_ascii_digit())
                        .next()
                        .map(str::to_owned),
                );
            }
        }
        assert_eq!(errors.len(), 5, "every error kind exercised: {errors:?}");
    }

    /// maskApi.c's stage 1 verbatim: every boundary point of every edge, none
    /// skipped. The reference [`walk_edge`] must reproduce through
    /// [`boundary_to_rle`].
    fn fr_poly_full_walk(xy: &[f64], h: u32, w: u32) -> Rle {
        let k = xy.len() / 2;
        let up = |c: f64| (SCALE * c + 0.5) as i32;
        let x: Vec<i32> = (0..=k).map(|j| up(xy[(j % k) * 2])).collect();
        let y: Vec<i32> = (0..=k).map(|j| up(xy[(j % k) * 2 + 1])).collect();
        let (mut u, mut v) = (Vec::new(), Vec::new());
        for j in 0..k {
            let (mut xs, mut xe, mut ys, mut ye) = (x[j], x[j + 1], y[j], y[j + 1]);
            let dx = (xe - xs).abs();
            let dy = (ys - ye).abs();
            let flip = (dx >= dy && xs > xe) || (dx < dy && ys > ye);
            if flip {
                std::mem::swap(&mut xs, &mut xe);
                std::mem::swap(&mut ys, &mut ye);
            }
            if dx >= dy {
                let s = if dx == 0 {
                    0.0
                } else {
                    (ye - ys) as f64 / dx as f64
                };
                for d in 0..=dx {
                    let t = if flip { dx - d } else { d };
                    u.push(t + xs);
                    v.push((interp(s, t as f64, ys as f64) + 0.5) as i32);
                }
            } else {
                let s = (xe - xs) as f64 / dy as f64;
                for d in 0..=dy {
                    let t = if flip { dy - d } else { d };
                    v.push(t + ys);
                    u.push((interp(s, t as f64, xs as f64) + 0.5) as i32);
                }
            }
        }
        boundary_to_rle(&u, &v, &mut Vec::new(), h, w, h * w)
    }

    /// Skipping the points that cannot reach the image changes no mask.
    /// Random polygons whose vertices reach several image-extents past every
    /// edge, so every band boundary is crossed in both directions by x-major
    /// and y-major edges, against the full walk.
    #[test]
    fn test_fr_poly_skipped_walk_matches_full_walk() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..3000 {
            let h = 1 + (next() * 40.0) as u32;
            let w = 1 + (next() * 40.0) as u32;
            let k = 3 + (next() * 6.0) as usize;
            // Mostly near the image, sometimes far out, sometimes on a
            // half-pixel so upsampled vertices land exactly on band edges.
            let coord = |r: f64, extent: u32, far: f64| -> f64 {
                let span = extent as f64 * if far < 0.3 { 12.0 } else { 3.0 };
                let c = (r - 0.5) * span + extent as f64 / 2.0;
                if far > 0.8 {
                    (c * 2.0).round() / 2.0
                } else {
                    c
                }
            };
            let xy: Vec<f64> = (0..k)
                .flat_map(|_| {
                    let (rx, ry, fx, fy) = (next(), next(), next(), next());
                    [coord(rx, w, fx), coord(ry, h, fy)]
                })
                .collect();
            let fast = fr_poly(&xy, h, w).unwrap();
            let full = fr_poly_full_walk(&xy, h, w);
            assert_eq!(fast.counts, full.counts, "case {case}: {xy:?} on {h}x{w}");
        }
    }

    /// Vertices a million pixels out — past the image on the major axis, the
    /// minor axis, and both — rasterize like the full walk.
    #[test]
    fn test_fr_poly_far_vertex_matches_full_walk() {
        let (h, w) = (480, 640);
        for xy in [
            vec![10.0, 10.0, 1e6, 200.0, 300.0, 400.0],
            vec![10.0, 10.0, 200.0, 1e6, 300.0, 400.0],
            vec![-1e6, -1e6, 1e6, 5.0, 300.0, 1e6],
        ] {
            let fast = fr_poly(&xy, h, w).unwrap();
            assert_eq!(fast.counts, fr_poly_full_walk(&xy, h, w).counts, "{xy:?}");
        }
    }
}
