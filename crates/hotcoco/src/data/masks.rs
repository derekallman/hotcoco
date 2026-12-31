//! A batch of masks, checked once when made.
//!
//! A mask reaches hotcoco in several forms: a pixel array, a run-length
//! encoding, a list of polygons, a box standing in for a polygon. [`Masks`]
//! holds `n` of them, checks each one when the batch is made, and gives any
//! of them back as an RLE or as pixels. A single mask is a batch of one.
//!
//! A polygon list and a box are kept as they arrived, so the masks of a COCO
//! file are written back as polygons where they were polygons. An RLE is kept
//! as its canonical runs, or, from a file, as the compressed string of those
//! runs: checked when the batch is made, and decoded each time the runs are
//! asked for. The string is a quarter of the runs' size, and most masks of a
//! results file are never compared with anything. Masks in one batch may have different sizes, as the
//! masks of a whole dataset do.
//!
//! # Run lengths
//!
//! An RLE's runs alternate background and foreground, starting with
//! background, down each column. Runs that stop short of `h * w` are accepted,
//! and the pixels they leave out are background, as `pycocotools.mask.decode`
//! reads them. Runs that sum past `h * w` are an error.
//!
//! One mask has many run lists: `[6]`, `[6, 0, 0]`, and `[0, 0, 6]` are the
//! same six background pixels. A run list is a spelling, as `xyxy` and `xywh`
//! are spellings of a box, and a [`Masks`] stores one of them, the canonical
//! runs:
//!
//! - they sum to exactly `h * w`, so they pass [`Rle::new`];
//! - no run has length zero, except the first when the mask starts with
//!   foreground;
//! - a mask of no pixels is the single run `[0]`.
//!
//! These are the runs [`Masks::from_rows`] stores for the same pixels, so two
//! RLEs of one mask are stored alike however each was spelled.

use std::borrow::Cow;

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{Error, Result};
use crate::mask::{self, MaskView, Order, RleRef};
use crate::primitives::sim::{ForkSafe, worth_parallel};
use crate::types::{Rle, Segmentation};

/// One mask: its canonical runs, or the polygons or box it arrived as.
///
/// A mask is an entry of its own, so a further form, such as several masks
/// that share one id map, is a new variant here and nothing else.
#[derive(Debug, Clone)]
enum Stored {
    /// Canonical runs, as the module documentation defines them.
    Rle(Rle),
    /// The string [`mask::rle_to_string`] writes for canonical runs on an
    /// `h × w` canvas. [`mask::is_canonical_string`] said so, so it decodes,
    /// and it is the only such string for its mask.
    Counts { counts: Box<str>, h: u32, w: u32 },
    /// Polygons on an `h × w` canvas, each a flat `[x, y, x, y, ...]` list.
    Polygons {
        polygons: Vec<Vec<f64>>,
        h: u32,
        w: u32,
    },
    /// The four-corner polygon of the box `[x, y, w, h]` on an `h × w` canvas.
    Rect { bbox: [f64; 4], h: u32, w: u32 },
}

impl Stored {
    /// What stands in for a row with no mask.
    fn placeholder() -> Self {
        Stored::Polygons {
            polygons: Vec::new(),
            h: 0,
            w: 0,
        }
    }

    /// `(h, w)`.
    fn size(&self) -> (u32, u32) {
        match self {
            Stored::Rle(rle) => (rle.h, rle.w),
            Stored::Counts { h, w, .. }
            | Stored::Polygons { h, w, .. }
            | Stored::Rect { h, w, .. } => (*h, *w),
        }
    }

    /// The mask as an RLE: the stored one, the string decoded, or the polygons
    /// or box rasterized.
    fn rle(&self) -> Result<Cow<'_, Rle>> {
        match self {
            Stored::Rle(rle) => Ok(Cow::Borrowed(rle)),
            Stored::Counts { counts, h, w } => {
                mask::rle_from_string(counts, *h, *w).map(Cow::Owned)
            }
            Stored::Polygons { polygons, h, w } => mask::fr_polys(polygons, *h, *w).map(Cow::Owned),
            Stored::Rect { bbox, h, w } => mask::fr_bbox(bbox, *h, *w).map(Cow::Owned),
        }
    }

    /// Tight `[x, y, w, h]` foreground box without allocating run lists for
    /// compressed `Stored::Counts` strings.
    fn bbox(&self) -> Result<[f64; 4]> {
        match self {
            Stored::Counts { counts, h, w } => {
                mask::area_and_bbox_from_string(counts, *h, *w).map(|(_, bbox)| bbox)
            }
            Stored::Rle(rle) => Ok(mask::to_bbox(rle)),
            Stored::Polygons { .. } | Stored::Rect { .. } => {
                self.rle().map(|rle| mask::to_bbox(&rle))
            }
        }
    }

    /// The mask as a COCO file holds it.
    fn segmentation(&self) -> Segmentation {
        match self {
            Stored::Rle(rle) => Segmentation::CompressedRle {
                size: [rle.h, rle.w],
                counts: mask::rle_to_string(rle),
            },
            Stored::Counts { counts, h, w } => Segmentation::CompressedRle {
                size: [*h, *w],
                counts: counts.to_string(),
            },
            Stored::Polygons { polygons, .. } => Segmentation::Polygon(polygons.clone()),
            Stored::Rect { bbox, .. } => Segmentation::Rect(*bbox),
        }
    }

    /// Whether `self` and `other` hold the same string, or were drawn from the
    /// same polygons or the same box, on the same canvas, which makes them the
    /// same mask without decoding or rasterizing either.
    fn same_source(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Stored::Counts { counts, h, w },
                Stored::Counts {
                    counts: other_counts,
                    h: other_h,
                    w: other_w,
                },
            ) => (h, w) == (other_h, other_w) && counts == other_counts,
            (
                Stored::Polygons { polygons, h, w },
                Stored::Polygons {
                    polygons: other_polygons,
                    h: other_h,
                    w: other_w,
                },
            ) => (h, w) == (other_h, other_w) && polygons == other_polygons,
            (
                Stored::Rect { bbox, h, w },
                Stored::Rect {
                    bbox: other_bbox,
                    h: other_h,
                    w: other_w,
                },
            ) => (h, w) == (other_h, other_w) && bbox == other_bbox,
            _ => false,
        }
    }

    /// The mask's canonical runs: the stored ones, the string decoded, or the
    /// polygons or box rasterized. `None` when the rasterizer refuses.
    fn canonical_counts(&self) -> Option<Cow<'_, [u32]>> {
        match self {
            Stored::Rle(rle) => Some(Cow::Borrowed(rle.counts.as_slice())),
            Stored::Counts { .. } => Some(Cow::Owned(self.rle().ok()?.into_owned().counts)),
            drawn => {
                let mut counts = drawn.rle().ok()?.into_owned().counts;
                canonicalize(&mut counts);
                Some(Cow::Owned(counts))
            }
        }
    }
}

/// Two masks are equal when they have the same size and the same pixels.
impl PartialEq for Stored {
    fn eq(&self, other: &Self) -> bool {
        if self.size() != other.size() {
            return false;
        }
        if self.same_source(other) {
            return true;
        }
        match (self.canonical_counts(), other.canonical_counts()) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    }
}

/// Rewrites `counts` as the canonical runs of the same pixels: zero-length
/// runs after the first are dropped and the runs on either side of one are
/// merged. An empty list becomes `[0]`.
fn canonicalize(counts: &mut Vec<u32>) {
    if counts.is_empty() {
        counts.push(0);
        return;
    }
    // `kept` runs are final; run `kept - 1` has the parity of `kept - 1`.
    let mut kept = 1;
    for at in 1..counts.len() {
        let run = counts[at];
        if (kept - 1) % 2 == at % 2 {
            // The runs between were empty, so this one continues the last.
            counts[kept - 1] += run;
        } else if run > 0 {
            counts[kept] = run;
            kept += 1;
        }
    }
    counts.truncate(kept);
}

/// `e` with the index of the mask it is about in front of its message.
fn at(i: usize, e: Error) -> Error {
    match e {
        Error::InvalidInput(message) => Error::InvalidInput(format!("mask {i}: {message}")),
        other => other,
    }
}

/// `h * w`, or an error when it does not fit the 32-bit run counts of an RLE.
fn pixel_count(h: u32, w: u32) -> Result<u32> {
    let hw = u64::from(h) * u64::from(w);
    u32::try_from(hw).map_err(|_| {
        Error::InvalidInput(format!(
            "image dimensions {h}x{w} = {hw} pixels exceed u32::MAX (RLE run counts are 32-bit)"
        ))
    })
}

/// `rle` checked and put in canonical form: an error when its runs sum past
/// `h * w`, a final background run added or lengthened when they stop short
/// of it, and zero-length runs merged away. A mask of no pixels becomes
/// `[0]`, the run list `mask::encode` gives one.
fn normalize(mut rle: Rle) -> Result<Rle> {
    let hw = u64::from(pixel_count(rle.h, rle.w)?);
    mask::check_counts(&rle.counts, rle.h, rle.w)?;
    let total: u64 = rle.counts.iter().map(|&c| u64::from(c)).sum();
    // `check_counts` passed, so `total <= hw`, and `hw` fits `u32`.
    let short = u32::try_from(hw.saturating_sub(total)).unwrap_or(u32::MAX);
    if short > 0 || rle.counts.is_empty() {
        // Runs start with background, so an odd number of them ends on one.
        let ends_on_background = rle.counts.len() % 2 == 1;
        match rle.counts.last_mut() {
            Some(last) if ends_on_background => *last += short,
            _ => rle.counts.push(short),
        }
    }
    canonicalize(&mut rle.counts);
    Ok(rle)
}

/// `rle` as an owned value: moved when it was rasterized, copied when it is
/// borrowed from the batch.
fn owned(rle: Cow<'_, Rle>) -> Rle {
    rle.into_owned()
}

/// An error when a value of `values` is NaN or infinite. `what` names the
/// polygon or box the values belong to.
fn check_finite(values: &[f64], what: impl Fn() -> String) -> Result<()> {
    // Every value's exponent is read with no early exit, a loop the compiler
    // vectorizes: a file's polygons are millions of values, nearly always
    // all finite. The value to name is looked for only when there is one.
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    let any_bad = (values.iter()).fold(false, |bad, v| bad | (v.to_bits() & EXPONENT == EXPONENT));
    if !any_bad {
        return Ok(());
    }
    match values.iter().find(|value| !value.is_finite()) {
        Some(value) => Err(Error::InvalidInput(format!(
            "{} holds {value}, which is not finite",
            what()
        ))),
        None => Ok(()),
    }
}

/// A mask of a file that failed a check, as
/// [`Masks::from_file_segmentations`] reports it.
pub(super) struct Unreadable {
    /// The mask's index in the batch.
    pub(super) index: usize,
    /// Which check it failed, in the words of the error a constructor gives.
    pub(super) reason: String,
}

/// What [`Masks::from_file_segmentations`] makes of a file's segmentations.
pub(super) struct FileMasks {
    pub(super) masks: Masks,
    /// The masks that failed a check, in index order.
    pub(super) unreadable: Vec<Unreadable>,
    /// `(index, segmentation)` in index order, for each segmentation the
    /// batch would not write back as it was read: an uncompressed RLE, runs
    /// that stop short of the canvas, a `counts` string that is not the one
    /// the encoder writes for the canonical runs, and one that failed a
    /// check.
    pub(super) originals: Vec<(usize, Segmentation)>,
}

/// One segmentation of a file, read: what is stored for it, why it could not
/// be read when it could not, and the segmentation itself when the stored
/// mask would not be written back as it.
type FileMask = (Stored, Option<String>, Option<Segmentation>);

/// What reading one segmentation of a file noticed, beside the mask stored
/// for it: an error that stops the read, or why the mask could not be read
/// and the segmentation kept as it was given.
enum FileNote {
    Failed(Error),
    Kept {
        reason: Option<String>,
        original: Option<Segmentation>,
    },
}

/// Reads mask `i` of a file. With `parsed`, its polygons' numbers were read
/// by the JSON reader, which refuses a number that is not finite (a `NaN`
/// token is read as `null`, which no polygon holds), so they are not read
/// again to check: a file's polygons are tens of megabytes.
///
/// # Errors
///
/// For polygons or a box on a canvas whose `h * w` exceeds `u32::MAX`, and
/// for an error that is not about the input.
fn read_file_mask(
    i: usize,
    segmentation: Segmentation,
    h: u32,
    w: u32,
    parsed: bool,
) -> Result<FileMask> {
    let failed = |e: Error, segmentation: Segmentation| match e {
        Error::InvalidInput(reason) => {
            Ok((Stored::placeholder(), Some(reason), Some(segmentation)))
        }
        other => Err(other),
    };
    match segmentation {
        // Every number of a polygon text had at most 15 digits, so it is
        // drawn as a parsed polygon is.
        Segmentation::PolygonText(_) => {
            pixel_count(h, w).map_err(|e| at(i, e))?;
            Ok((stored(segmentation, h, w)?, None, None))
        }
        Segmentation::Polygon(_) if parsed => {
            pixel_count(h, w).map_err(|e| at(i, e))?;
            Ok((stored(segmentation, h, w)?, None, None))
        }
        Segmentation::Polygon(_) | Segmentation::Rect(_) => {
            pixel_count(h, w).map_err(|e| at(i, e))?;
            // Checked before it is moved, so one that fails is kept as it
            // came.
            match check_drawn(&segmentation, h, w) {
                Ok(()) => Ok((stored(segmentation, h, w)?, None, None)),
                Err(e) => failed(e, segmentation),
            }
        }
        Segmentation::CompressedRle { size, counts } => {
            // The string is the stored form when it is the one the batch
            // writes. Any other is kept beside the canonical runs.
            let read = check_size(size, h, w).and_then(|()| {
                if mask::is_canonical_string(&counts, h, w)? {
                    pixel_count(h, w)?;
                    Ok(None)
                } else {
                    normalize(mask::rle_from_string(&counts, h, w)?).map(Some)
                }
            });
            match read {
                Ok(None) => {
                    let counts = counts.into_boxed_str();
                    Ok((Stored::Counts { counts, h, w }, None, None))
                }
                Ok(Some(rle)) => {
                    let original = Segmentation::CompressedRle { size, counts };
                    Ok((Stored::Rle(rle), None, Some(original)))
                }
                Err(e) => failed(e, Segmentation::CompressedRle { size, counts }),
            }
        }
        Segmentation::UncompressedRle { size, counts } => {
            let original = Segmentation::UncompressedRle {
                size,
                counts: counts.clone(),
            };
            match stored_rle(size, h, w, || Ok(Rle { h, w, counts })) {
                Ok(rle) => Ok((Stored::Rle(rle), None, Some(original))),
                Err(e) => failed(e, original),
            }
        }
    }
}

/// The canonical runs of an RLE whose record gives it `size`, on an `h × w`
/// canvas: `runs` decodes them.
fn stored_rle(size: [u32; 2], h: u32, w: u32, runs: impl FnOnce() -> Result<Rle>) -> Result<Rle> {
    check_size(size, h, w)?;
    normalize(runs()?)
}

/// An error when an RLE's record gives it `size` and its mask is `h × w`.
fn check_size(size: [u32; 2], h: u32, w: u32) -> Result<()> {
    if size != [h, w] {
        return Err(Error::InvalidInput(format!(
            "the RLE's size is {}×{}, but the mask's is {h}×{w}",
            size[0], size[1]
        )));
    }
    Ok(())
}

/// An error when `segmentation` is polygons or a box that cannot be drawn on
/// an `h × w` canvas: a number that is not finite, or a canvas too large.
fn check_drawn(segmentation: &Segmentation, h: u32, w: u32) -> Result<()> {
    match segmentation {
        Segmentation::Polygon(polygons) => {
            pixel_count(h, w)?;
            for (p, polygon) in polygons.iter().enumerate() {
                check_finite(polygon, || format!("polygon {p}"))?;
            }
            Ok(())
        }
        Segmentation::Rect(bbox) => {
            pixel_count(h, w)?;
            check_finite(bbox, || "the box".to_string())
        }
        Segmentation::PolygonText(_) => pixel_count(h, w).map(|_| ()),
        Segmentation::CompressedRle { .. } | Segmentation::UncompressedRle { .. } => Ok(()),
    }
}

/// `segmentation` as a batch stores it. Polygons and a box have passed
/// [`check_drawn`]; an RLE is checked here.
fn stored(segmentation: Segmentation, h: u32, w: u32) -> Result<Stored> {
    match segmentation {
        Segmentation::Polygon(polygons) => Ok(Stored::Polygons { polygons, h, w }),
        Segmentation::PolygonText(text) => Ok(Stored::Polygons {
            polygons: text.polygons(),
            h,
            w,
        }),
        Segmentation::Rect(bbox) => Ok(Stored::Rect { bbox, h, w }),
        Segmentation::CompressedRle { size, counts } => {
            stored_rle(size, h, w, || mask::rle_from_string(&counts, h, w)).map(Stored::Rle)
        }
        Segmentation::UncompressedRle { size, counts } => {
            stored_rle(size, h, w, || Ok(Rle { h, w, counts })).map(Stored::Rle)
        }
    }
}

/// A batch of `n` masks, checked once when it is made.
///
/// Make one from pixels ([`Masks::from_rows`]), from RLEs
/// ([`Masks::from_rles`]), or from the segmentations of a COCO file
/// ([`Masks::from_segmentations`]). A constructor returns an error that names
/// the index of the first mask that fails a check.
///
/// # What is checked
///
/// - Every mask: `h * w` fits the 32-bit run counts of an RLE.
/// - Pixels: the buffer holds exactly `n * h * w` bytes.
/// - An RLE: its runs do not sum past `h * w`, its `counts` string decodes,
///   and in a segmentation its size is the `(h, w)` given with it. The module
///   documentation has the rule for run lengths.
/// - Polygons and a box: every number is finite.
///
/// The shape of a polygon is not checked. A list with an odd number of
/// values, a polygon of fewer than three points, and a point outside the
/// canvas are all stored as given, because the rasterizer reads them and
/// pycocotools accepts them. A box of zero or negative width or height is
/// stored as given too.
///
/// Polygons and boxes stay as they are and are rasterized each time an RLE or
/// pixels are asked for; the result is not kept.
///
/// # Equality
///
/// `==` compares the masks, not the form each arrived in: two batches are
/// equal when they hold the same number of masks and each pair has the same
/// size and the same pixels. Two RLEs compare by their canonical runs, so the
/// spelling of a run list never matters. Polygons or a box equal another mask
/// drawn from the same source on the same canvas; against anything else they
/// are rasterized, so a polygon equals the RLE of its pixels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Masks {
    items: Vec<Stored>,
}

impl Masks {
    /// An empty batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// A batch from `n` row-major masks back to back: mask `i` is
    /// `stack[i * h * w..(i + 1) * h * w]`, with pixel `(x, y)` at
    /// `y * w + x`. This is a C-order `(n, h, w)` array, the layout numpy and
    /// torch give a batch of masks. Any nonzero byte is foreground.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when `stack` is not `n * h * w` bytes, or when
    /// `h * w` exceeds `u32::MAX`.
    pub fn from_rows(stack: &[u8], n: usize, h: u32, w: u32) -> Result<Self> {
        let hw = pixel_count(h, w)? as usize;
        if hw.checked_mul(n) != Some(stack.len()) {
            return Err(Error::InvalidInput(format!(
                "from_rows: {} bytes, expected n * h * w = {n} * {h} * {w}",
                stack.len()
            )));
        }
        if hw == 0 {
            // `n` masks of no pixels: there are no bytes to split into masks.
            let empty = Stored::Rle(mask::encode(&[], h, w)?);
            let mut items = Vec::new();
            items.try_reserve_exact(n).map_err(|_| {
                Error::InvalidInput(format!(
                    "from_rows: {n} masks are more than memory can hold"
                ))
            })?;
            items.resize(n, empty);
            return Ok(Self { items });
        }
        let slices: Vec<&[u8]> = stack.chunks_exact(hw).collect();
        let items = mask::encode_each(&slices, h, w, Order::RowMajor)
            .into_iter()
            .enumerate()
            .map(|(i, rle)| rle.map(Stored::Rle).map_err(|e| at(i, e)))
            .collect::<Result<_>>()?;
        Ok(Self { items })
    }

    /// A batch from RLEs, one mask each, stored as their canonical runs. Runs
    /// that stop short of `h * w` are padded with background.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`], naming the mask's index, when its runs sum
    /// past `h * w` or when `h * w` exceeds `u32::MAX`.
    pub fn from_rles(rles: Vec<Rle>) -> Result<Self> {
        let items = rles
            .into_iter()
            .enumerate()
            .map(|(i, rle)| normalize(rle).map(Stored::Rle).map_err(|e| at(i, e)))
            .collect::<Result<_>>()?;
        Ok(Self { items })
    }

    /// A batch from compressed COCO LEB128 RLE strings and their `(h, w)` sizes.
    ///
    /// Validates every string upfront: every byte must be in the COCO RLE
    /// alphabet (`'0'..='o'`), the runs must decode without overflow, `h * w`
    /// must fit `u32`, and the decoded run counts must sum to exactly `h * w`.
    /// Canonical strings are stored compactly without expanding their run lists.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when `counts` and `sizes` differ in length, or
    /// naming the first mask index whose string or size fails validation.
    pub fn from_rle_strings(counts: &[&str], sizes: &[(u32, u32)]) -> Result<Self> {
        if counts.len() != sizes.len() {
            return Err(Error::InvalidInput(format!(
                "from_rle_strings: {} counts strings for {} sizes",
                counts.len(),
                sizes.len()
            )));
        }
        let validate_one = |(i, (&s, &(h, w))): (usize, (&&str, &(u32, u32)))| -> Result<Stored> {
            let check = || -> Result<Stored> {
                match mask::validate_or_decode_rle_string(s, h, w)? {
                    None => Ok(Stored::Counts {
                        counts: s.into(),
                        h,
                        w,
                    }),
                    Some(rle) => normalize(rle).map(Stored::Rle),
                }
            };
            check().map_err(|e| at(i, e))
        };
        let items = if worth_parallel(counts.len()) {
            (0..counts.len())
                .into_par_iter()
                .fork_safe()
                .map(|i| validate_one((i, (&counts[i], &sizes[i]))))
                .collect::<Result<Vec<Stored>>>()?
        } else {
            counts
                .iter()
                .zip(sizes.iter())
                .enumerate()
                .map(validate_one)
                .collect::<Result<Vec<Stored>>>()?
        };
        Ok(Self { items })
    }

    /// A batch from segmentations as a COCO file holds them, one
    /// `(segmentation, h, w)` entry per mask.
    ///
    /// A polygon list and a box keep their source form and take their size
    /// from `h` and `w`. An RLE carries its own size, which must agree with
    /// `h` and `w`; either spelling is decoded and stored as its canonical
    /// runs, padded with background when they stop short of `h * w`.
    ///
    /// A polygon's numbers must be finite, and nothing else about its shape
    /// is checked: an odd number of values and fewer than three points are
    /// accepted, as the rasterizer and pycocotools accept them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`], naming the mask's index, when an RLE's size
    /// is not `(h, w)`, when its `counts` string does not decode, when its
    /// runs sum past `h * w`, when a polygon coordinate or one of a box's
    /// four numbers is NaN or infinite, or when `h * w` exceeds `u32::MAX`.
    pub fn from_segmentations<I>(items: I) -> Result<Self>
    where
        I: IntoIterator<Item = (Segmentation, u32, u32)>,
    {
        let items = items
            .into_iter()
            .enumerate()
            .map(|(i, (segmentation, h, w))| {
                check_drawn(&segmentation, h, w)
                    .and_then(|()| stored(segmentation, h, w))
                    .map_err(|e| at(i, e))
            })
            .collect::<Result<_>>()?;
        Ok(Self { items })
    }

    /// [`Masks::from_segmentations`] for the records of a file, which may
    /// hold a mask that fails a check: such a mask is replaced by an empty
    /// 0×0 one, which is what stands in for a row with no mask, and listed
    /// in the second value. The batch is made all the same.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`], naming the mask's index, for polygons or a
    /// box on a canvas whose `h * w` exceeds `u32::MAX`. A file cannot be
    /// read past that: the canvas is the image's, not the mask's.
    pub(super) fn from_file_segmentations(
        items: Vec<(Segmentation, u32, u32)>,
        parsed: bool,
    ) -> Result<FileMasks> {
        // Each mask is written straight into the batch; the rare one that
        // failed, or is kept as given, carries a note beside it, so the pass
        // writes a stored mask and a pointer per item and copies nothing
        // after.
        let one =
            |(i, (segmentation, h, w)): (usize, (Segmentation, u32, u32))| match read_file_mask(
                i,
                segmentation,
                h,
                w,
                parsed,
            ) {
                Ok((stored, None, None)) => (stored, None),
                Ok((stored, reason, original)) => {
                    (stored, Some(Box::new(FileNote::Kept { reason, original })))
                }
                Err(e) => (Stored::placeholder(), Some(Box::new(FileNote::Failed(e)))),
            };
        // A `counts` string is decoded and encoded again, so a file of them
        // is read in parallel. The first error is the first in index order
        // either way.
        let (stored_items, notes): (Vec<Stored>, Vec<Option<Box<FileNote>>>) =
            if worth_parallel(items.len()) {
                (items.into_par_iter().fork_safe().enumerate())
                    .map(one)
                    .unzip()
            } else {
                items.into_iter().enumerate().map(one).unzip()
            };
        let mut unreadable = Vec::new();
        let mut originals = Vec::new();
        for (index, note) in notes.into_iter().enumerate() {
            let Some(note) = note else { continue };
            match *note {
                FileNote::Failed(e) => return Err(e),
                FileNote::Kept { reason, original } => {
                    unreadable.extend(reason.map(|reason| Unreadable { index, reason }));
                    originals.extend(original.map(|segmentation| (index, segmentation)));
                }
            }
        }
        Ok(FileMasks {
            masks: Self {
                items: stored_items,
            },
            unreadable,
            originals,
        })
    }

    /// The number of masks.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the batch has no masks.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The `(h, w)` of mask `i`, or `None` when there is no mask `i`.
    pub fn size(&self, i: usize) -> Option<(u32, u32)> {
        self.items.get(i).map(Stored::size)
    }

    /// The `(h, w)` of each mask, in order.
    pub fn sizes(&self) -> Vec<(u32, u32)> {
        self.items.iter().map(Stored::size).collect()
    }

    /// The one `(h, w)` every mask shares, or `None` when the masks differ in
    /// size or there are none.
    pub fn common_size(&self) -> Option<(u32, u32)> {
        let size = self.items.first()?.size();
        self.items
            .iter()
            .all(|item| item.size() == size)
            .then_some(size)
    }

    /// Mask `i` as an RLE whose runs sum to exactly `h * w`: borrowed when
    /// the mask is stored as runs, decoded from its string or rasterized from
    /// its polygons or box otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when there is no mask `i`.
    pub fn rle(&self, i: usize) -> Result<Cow<'_, Rle>> {
        let item = self.items.get(i).ok_or_else(|| self.out_of_range(i))?;
        item.rle().map_err(|e| at(i, e))
    }

    /// Mask `i` as [`COCO::ann_mask`](crate::COCO::ann_mask) gives it for
    /// a record holding [`Masks::segmentation`]`(i)` on an image of `h × w`:
    /// a stored RLE lent, polygons or a box rasterized on that canvas, and
    /// `None` for polygons or a box when the image has no size, or when there
    /// is no mask `i`.
    pub(crate) fn view_on(&self, i: usize, h: u32, w: u32) -> Option<MaskView<'_>> {
        if let Some(rle) = self.stored_rle(i) {
            return Some(MaskView::Held(rle));
        }
        let drawn = match self.items.get(i)? {
            _ if h == 0 || w == 0 => return None,
            Stored::Polygons { polygons, .. } => mask::fr_polys(polygons, h, w),
            Stored::Rect { bbox, .. } => mask::fr_bbox(bbox, h, w),
            Stored::Rle(_) | Stored::Counts { .. } => return None,
        };
        drawn.ok().map(MaskView::Drawn)
    }

    /// Mask `i` when it is stored as an RLE, as runs or as their string;
    /// `None` for polygons, a box, or no mask `i`.
    pub(crate) fn stored_rle(&self, i: usize) -> Option<RleRef<'_>> {
        match self.items.get(i)? {
            Stored::Rle(rle) => Some(rle.into()),
            Stored::Counts { counts, h, w } => Some(RleRef::Compressed {
                counts,
                h: *h,
                w: *w,
            }),
            Stored::Polygons { .. } | Stored::Rect { .. } => None,
        }
    }

    /// Whether mask `i` is drawn on its image's canvas, polygons or a box,
    /// rather than carrying its own size as an RLE does.
    pub(crate) fn is_drawn(&self, i: usize) -> bool {
        matches!(
            self.items.get(i),
            Some(Stored::Polygons { .. } | Stored::Rect { .. })
        )
    }

    /// Every mask as an RLE, in order, each as [`Masks::rle`] gives it. A
    /// large batch is rasterized in parallel.
    ///
    /// # Errors
    ///
    /// None for a batch a constructor returned; the `Result` carries the
    /// rasterizer's own.
    pub fn to_rles(&self) -> Result<Vec<Rle>> {
        // A decoded or rasterized mask is moved out; only stored runs are copied.
        self.each_rle(owned)
    }

    /// Unions RLE masks on the same canvas into one RLE mask.
    ///
    /// An empty slice returns an empty 0x0 RLE mask, matching
    /// `pycocotools.mask.merge([], intersect=False)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when masks differ in dimensions or when
    /// `h * w` exceeds `u32::MAX`.
    pub fn merge_rles(rles: &[Rle]) -> Result<Rle> {
        mask::merge(rles, false)
    }

    /// The masks as pixels, `(buffer, h, w)`: `n` row-major masks back to
    /// back, one byte per pixel, `1` for foreground and `0` for background.
    /// The layout [`Masks::from_rows`] reads. An empty batch gives an empty
    /// buffer and `(0, 0)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when the masks are not all one size, naming
    /// the first one that differs from mask 0, or when the buffer would be
    /// too large to address.
    pub fn to_rows(&self) -> Result<(Vec<u8>, u32, u32)> {
        let Some(first) = self.items.first() else {
            return Ok((Vec::new(), 0, 0));
        };
        let (h, w) = first.size();
        let differs = |item: &Stored| item.size() != (h, w);
        if let Some(i) = self.items.iter().position(differs) {
            let (other_h, other_w) = self.items[i].size();
            return Err(Error::InvalidInput(format!(
                "mask {i} is {other_h}×{other_w}, but mask 0 is {h}×{w}; \
                 masks must be the same size to be returned as one array"
            )));
        }
        let rles = self.to_rles()?;
        Ok((mask::decode_stack_rows(&rles)?, h, w))
    }

    /// The number of foreground pixels of each mask, in order.
    ///
    /// # Errors
    ///
    /// As [`Masks::to_rles`].
    pub fn areas(&self) -> Result<Vec<u64>> {
        self.each_rle(|rle| mask::area(&rle))
    }

    /// The tight box `[x, y, w, h]` around each mask's foreground, in order.
    /// A mask with no foreground gives `[0.0; 4]`. The box of a mask stored
    /// as a box is the box of its pixels, not the stored one.
    ///
    /// # Errors
    ///
    /// As [`Masks::to_rles`].
    pub fn boxes_xywh(&self) -> Result<Vec<[f64; 4]>> {
        let one = |(i, item): (usize, &Stored)| item.bbox().map_err(|e| at(i, e));
        if worth_parallel(self.items.len()) {
            self.items
                .par_iter()
                .fork_safe()
                .enumerate()
                .map(one)
                .collect()
        } else {
            self.items.iter().enumerate().map(one).collect()
        }
    }

    /// Tight `[x, y, w, h]` bounding boxes around each mask's foreground.
    ///
    /// Runs in parallel when the batch is large enough to benefit, using the
    /// crate's fork-safe rayon guard. A mask with no foreground gives `[0.0; 4]`.
    pub fn to_bboxes(&self) -> Vec<[f64; 4]> {
        let one = |item: &Stored| item.bbox().unwrap_or([0.0; 4]);
        if worth_parallel(self.items.len()) {
            self.items.par_iter().fork_safe().map(one).collect()
        } else {
            self.items.iter().map(one).collect()
        }
    }

    /// Decodes the masks at `indices` directly into owned [`Rle`] values
    /// without cloning intermediate `Stored` entries.
    ///
    /// Bounds are validated sequentially in index order before decoding so
    /// out-of-range errors match [`Masks::select`].
    pub(crate) fn to_rles_at(&self, indices: &[usize]) -> Result<Vec<Rle>> {
        for &i in indices {
            if i >= self.items.len() {
                return Err(self.out_of_range(i));
            }
        }
        let one =
            |(pos, &i): (usize, &usize)| self.items[i].rle().map(owned).map_err(|e| at(pos, e));
        if worth_parallel(indices.len()) {
            indices
                .par_iter()
                .fork_safe()
                .enumerate()
                .map(one)
                .collect()
        } else {
            indices.iter().enumerate().map(one).collect()
        }
    }

    /// Each mask as a COCO file holds it, in order: polygons as
    /// [`Segmentation::Polygon`], a box as [`Segmentation::Rect`], and an RLE
    /// as [`Segmentation::CompressedRle`].
    pub fn to_segmentations(&self) -> Vec<Segmentation> {
        self.items.iter().map(Stored::segmentation).collect()
    }

    /// Mask `i` as [`to_segmentations`](Self::to_segmentations) gives it, or
    /// `None` when there is no mask `i`.
    pub(super) fn segmentation(&self, i: usize) -> Option<Segmentation> {
        self.items.get(i).map(Stored::segmentation)
    }

    /// The masks at `indices`, in that order, as a new batch. An index may
    /// repeat.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when an index is not below [`Masks::len`].
    pub fn select(&self, indices: &[usize]) -> Result<Self> {
        let items = indices
            .iter()
            .map(|&i| {
                self.items
                    .get(i)
                    .cloned()
                    .ok_or_else(|| self.out_of_range(i))
            })
            .collect::<Result<_>>()?;
        Ok(Self { items })
    }

    /// The masks of every batch in `parts`, in order, as one batch.
    pub fn concat(parts: &[&Masks]) -> Self {
        let items = parts
            .iter()
            .flat_map(|part| part.items.iter().cloned())
            .collect();
        Self { items }
    }

    /// The error for an index with no mask.
    fn out_of_range(&self, i: usize) -> Error {
        Error::InvalidInput(format!(
            "mask index {i} is out of range for {} masks",
            self.items.len()
        ))
    }

    /// `f` of every mask's RLE, in order: in parallel past the crate's
    /// fan-out threshold, since each mask is rasterized on its own. `f` gets
    /// a stored RLE borrowed and a rasterized one owned.
    fn each_rle<T: Send>(&self, f: impl Fn(Cow<'_, Rle>) -> T + Sync + Send) -> Result<Vec<T>> {
        let one = |(i, item): (usize, &Stored)| item.rle().map(&f).map_err(|e| at(i, e));
        if worth_parallel(self.items.len()) {
            self.items
                .par_iter()
                .fork_safe()
                .enumerate()
                .map(one)
                .collect()
        } else {
            self.items.iter().enumerate().map(one).collect()
        }
    }
}

/// What is written for one mask of a [`Masks`]: its stored form and its size.
#[derive(Serialize, Deserialize)]
enum MaskRepr {
    /// Runs as the compressed `counts` string of a COCO file.
    Rle {
        h: u32,
        w: u32,
        counts: String,
    },
    Polygons {
        polygons: Vec<Vec<f64>>,
        h: u32,
        w: u32,
    },
    Rect {
        bbox: [f64; 4],
        h: u32,
        w: u32,
    },
}

impl Serialize for Masks {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let items = self.items.iter().map(|item| match item {
            Stored::Rle(rle) => MaskRepr::Rle {
                h: rle.h,
                w: rle.w,
                counts: mask::rle_to_string(rle),
            },
            Stored::Counts { counts, h, w } => MaskRepr::Rle {
                h: *h,
                w: *w,
                counts: counts.to_string(),
            },
            Stored::Polygons { polygons, h, w } => MaskRepr::Polygons {
                polygons: polygons.clone(),
                h: *h,
                w: *w,
            },
            Stored::Rect { bbox, h, w } => MaskRepr::Rect {
                bbox: *bbox,
                h: *h,
                w: *w,
            },
        });
        serializer.collect_seq(items)
    }
}

/// A deserialized batch is checked the way [`Masks::from_segmentations`]
/// checks one.
impl<'de> Deserialize<'de> for Masks {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let items = Vec::<MaskRepr>::deserialize(deserializer)?;
        let segmentations = items.into_iter().map(|item| match item {
            MaskRepr::Rle { h, w, counts } => (
                Segmentation::CompressedRle {
                    size: [h, w],
                    counts,
                },
                h,
                w,
            ),
            MaskRepr::Polygons { polygons, h, w } => (Segmentation::Polygon(polygons), h, w),
            MaskRepr::Rect { bbox, h, w } => (Segmentation::Rect(bbox), h, w),
        });
        Masks::from_segmentations(segmentations).map_err(serde::de::Error::custom)
    }
}

/// Tight `[x, y, w, h]` bounding box for a single decoded [`Rle`].
///
/// Lives in `data::masks` so family drivers (`tracking`) stay inside the
/// `architecture.rs` allowlist without importing `crate::mask` directly.
pub(crate) fn rle_to_bbox(rle: &Rle) -> [f64; 4] {
    mask::to_bbox(rle)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    /// Whether a file's `counts` string is kept as given, by the rule the
    /// reader used before it checked the string while decoding: decode,
    /// normalize, encode again, and compare.
    fn kept_by_encoding(counts: &str, h: u32, w: u32) -> Option<bool> {
        let rle = normalize(mask::rle_from_string(counts, h, w).ok()?).ok()?;
        Some(mask::rle_to_string(&rle) != counts)
    }

    /// The reader's own answer, and the runs it stores.
    fn kept_by_reader(counts: &str, h: u32, w: u32) -> Option<(bool, Rle)> {
        let segmentation = Segmentation::CompressedRle {
            size: [h, w],
            counts: counts.to_string(),
        };
        match read_file_mask(0, segmentation, h, w, true).ok()? {
            // The string is stored exactly when nothing is kept beside it.
            (item @ Stored::Counts { .. }, None, None) => {
                Some((false, item.rle().unwrap().into_owned()))
            }
            (Stored::Rle(rle), None, Some(_)) => Some((true, rle)),
            _ => None,
        }
    }

    /// Checking a `counts` string while it is decoded keeps exactly the
    /// strings that encoding the runs again would keep: those the encoder
    /// writes, and every other one, whether its runs take more characters
    /// than they need, stop short of the canvas, or hold an empty run.
    #[test]
    fn a_counts_string_is_kept_as_encoding_it_again_would_keep_it() {
        let (h, w) = (40u32, 50u32);
        let mut rng = StdRng::seed_from_u64(7);
        let (mut kept, mut written, mut tried) = (0, 0, 0);
        let mut padded = 0;
        for round in 0..30_000 {
            let counts: String = if round % 3 == 2 {
                // Runs that fill the canvas exactly, none empty, with one
                // value written in a character more than it needs: a group
                // that only repeats its sign. It decodes to the same runs.
                let n = rng.random_range(2..10);
                let mut runs: Vec<u32> = (0..n).map(|_| rng.random_range(1..300)).collect();
                let total: u32 = runs.iter().sum();
                *runs.last_mut().unwrap() += h * w - total.min(h * w - 1);
                let total: u32 = runs.iter().sum();
                if total != h * w {
                    continue;
                }
                let written = mask::rle_to_string(&Rle { h, w, counts: runs });
                let ends: Vec<usize> = (written.bytes().enumerate())
                    .filter(|&(_, b)| (b - 48) & 0x20 == 0)
                    .map(|(at, _)| at)
                    .collect();
                let at = ends[rng.random_range(0..ends.len())];
                let last = written.as_bytes()[at] - 48;
                let sign = if last & 0x10 == 0 { '0' } else { 'O' };
                padded += 1;
                format!(
                    "{}{}{sign}{}",
                    &written[..at],
                    char::from((last | 0x20) + 48),
                    &written[at + 1..]
                )
            } else if round % 3 == 0 {
                // What the encoder writes, for runs that may be short, hold
                // an empty run, or start on foreground.
                let n = rng.random_range(1..12);
                let mut left = h * w;
                let runs: Vec<u32> = (0..n)
                    .map(|i| {
                        let run = if rng.random_bool(0.15) {
                            0
                        } else {
                            rng.random_range(0..=left.min(400))
                        };
                        let run = if i == n - 1 && rng.random_bool(0.6) {
                            left
                        } else {
                            run
                        };
                        left -= run.min(left);
                        run
                    })
                    .collect();
                mask::rle_to_string(&Rle { h, w, counts: runs })
            } else {
                // Any characters at all: most that decode are not what the
                // encoder writes.
                let len = rng.random_range(1..14);
                (0..len)
                    .map(|_| char::from(rng.random_range(48u8..112)))
                    .collect()
            };
            let Some(want) = kept_by_encoding(&counts, h, w) else {
                assert!(kept_by_reader(&counts, h, w).is_none(), "{counts:?}");
                continue;
            };
            let (got, rle) = kept_by_reader(&counts, h, w).unwrap();
            assert_eq!(got, want, "{counts:?}");
            assert_eq!(
                rle,
                normalize(mask::rle_from_string(&counts, h, w).unwrap()).unwrap()
            );
            tried += 1;
            if got {
                kept += 1;
            } else {
                written += 1;
            }
        }
        assert!(
            kept > 2_000 && written > 2_000,
            "{kept} kept, {written} written of {tried}"
        );
        assert!(padded > 5_000, "{padded} padded");
    }
}
