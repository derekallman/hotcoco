//! Per-image matching: one (image, category, area range, max_det) cell of the
//! evaluation.
//!
//! [`evaluate.rs`](super::evaluate) is the outer driver — it resolves parameters,
//! collects the sparse (image, category) pairs, and fans out across them. This
//! module is what each of those fan-out slots runs, and it owns no control flow
//! above the single pair.
//!
//! A fan-out slot is one *pair*, not one cell: [`gather_pair`] resolves the
//! annotations and orders the detections once, then [`match_area`] runs each
//! area range over that shared view. Only the ignore/area flags and the
//! partition they induce differ between ranges, so gathering per range meant
//! re-resolving every annotation id and re-sorting every detection four times
//! for the same answer.
//!
//! The assignment algorithm itself is not here either: that is
//! [`crate::primitives::greedy::greedy_match_masked`]. What lives here is everything
//! COCO-specific *around* it — deciding which ground truths are ignored, ordering
//! detections by score, reordering the IoU matrix to match, and translating the
//! matcher's indices back into annotation ids. The matcher's contract requires the
//! caller to own exactly this, so this module is that caller.
//!
//! Naming note: `matching`, not `match` — the latter is a reserved word and
//! `mod match;` does not compile without `r#` escaping.

use super::EvalMode;
use super::dets::{Dets, DtRef, GtRef, Gts};
use crate::ann_index::AnnIndex;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

use rayon::prelude::*;

use crate::primitives::sim::ForkSafe;

use crate::params::Params;
use crate::primitives::greedy::descending_score_key;
use crate::primitives::greedy::{GreedyMatches, GroupOfBoxes, GtMasks, ThreshMatrix};

use super::iou::AnnIds;

/// Everything one (image, category) pair contributes that does **not** depend on
/// the area range: the resolved annotations, the detection score order, and the
/// pair's similarity matrix.
///
/// This is the range-invariant work the module docs describe, hoisted so the
/// four default area ranges share one resolution pass: resolving every
/// annotation id, sorting the detections by score, and the `(img, cat)` lookup
/// into the IoU cache. Everything that *does* vary by range lives in
/// [`MatchScratch`] instead.
///
/// [`gather_pair`] refills one in place, so a run of pairs reuses its
/// vectors rather than allocating them per pair.
#[derive(Default)]
pub(super) struct PairCell<'a> {
    img_id: u64,
    cat_id: u64,
    max_det: usize,
    /// Ground truths in load order — the order `gt_ids` arrived in.
    gt_anns: Vec<GtRef>,
    /// Index into `gt_anns` -> column in the pair's IoU matrix.
    gt_iou_indices: Vec<usize>,
    /// Detections score-descending and truncated to `max_det`.
    dt_anns: Vec<DtRef>,
    /// Position in `dt_anns` -> row in the pair's IoU matrix.
    dt_iou_indices: Vec<usize>,
    dt_scores: Vec<f64>,
    /// `(position in the pair's id list, detection)`, the score sort's
    /// working array.
    dt_sort: Vec<(usize, DtRef)>,
    /// The pair's similarity matrix, looked up once instead of per area range.
    iou_matrix: Option<&'a IouMatrix>,
    /// Positions in `dt_anns`, ascending, of the detections that reach the
    /// lowest threshold with some ground truth: the only ones an area range
    /// can match. Most of a detector's output reaches none, and the matcher is
    /// not given it.
    contenders: Vec<usize>,
    /// The last image's index groups on either side: pairs come image by
    /// image, so an image is looked up once for all its pairs.
    gt_groups: ImageGroups<'a>,
    dt_groups: ImageGroups<'a>,
}

/// One image's `(category, start, len)` groups of an [`AnnIndex`], kept while
/// consecutive pairs share the image.
#[derive(Default)]
struct ImageGroups<'a> {
    img_id: Option<u64>,
    groups: &'a [(u64, u32, u32)],
}

impl<'a> ImageGroups<'a> {
    /// [`get_anns_static`](super::COCOeval::get_anns_static), with the image
    /// looked up only when it changed when categories are kept apart.
    fn ids(
        &mut self,
        index: &'a AnnIndex,
        params: &crate::params::Params,
        img_id: u64,
        cat_id: u64,
    ) -> AnnIds<'a> {
        if !params.use_cats {
            return super::COCOeval::get_anns_static(index, params, img_id, cat_id);
        }
        if self.img_id != Some(img_id) {
            self.groups = index.groups_of(img_id);
            self.img_id = Some(img_id);
        }
        Cow::Borrowed(index.ids_in(self.groups, cat_id))
    }
}

/// Ground truths for one cell, partitioned non-ignored-first.
///
/// The matcher's contract requires that partition: positions
/// `[0, num_not_ignored)` are non-ignored and the rest are ignored, so a
/// position's ignore flag is [`ignored`](Self::ignored). Fields suffixed
/// `_sorted` are in partitioned order; [`order`](Self::order) maps a position
/// back to the pair's load-order `gt_anns`. [`partition_gt`] refills it per
/// area range.
#[derive(Default)]
struct GtView {
    /// [`gt_flags`] per ground truth in load order: what the partition reads.
    flags: Vec<(bool, bool)>,
    /// Partitioned position -> index into the pair's `gt_anns`.
    order: Vec<usize>,
    /// Whether each GT counts toward the recall denominator — see
    /// [`EvalImg::gt_in_denominator`].
    in_denominator_sorted: Vec<bool>,
    iscrowd_sorted: Vec<bool>,
    /// Open Images only; empty otherwise. Guarded by `is_oid` at every use.
    is_group_of_sorted: Vec<bool>,
    num_not_ignored: usize,
    /// Count of `in_denominator_sorted` — [`EvalImg::num_gt_in_denominator`].
    num_in_denominator: usize,
}

impl GtView {
    fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether matching ignores the GT at a partitioned position.
    fn ignored(&self, gi: usize) -> bool {
        gi >= self.num_not_ignored
    }

    /// Annotation id at a partitioned position.
    fn id_at(&self, pair: &PairCell<'_>, gi: usize) -> u64 {
        pair.gt_anns[self.order[gi]].id
    }
}

/// One area range's working state: the ground-truth partition, the reordered
/// IoU matrix, and the match outcome. [`match_area`] refills it, so a run of
/// pairs allocates these once; allocated per cell, they were a dozen small
/// vectors, and on many small cells that cost more than the matching.
#[derive(Default)]
pub(super) struct MatchScratch {
    gt: GtView,
    /// [`ignored_unless_matched`] per detection, in score order.
    dt_ignore_unless_matched: Vec<bool>,
    /// The pair's IoU matrix in the layout the matcher reads — see
    /// [`reordered_iou`].
    iou_flat: Vec<f64>,
    /// Open Images only: the group-of flags inverted.
    phase2_eligible: Vec<bool>,
    greedy: GreedyMatches,
    candidates: crate::primitives::greedy::Candidates,
    /// Open Images only: per threshold and contender, whether the detection
    /// scored its group-of box — see `primitives::greedy::match_group_of`.
    credited: ThreshMatrix<bool>,
    outcome: MatchOutcome,
}

/// What one fan-out slot reuses from pair to pair: the gathered pair and the
/// matcher's working state.
#[derive(Default)]
pub(super) struct PairScratch<'a> {
    pair: PairCell<'a>,
    cell: MatchScratch,
    lean: LeanScratch,
}

/// What [`push_pair_lean`] keeps across a pair's area ranges: per range, the
/// ground-truth ignore flags it partitioned on, the range whose match it
/// reads, and the match of each range that ran the matcher.
#[derive(Default)]
struct LeanScratch {
    ignore_of: Vec<Vec<bool>>,
    matches_of: Vec<GreedyMatches>,
}

/// What `accumulate()` reads from every (image, category) pair `evaluate()`
/// gathered, and nothing else: the score list once, and per area range the
/// ground-truth denominator plus a matched bit and an ignore bit per detection
/// per IoU threshold — in flat arenas, one header per pair pointing into them.
///
/// An [`EvalImg`] carries the same cell with every id, the ground-truth side of
/// the match, and its own copy of the scores, one per area range. This holds
/// no vector per pair and no record per area range. `evaluate()` builds it
/// through [`Cells::build`]; `EvalImg`s are built by
/// [`COCOeval::eval_imgs`](super::COCOeval::eval_imgs) on first access.
#[derive(Debug, Clone, Default)]
pub(super) struct Cells {
    /// One per pair, plus a sentinel whose offsets are the arenas' lengths,
    /// so a pair's score count is the gap to the next header.
    pairs: Vec<PairHeader>,
    /// IoU thresholds and area ranges at evaluate time: how many flags each
    /// detection has per area range, and how many area-range blocks a pair has.
    n_thr: usize,
    n_areas: usize,
    /// Every pair's scores, score-descending and cut at `max_det`, back to back.
    scores: Vec<f64>,
    /// Per pair, per area range: how many ground truths count toward recall.
    num_gt: Vec<u32>,
    /// Per pair, from a word boundary: `nd` fields of `2 * n_areas * n_thr`
    /// bits — per detection, its matched flag at each threshold of each area
    /// range, area-range-major, then its ignore flags in the same order.
    /// Detection-major because `accumulate()` reads a detection's flags at
    /// every threshold and area range together: with COCO's 10 thresholds
    /// and 4 ranges, a detection's matched flags are one read and its ignore
    /// flags another.
    bits: Vec<u64>,
}

/// One pair's place in the [`Cells`] arenas.
#[derive(Debug, Clone, Copy, Default)]
struct PairHeader {
    image_id: u64,
    category_id: u64,
    scores_start: u32,
    /// Word index into `bits`.
    bits_start: u32,
}

impl PairHeader {
    /// The header past the last pair: its offsets are the arenas' lengths, so
    /// the last pair's score count is the gap to it like every other's.
    fn sentinel(n_scores: usize, n_words: usize) -> Self {
        PairHeader {
            scores_start: arena_index(n_scores),
            bits_start: arena_index(n_words),
            ..PairHeader::default()
        }
    }
}

/// One (image, category, area range) cell: a pair's index in [`Cells`] and
/// which of its area ranges, by evaluate-time position.
#[derive(Debug, Clone, Copy)]
pub(super) struct CellRef {
    pair: u32,
    area: u32,
}

impl CellRef {
    pub(super) fn new(pair: usize, area: usize) -> Self {
        CellRef {
            pair: arena_index(pair),
            area: arena_index(area),
        }
    }

    pub(super) fn pair(self) -> usize {
        self.pair as usize
    }

    pub(super) fn area(self) -> usize {
        self.area as usize
    }
}

/// Arena positions are `u32`, like annotation index positions.
pub(super) fn arena_index(i: usize) -> u32 {
    u32::try_from(i).expect("cell arena positions are u32")
}

/// The bit words a pair of `nd` detections takes: `2 * n_thr` flags per
/// detection per area range, packed end to end, a detection's together.
fn words_for(n_thr: usize, n_areas: usize, nd: usize) -> usize {
    (2 * n_thr * n_areas * nd).div_ceil(64)
}

impl Cells {
    /// The arena for `pairs`, sized exactly before anything is written: `nd`
    /// says how many scores a pair will push (`None` for one with nothing to
    /// gather), then `fill` writes each run of pairs through its
    /// [`CellWriter`] into that run's window of every arena. With
    /// `Some(run_len)`, runs of `run_len` pairs (at least one) are counted and
    /// written in parallel; with `None`, all of `pairs` is one run on the
    /// calling thread. `fill` must push exactly the pairs `nd` admitted, with
    /// those counts.
    pub(super) fn build(
        params: &Params,
        pairs: &[(u64, u64)],
        run_len: Option<usize>,
        nd: impl Fn(u64, u64) -> Option<usize> + Sync,
        fill: impl Fn(&[(u64, u64)], &mut CellWriter<'_>) + Sync,
    ) -> Self {
        let (n_thr, n_areas) = (params.iou_thrs.len(), params.area_ranges.len());
        // Per run: pairs kept, scores, and bit words.
        let count_run = |run: &[(u64, u64)]| {
            run.iter()
                .filter_map(|&(img_id, cat_id)| nd(img_id, cat_id))
                .fold((0, 0, 0), |(p, s, w), nd| {
                    (p + 1, s + nd, w + words_for(n_thr, n_areas, nd))
                })
        };
        let runs: Vec<(usize, usize, usize)> = match run_len {
            Some(run_len) => pairs
                .par_chunks(run_len)
                .fork_safe()
                .map(count_run)
                .collect(),
            None => vec![count_run(pairs)],
        };
        let (n_pairs, n_scores, n_words) =
            runs.iter().fold((0, 0, 0), |(p, s, w), &(rp, rs, rw)| {
                (p + rp, s + rs, w + rw)
            });
        // The headers in parallel when the runs are: `vec!` clones a struct
        // element by element on one thread, and at a detector's pair count
        // they are megabytes.
        let headers = if run_len.is_some() {
            (0..n_pairs + 1)
                .into_par_iter()
                .fork_safe()
                .map(|_| PairHeader::default())
                .collect()
        } else {
            vec![PairHeader::default(); n_pairs + 1]
        };
        let mut cells = Cells {
            pairs: headers,
            n_thr,
            n_areas,
            scores: vec![0.0; n_scores],
            num_gt: vec![0; n_pairs * n_areas],
            bits: vec![0; n_words],
        };
        cells.pairs[n_pairs] = PairHeader::sentinel(n_scores, n_words);
        // One writer per run, over disjoint windows of every arena.
        let (mut ph, mut sc, mut ng, mut bw) = (
            &mut cells.pairs[..n_pairs],
            &mut cells.scores[..],
            &mut cells.num_gt[..],
            &mut cells.bits[..],
        );
        let mut writers = Vec::with_capacity(runs.len());
        let (mut scores_base, mut bits_base) = (0, 0);
        for &(p, s, w) in &runs {
            let (pairs, rest) = std::mem::take(&mut ph).split_at_mut(p);
            ph = rest;
            let (scores, rest) = std::mem::take(&mut sc).split_at_mut(s);
            sc = rest;
            let (num_gt, rest) = std::mem::take(&mut ng).split_at_mut(p * n_areas);
            ng = rest;
            let (bits, rest) = std::mem::take(&mut bw).split_at_mut(w);
            bw = rest;
            writers.push(CellWriter {
                n_thr,
                n_areas,
                pairs,
                scores,
                num_gt,
                bits,
                scores_base,
                bits_base,
                n_pairs: 0,
                n_scores: 0,
                n_words: 0,
                nd: 0,
                areas_done: n_areas,
                bit: 0,
            });
            scores_base += s;
            bits_base += w;
        }
        let write = |(writer, run): (&mut CellWriter<'_>, &[(u64, u64)])| {
            fill(run, writer);
            debug_assert!(writer.is_full(), "a run wrote what its layout pass counted");
        };
        match run_len {
            Some(run_len) => writers
                .par_iter_mut()
                .fork_safe()
                .zip(pairs.par_chunks(run_len).fork_safe())
                .for_each(write),
            None => write((&mut writers[0], pairs)),
        }
        cells
    }

    /// One arena from runs of pairs picked out of others, in the order
    /// given, with their offsets rebased: `finalize()`'s per-image gather in
    /// `StreamingEval`. Every pair's bits start on a word boundary
    /// ([`words_for`] rounds up per pair), so a run's words copy without
    /// repacking. `params` fixes the row and block counts, which every source
    /// must share.
    pub(super) fn gather<'a>(
        params: &Params,
        runs: impl IntoIterator<Item = (&'a Cells, std::ops::Range<usize>)>,
    ) -> Self {
        let (n_thr, n_areas) = (params.iou_thrs.len(), params.area_ranges.len());
        // Sized up front: one run per image, and growing the arenas run by
        // run copied each of them several times over.
        let runs: Vec<(&Cells, std::ops::Range<usize>)> = runs.into_iter().collect();
        let (mut n_pairs, mut n_scores, mut n_words) = (0, 0, 0);
        for (src, range) in &runs {
            let (first, end) = (&src.pairs[range.start], &src.pairs[range.end]);
            n_pairs += range.len();
            n_scores += (end.scores_start - first.scores_start) as usize;
            n_words += (end.bits_start - first.bits_start) as usize;
        }
        let mut out = Cells {
            pairs: Vec::with_capacity(n_pairs + 1),
            n_thr,
            n_areas,
            scores: Vec::with_capacity(n_scores),
            num_gt: Vec::with_capacity(n_pairs * n_areas),
            bits: Vec::with_capacity(n_words),
        };
        for (src, range) in runs {
            debug_assert_eq!((src.n_thr, src.n_areas), (n_thr, n_areas));
            debug_assert!(range.end <= src.len());
            let (first, end) = (&src.pairs[range.start], &src.pairs[range.end]);
            let (s0, s1) = (first.scores_start as usize, end.scores_start as usize);
            let (w0, w1) = (first.bits_start as usize, end.bits_start as usize);
            let (scores_base, bits_base) = (out.scores.len(), out.bits.len());
            out.pairs
                .extend(src.pairs[range.clone()].iter().map(|h| PairHeader {
                    scores_start: arena_index(scores_base + h.scores_start as usize - s0),
                    bits_start: arena_index(bits_base + h.bits_start as usize - w0),
                    ..*h
                }));
            out.scores.extend_from_slice(&src.scores[s0..s1]);
            out.num_gt
                .extend_from_slice(&src.num_gt[range.start * n_areas..range.end * n_areas]);
            out.bits.extend_from_slice(&src.bits[w0..w1]);
        }
        out.pairs
            .push(PairHeader::sentinel(out.scores.len(), out.bits.len()));
        out
    }

    /// The arenas as little-endian bytes: per pair header (ids, then the two
    /// arena offsets, sentinel included), the scores, `num_gt`, and the bit
    /// words. The inverse of [`Cells::from_le_bytes`]; counts travel apart.
    pub(super) fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for h in &self.pairs {
            out.extend_from_slice(&h.image_id.to_le_bytes());
            out.extend_from_slice(&h.category_id.to_le_bytes());
            out.extend_from_slice(&h.scores_start.to_le_bytes());
            out.extend_from_slice(&h.bits_start.to_le_bytes());
        }
        for s in &self.scores {
            out.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        for n in &self.num_gt {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for w in &self.bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    /// `(pairs, scores, bit words)` — the counts [`Cells::from_le_bytes`] needs.
    pub(super) fn arena_sizes(&self) -> (usize, usize, usize) {
        (self.len(), self.scores.len(), self.bits.len())
    }

    /// Rebuild an arena from [`Cells::write_le_bytes`]'s output, checking
    /// every offset so that malformed input is an error here rather than an
    /// out-of-bounds read in `accumulate()`.
    pub(super) fn from_le_bytes(
        (n_thr, n_areas): (usize, usize),
        (n_pairs, n_scores, n_words): (usize, usize, usize),
        bytes: &[u8],
    ) -> Result<Self, String> {
        // Every size is checked: the counts come from the caller's header,
        // and on a 32-bit target even an honest 64-bit state can overflow.
        let sizes = (|| {
            let head = n_pairs.checked_add(1)?.checked_mul(24)?;
            let sc = n_scores.checked_mul(8)?;
            let ng = n_pairs.checked_mul(n_areas)?.checked_mul(4)?;
            let bw = n_words.checked_mul(8)?;
            let total = head.checked_add(sc)?.checked_add(ng)?.checked_add(bw)?;
            Some((head, sc, ng, total))
        })();
        let (head_len, sc_len, ng_len, want) = sizes.ok_or("arena sizes overflow")?;
        if bytes.len() != want {
            return Err(format!(
                "expected {want} bytes of cells, found {}",
                bytes.len()
            ));
        }
        let (head, rest) = bytes.split_at(head_len);
        let (sc, rest) = rest.split_at(sc_len);
        let (ng, bw) = rest.split_at(ng_len);
        let u64_at = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("8 bytes"));
        let u32_at = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
        let pairs: Vec<PairHeader> = head
            .chunks_exact(24)
            .map(|c| PairHeader {
                image_id: u64_at(&c[0..8]),
                category_id: u64_at(&c[8..16]),
                scores_start: u32_at(&c[16..20]),
                bits_start: u32_at(&c[20..24]),
            })
            .collect();
        // Offsets: start at zero, end at the arena lengths, and every pair's
        // words are exactly what its score count needs.
        let sentinel = &pairs[n_pairs];
        if pairs[0].scores_start != 0
            || pairs[0].bits_start != 0
            || sentinel.scores_start as usize != n_scores
            || sentinel.bits_start as usize != n_words
        {
            return Err("pair offsets do not span the arenas".into());
        }
        for w in pairs.windows(2) {
            let nd = (w[1].scores_start as usize)
                .checked_sub(w[0].scores_start as usize)
                .ok_or("pair score offsets decrease")?;
            let words = (w[1].bits_start as usize).checked_sub(w[0].bits_start as usize);
            // `words_for`, checked: `n_thr` and `n_areas` come from the header.
            let need = 2usize
                .checked_mul(n_thr)
                .and_then(|b| b.checked_mul(n_areas))
                .and_then(|b| b.checked_mul(nd))
                .map(|bits| bits.div_ceil(64));
            if need.is_none() || words != need {
                return Err("pair bit offsets do not match their score counts".into());
            }
        }
        Ok(Cells {
            pairs,
            n_thr,
            n_areas,
            scores: sc
                .chunks_exact(8)
                .map(|b| f64::from_bits(u64_at(b)))
                .collect(),
            num_gt: ng.chunks_exact(4).map(u32_at).collect(),
            bits: bw.chunks_exact(8).map(u64_at).collect(),
        })
    }

    /// The number of pairs.
    pub(super) fn len(&self) -> usize {
        self.pairs.len().saturating_sub(1)
    }

    /// The pair's image and category ids.
    pub(super) fn ids(&self, pair: usize) -> (u64, u64) {
        let h = &self.pairs[pair];
        (h.image_id, h.category_id)
    }

    /// The pair's scores, descending, cut at evaluate time's `max_det`.
    pub(super) fn scores(&self, pair: usize) -> &[f64] {
        let (start, end) = (
            self.pairs[pair].scores_start as usize,
            self.pairs[pair + 1].scores_start as usize,
        );
        &self.scores[start..end]
    }

    /// [`EvalImg::num_gt_in_denominator`] for the cell.
    pub(super) fn num_gt(&self, cell: CellRef) -> u32 {
        debug_assert!(cell.area() < self.n_areas);
        self.num_gt[cell.pair() * self.n_areas + cell.area()]
    }

    /// The cell's matched and ignore flags.
    pub(super) fn block(&self, cell: CellRef) -> Block<'_> {
        debug_assert!(cell.area() < self.n_areas);
        let nd = self.scores(cell.pair()).len();
        let lanes = self.n_thr * self.n_areas;
        Block {
            words: &self.bits,
            base: self.pairs[cell.pair()].bits_start as usize * 64 + cell.area() * self.n_thr,
            stride: 2 * lanes,
            ignore_at: lanes,
            nd,
            n_thr: self.n_thr,
        }
    }

    /// Detection `d` of `pair`'s matched flags and ignore flags at every
    /// evaluate-time threshold of every area range, area range `a`'s
    /// threshold `t` in bit `a * n_thr + t`: two reads, for thresholds times
    /// area ranges up to 64, COCO's 40 included.
    pub(super) fn all_flags(&self, pair: usize, d: usize) -> (u64, u64) {
        let lanes = self.n_thr * self.n_areas;
        debug_assert!(lanes <= 64 && d < self.scores(pair).len());
        let at = self.pairs[pair].bits_start as usize * 64 + d * 2 * lanes;
        (
            read_bits(&self.bits, at, lanes),
            read_bits(&self.bits, at + lanes, lanes),
        )
    }

    /// Thresholds and area ranges at evaluate time.
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.n_thr, self.n_areas)
    }
}

/// One cell's bits: per detection, `n_thr` matched flags at its place in the
/// detection's field, and `n_thr` ignore flags `ignore_at` bits on.
pub(super) struct Block<'a> {
    words: &'a [u64],
    /// Bit offset of the first detection's matched flags in this cell.
    base: usize,
    /// Bits from one detection's field to the next.
    stride: usize,
    /// Bits from a detection's matched flags to its ignore flags.
    ignore_at: usize,
    nd: usize,
    n_thr: usize,
}

impl Block<'_> {
    /// Detection `d`'s `EvalImg::dt_matched` flags at the thresholds in
    /// `rows`, at most 64 of them: threshold `rows.start + i` in bit `i`.
    pub(super) fn matched(&self, d: usize, rows: Range<usize>) -> u64 {
        debug_assert!(rows.end <= self.n_thr);
        self.field(d, 0, rows)
    }

    /// Detection `d`'s `EvalImg::dt_ignore` flags, as [`matched`](Self::matched).
    pub(super) fn ignore(&self, d: usize, rows: Range<usize>) -> u64 {
        debug_assert!(rows.end <= self.n_thr);
        self.field(d, self.ignore_at, rows)
    }

    /// [`matched`](Self::matched) and [`ignore`](Self::ignore) together.
    pub(super) fn flags(&self, d: usize, rows: Range<usize>) -> (u64, u64) {
        (self.matched(d, rows.clone()), self.ignore(d, rows))
    }

    fn field(&self, d: usize, offset: usize, rows: Range<usize>) -> u64 {
        debug_assert!(d < self.nd && rows.len() <= 64);
        read_bits(
            self.words,
            self.base + d * self.stride + offset + rows.start,
            rows.len(),
        )
    }
}

/// The `len` bits (at most 64) of `words` from bit `start`, the first in bit 0.
fn read_bits(words: &[u64], start: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let (word, offset) = (start / 64, start % 64);
    let mut bits = words[word] >> offset;
    if offset + len > 64 {
        bits |= words[word + 1] << (64 - offset);
    }
    if len < 64 {
        bits & ((1 << len) - 1)
    } else {
        bits
    }
}

/// ORs the low `len` bits (at most 64) of `value` into `words` from bit
/// `start`: [`read_bits`]'s inverse on zeroed words.
fn write_bits(words: &mut [u64], start: usize, len: usize, value: u64) {
    if len == 0 {
        return;
    }
    let (word, offset) = (start / 64, start % 64);
    words[word] |= value << offset;
    if offset + len > 64 {
        words[word + 1] |= value >> (64 - offset);
    }
}

/// One run's window of the [`Cells`] arenas, written pair by pair: a
/// [`begin_pair`](Self::begin_pair), then one [`push_area`](Self::push_area)
/// or [`push_area_unmatched`](Self::push_area_unmatched) per area range in
/// `params.area_ranges` order.
pub(super) struct CellWriter<'a> {
    n_thr: usize,
    n_areas: usize,
    pairs: &'a mut [PairHeader],
    scores: &'a mut [f64],
    num_gt: &'a mut [u32],
    bits: &'a mut [u64],
    /// Where the window starts in the whole arena: what headers record.
    scores_base: usize,
    bits_base: usize,
    /// How much of the window is written.
    n_pairs: usize,
    n_scores: usize,
    n_words: usize,
    /// The pair being written: its score count, how many of its area ranges
    /// are in, and where its bits start within `bits`.
    nd: usize,
    areas_done: usize,
    bit: usize,
}

impl CellWriter<'_> {
    /// Start a pair with its scores; its bit words are reserved here.
    pub(super) fn begin_pair(&mut self, image_id: u64, category_id: u64, scores: &[f64]) {
        debug_assert_eq!(
            self.areas_done, self.n_areas,
            "the previous pair pushed every area range"
        );
        self.pairs[self.n_pairs] = PairHeader {
            image_id,
            category_id,
            scores_start: arena_index(self.scores_base + self.n_scores),
            bits_start: arena_index(self.bits_base + self.n_words),
        };
        self.scores[self.n_scores..self.n_scores + scores.len()].copy_from_slice(scores);
        self.nd = scores.len();
        self.areas_done = 0;
        self.bit = self.n_words * 64;
        self.n_pairs += 1;
        self.n_scores += scores.len();
        self.n_words += words_for(self.n_thr, self.n_areas, scores.len());
    }

    /// The current pair's next area range: its denominator, then each
    /// detection's matched flags and ignore flags, one row per threshold.
    ///
    /// Only the detections in `contenders`, ascending, are read from the
    /// matrices. Any other is matched at no threshold, and ignored at all of
    /// them where `ignored_unless_matched` says so.
    pub(super) fn push_area(
        &mut self,
        num_gt: u32,
        contenders: impl Iterator<Item = usize>,
        ignored_unless_matched: &[bool],
        matched: &ThreshMatrix<bool>,
        ignore: &ThreshMatrix<bool>,
    ) {
        debug_assert!(self.areas_done < self.n_areas);
        debug_assert_eq!(
            (matched.num_rows(), matched.row_len()),
            (self.n_thr, self.nd)
        );
        debug_assert_eq!((ignore.num_rows(), ignore.row_len()), (self.n_thr, self.nd));
        debug_assert_eq!(ignored_unless_matched.len(), self.nd);
        self.num_gt[(self.n_pairs - 1) * self.n_areas + self.areas_done] = num_gt;
        let mut next = contenders.peekable();
        for (d, &ignored) in ignored_unless_matched.iter().enumerate() {
            if next.next_if_eq(&d).is_none() {
                self.push_unmatched(d, ignored);
                continue;
            }
            let (m_at, i_at) = self.fields_of(d);
            for (flags, at) in [(matched, m_at), (ignore, i_at)] {
                for rows in (0..self.n_thr).step_by(64) {
                    let len = (self.n_thr - rows).min(64);
                    let word = (0..len).fold(0, |w, t| w | u64::from(flags[(rows + t, d)]) << t);
                    write_bits(self.bits, at + rows, len, word);
                }
            }
        }
        self.areas_done += 1;
    }

    /// Where detection `d`'s matched flags and ignore flags under the current
    /// area range start.
    fn fields_of(&self, d: usize) -> (usize, usize) {
        let lanes = self.n_thr * self.n_areas;
        let m_at = self.bit + d * 2 * lanes + self.areas_done * self.n_thr;
        (m_at, m_at + lanes)
    }

    /// [`push_area`](Self::push_area) from the matcher's own result: detection
    /// `contenders[ci]` is matched at threshold `t` where `dt_gt[(t, ci)]`
    /// names a ground truth, and ignored there when that ground truth is past
    /// the `num_not_ignored` the partition keeps; any other detection as in
    /// `push_area`.
    pub(super) fn push_area_matches(
        &mut self,
        num_gt: u32,
        contenders: &[usize],
        ignored_unless_matched: &[bool],
        dt_gt: &ThreshMatrix<Option<usize>>,
        num_not_ignored: usize,
    ) {
        debug_assert!(self.areas_done < self.n_areas);
        debug_assert_eq!(
            (dt_gt.num_rows(), dt_gt.row_len()),
            (self.n_thr, contenders.len())
        );
        debug_assert_eq!(ignored_unless_matched.len(), self.nd);
        self.num_gt[(self.n_pairs - 1) * self.n_areas + self.areas_done] = num_gt;
        let mut next = contenders.iter().copied().enumerate().peekable();
        for (d, &ignored) in ignored_unless_matched.iter().enumerate() {
            let Some((ci, _)) = next.next_if(|&(_, c)| c == d) else {
                self.push_unmatched(d, ignored);
                continue;
            };
            let (m_at, i_at) = self.fields_of(d);
            for rows in (0..self.n_thr).step_by(64) {
                let len = (self.n_thr - rows).min(64);
                let (mut matched, mut ignore) = (0u64, 0u64);
                for t in 0..len {
                    let (m, i) = match dt_gt[(rows + t, ci)] {
                        Some(gi) => (true, gi >= num_not_ignored),
                        None => (false, ignored),
                    };
                    matched |= u64::from(m) << t;
                    ignore |= u64::from(i) << t;
                }
                write_bits(self.bits, m_at + rows, len, matched);
                write_bits(self.bits, i_at + rows, len, ignore);
            }
        }
        self.areas_done += 1;
    }

    /// The current pair's next area range when nothing in it can match: its
    /// denominator, no detection matched, and detection `d` ignored at every
    /// threshold where `ignored(d)`.
    pub(super) fn push_area_unmatched(&mut self, num_gt: u32, ignored: impl Fn(usize) -> bool) {
        debug_assert!(self.areas_done < self.n_areas);
        self.num_gt[(self.n_pairs - 1) * self.n_areas + self.areas_done] = num_gt;
        for d in 0..self.nd {
            self.push_unmatched(d, ignored(d));
        }
        self.areas_done += 1;
    }

    /// Detection `d`'s flags when nothing matches it: ignored at every
    /// threshold, or at none.
    fn push_unmatched(&mut self, d: usize, ignored: bool) {
        // The arena starts zeroed, so the matched flags need no write.
        if ignored {
            let (_, i_at) = self.fields_of(d);
            for rows in (0..self.n_thr).step_by(64) {
                let len = (self.n_thr - rows).min(64);
                write_bits(self.bits, i_at + rows, len, u64::MAX >> (64 - len));
            }
        }
    }

    /// Whether every arena window is written to its end.
    fn is_full(&self) -> bool {
        self.areas_done == self.n_areas
            && self.n_pairs == self.pairs.len()
            && self.n_scores == self.scores.len()
            && self.n_words == self.bits.len()
    }
}

/// Per-threshold match bookkeeping — the payload of an [`EvalImg`].
#[derive(Default)]
struct MatchOutcome {
    dt_matches: ThreshMatrix<u64>,
    gt_matches: ThreshMatrix<u64>,
    dt_matched: ThreshMatrix<bool>,
    gt_matched: ThreshMatrix<bool>,
    dt_ignore: ThreshMatrix<bool>,
}

/// The pair's ground-truth and detection ids, or `None` when both are empty.
///
/// pycocotools' `evaluateImg` skips a cell only when `len(gt) == 0 and
/// len(dt) == 0` on the *raw* per-(image, category) lists — before any area
/// range ignores anything and before the `max_det` cut — and that is the only
/// skip here too (outside LVIS; see [`gather_pair`] for LVIS's `0 < area < inf`
/// pre-filter). Anything narrower is wrong in a way AP never shows: a cell
/// with detections but no ground truth, every one of them outside the area
/// range, has nothing to match and moves no counter, yet its detections still
/// occupy ranks in `accumulate()`'s score order, and the score sampled at a
/// recall threshold (`eval["scores"]`) is read off that order. Dropping such
/// cells shifted those samples onto later detections.
fn pair_ids<'a>(
    ctx: &EvalImgContext<'a>,
    (img_id, cat_id): (u64, u64),
    gt_groups: &mut ImageGroups<'a>,
    dt_groups: &mut ImageGroups<'a>,
) -> Option<(AnnIds<'a>, AnnIds<'a>)> {
    let gt_ids = gt_groups.ids(ctx.gts.index(), ctx.params, img_id, cat_id);
    let dt_ids = dt_groups.ids(ctx.dets.index(), ctx.params, img_id, cat_id);
    (!gt_ids.is_empty() || !dt_ids.is_empty()).then_some((gt_ids, dt_ids))
}

/// Resolve one (image, category) pair's annotations into `pair`, once for all
/// area ranges, reusing its vectors.
///
/// Returns `false` when no ids exist on either side — or, in LVIS mode, when
/// no ground truth or detection passes [`lvis_area_admitted`] (`0 < area < inf`,
/// mirroring `lvis-api`'s `LVISEval._prepare()`). In COCO mode a pair with
/// raw detections stays alive even if `max_det == 0`.
///
/// The detection cap is applied *after* sorting, so it keeps the highest-scoring
/// detections rather than the first-loaded ones.
fn gather_pair<'a>(
    ctx: &EvalImgContext<'a>,
    img_id: u64,
    cat_id: u64,
    max_det: usize,
    pair: &mut PairCell<'a>,
) -> bool {
    let ids = pair_ids(
        ctx,
        (img_id, cat_id),
        &mut pair.gt_groups,
        &mut pair.dt_groups,
    );
    let Some((gt_ids, dt_ids)) = ids else {
        return false;
    };
    pair.img_id = img_id;
    pair.cat_id = cat_id;
    pair.max_det = max_det;

    let lvis = ctx.gt_rule.mode == EvalMode::Lvis;
    pair.gt_iou_indices.clear();
    pair.gt_anns.clear();
    for (raw_idx, &id) in gt_ids.iter().enumerate() {
        if let Some(ann) = ctx.gts.get(id) {
            if lvis && !lvis_area_admitted(ann.area) {
                continue;
            }
            let iou_idx = if lvis { pair.gt_anns.len() } else { raw_idx };
            pair.gt_iou_indices.push(iou_idx);
            pair.gt_anns.push(ann);
        }
    }

    pair.dt_sort.clear();
    if lvis {
        pair.dt_sort.extend(
            dt_ids
                .iter()
                .filter_map(|&id| {
                    let dt = ctx.dets.get(id)?;
                    lvis_area_admitted(dt.area).then_some(dt)
                })
                .enumerate(),
        );
    } else {
        pair.dt_sort
            .extend(dt_ids.iter().enumerate().filter_map(|(raw_idx, &id)| {
                let dt = ctx.dets.get(id)?;
                Some((raw_idx, dt))
            }));
    }
    // Check emptiness before truncating to `max_det`: only LVIS drops pairs
    // whose admitted annotations are both empty; COCO keeps DT-only pairs even
    // when `max_det == 0` (matching pycocotools).
    if lvis && pair.gt_anns.is_empty() && pair.dt_sort.is_empty() {
        return false;
    }
    // Stable, so tied scores keep load order; `accumulate()` ranks on the same key.
    pair.dt_sort
        .sort_by_key(|&(_, dt)| descending_score_key(dt.score));
    pair.dt_sort.truncate(max_det);
    // `lean_scores_len` mirrors the LVIS area admission check above so it
    // sizes the cell arenas identically.
    debug_assert_eq!(
        Some(pair.dt_sort.len()),
        lean_scores_len(ctx, img_id, cat_id, max_det)
    );

    pair.dt_iou_indices.clear();
    pair.dt_anns.clear();
    pair.dt_scores.clear();
    for &(iou_idx, dt) in &pair.dt_sort {
        pair.dt_iou_indices.push(iou_idx);
        pair.dt_anns.push(dt);
        pair.dt_scores.push(dt.score);
    }

    // `evaluate()` stores a matrix only where both sides have annotations.
    pair.iou_matrix = if pair.gt_anns.is_empty() || pair.dt_anns.is_empty() {
        None
    } else {
        ctx.ious.get(&(img_id, cat_id))
    };
    pair.contenders.clear();
    if let Some(ious) = pair.iou_matrix {
        let lowest = (ctx.match_floors.iter().copied()).fold(f64::INFINITY, f64::min);
        let contends = |&(_, &row): &(usize, &usize)| {
            // A detection with no row reads as zeros: see `reordered_iou`.
            let row = ious.row(row).unwrap_or(&[0.0]);
            row.iter().any(|&iou| iou >= lowest)
        };
        let rows = pair.dt_iou_indices.iter().enumerate();
        (pair.contenders).extend(rows.filter(contends).map(|(di, _)| di));
    }
    true
}

/// Decide which of the pair's ground truths this area range ignores, and
/// partition them non-ignored-first into `gt`.
///
/// Ignore rules are mode-dependent, each mode reading the flag its reference
/// reads and no other: COCO ignores `iscrowd` regions, and for keypoints
/// annotations with no labeled keypoints; LVIS ignores annotations flagged
/// `ignore`; Open Images holds group-of boxes out for its own pass.
fn partition_gt(gt: &mut GtView, pair: &PairCell<'_>, area_rng: [f64; 2], rule: GtRule) {
    let anns = pair.gt_anns.as_slice();
    let GtView {
        flags,
        order,
        in_denominator_sorted,
        iscrowd_sorted,
        is_group_of_sorted,
        num_not_ignored,
        num_in_denominator,
    } = gt;

    flags.clear();
    flags.extend(anns.iter().map(|ann| gt_flags(ann, area_rng, rule)));

    // Stable partition on the ignore flag: non-ignored first, load order kept
    // within each side. Tie order is observable through `evalImgs`.
    order.clear();
    order.extend((0..anns.len()).filter(|&i| !flags[i].0));
    *num_not_ignored = order.len();
    order.extend((0..anns.len()).filter(|&i| flags[i].0));

    in_denominator_sorted.clear();
    in_denominator_sorted.extend(order.iter().map(|&i| flags[i].1));
    *num_in_denominator = in_denominator_sorted.iter().filter(|&&x| x).count();
    iscrowd_sorted.clear();
    // Only COCO has crowd regions; lvis-api never reads `iscrowd`.
    if rule.mode == EvalMode::Coco {
        iscrowd_sorted.extend(order.iter().map(|&i| anns[i].flags.crowd()));
    }
    is_group_of_sorted.clear();
    if rule.mode == EvalMode::OpenImages {
        is_group_of_sorted.extend(order.iter().map(|&i| anns[i].flags.group_of()));
    }
}

/// One ground truth under one area range: whether matching ignores it, and
/// whether it counts toward the recall denominator.
///
/// `ignore` governs *matching*; `in_denominator` governs the *recall
/// denominator*. COCO's single `gtIgnore` cannot express "not matchable here"
/// and "counted" at once, which Open Images group-of boxes need: they are
/// held out of matching (the second pass in `match_cell` absorbs them) yet
/// still count as one ground truth. See `EvalImg::gt_in_denominator`.
fn gt_flags(ann: &GtRef, area_rng: [f64; 2], rule: GtRule) -> (bool, bool) {
    let a = ann.area;
    let area_ignore = a < area_rng[0] || a > area_rng[1];
    match rule.mode {
        EvalMode::OpenImages => (ann.flags.group_of() || area_ignore, !area_ignore),
        EvalMode::Lvis => {
            let ignore = ann.flags.lvis_ignore() || area_ignore;
            (ignore, !ignore)
        }
        EvalMode::Coco => {
            let mut ignore = ann.flags.crowd() || area_ignore;
            if rule.is_kp {
                ignore = ignore || ann.flags.no_labeled_keypoints();
            }
            (ignore, !ignore)
        }
    }
}

/// The ground-truth ignore rule of one `evaluate()`: the protocol, and
/// whether the run is keypoints, which adds COCO's no-labeled-keypoints rule.
///
/// Each protocol reads one flag, and they are three rules, not three names
/// for one:
///
/// | Mode | Flag | A detection on it | More detections on it |
/// |---|---|---|---|
/// | COCO | `iscrowd` | ignored, matched by IoA | ignored too: a region absorbs any number |
/// | LVIS | `ignore` | ignored, matched by IoU | false positives: one match, as any instance |
/// | Open Images | `IsGroupOf` | a true positive, matched by IoA | ignored |
///
/// pycocotools reads a ground truth's `ignore` and then overwrites it with
/// `iscrowd`; lvis-api reads `ignore` and passes `iscrowd = 0` for every
/// ground truth. So a flag from another protocol's vocabulary is inert here,
/// as it is in the reference.
#[derive(Debug, Clone, Copy)]
pub(super) struct GtRule {
    pub(super) mode: EvalMode,
    pub(super) is_kp: bool,
}

/// Whether a detection is ignored when nothing matches it: it falls outside
/// the area range, or LVIS does not count its category on the image
/// (`not_exhaustive_cat`). A match replaces this with the matched ground
/// truth's ignore flag.
fn ignored_unless_matched(dt: &DtRef, area_rng: [f64; 2], not_exhaustive_cat: bool) -> bool {
    let a = dt.area;
    not_exhaustive_cat || a < area_rng[0] || a > area_rng[1]
}

/// Flag the pair's detections that are ignored unless matched under this area
/// range, into `out`.
fn area_filter_dt(
    out: &mut Vec<bool>,
    pair: &PairCell<'_>,
    area_rng: [f64; 2],
    not_exhaustive_cat: bool,
) {
    out.clear();
    out.extend(
        pair.dt_anns
            .iter()
            .map(|dt| ignored_unless_matched(dt, area_rng, not_exhaustive_cat)),
    );
}

/// Reorder the cell's IoU matrix into `flat`, the row-major `[D*G]` layout the
/// matcher expects: a row per contender in score order, and columns
/// non-ignored-first.
fn reordered_iou(flat: &mut Vec<f64>, iou_mat: &IouMatrix, pair: &PairCell<'_>, gt: &GtView) {
    let (d, g) = (pair.contenders.len(), gt.len());
    flat.clear();
    flat.resize(d * g, 0.0);
    for (ci, &di) in pair.contenders.iter().enumerate() {
        // One row borrow per detection: the row index and its bounds test are
        // invariant across the whole GT scan below.
        let Some(row) = iou_mat.row(pair.dt_iou_indices[di]) else {
            continue;
        };
        for (gi_sorted, &gi_orig) in gt.order.iter().enumerate() {
            if let Some(&v) = row.get(pair.gt_iou_indices[gi_orig]) {
                flat[ci * g + gi_sorted] = v;
            }
        }
    }
}

/// Run the matcher over one cell into `s.outcome`, its indices translated
/// back to annotation ids. Reads the partition and detection flags
/// [`match_area`] left in `s`.
fn match_cell(ctx: &EvalImgContext<'_>, pair: &PairCell<'_>, s: &mut MatchScratch) {
    let is_oid = ctx.is_oid;
    let MatchScratch {
        gt,
        dt_ignore_unless_matched,
        iou_flat,
        phase2_eligible,
        greedy,
        candidates,
        credited,
        outcome,
        ..
    } = s;
    let MatchOutcome {
        dt_matches,
        gt_matches,
        dt_matched,
        gt_matched,
        dt_ignore,
    } = outcome;
    let dt_anns = pair.dt_anns.as_slice();
    let (d, g) = (dt_anns.len(), gt.len());
    let num_iou_thrs = ctx.params.iou_thrs.len();

    dt_matches.reset(num_iou_thrs, d, 0);
    gt_matches.reset(num_iou_thrs, g, 0);
    dt_matched.reset(num_iou_thrs, d, false);
    // Seeded with what an unmatched detection's ignore status is, so it holds
    // even when there is no IoU data at all; a match overwrites it below.
    dt_ignore.reset_repeat_row(num_iou_thrs, dt_ignore_unless_matched);

    let Some(iou_mat) = pair.iou_matrix else {
        // No detections and/or no ground truths: nothing matched.
        gt_matched.reset(num_iou_thrs, g, false);
        return;
    };

    reordered_iou(iou_flat, iou_mat, pair, gt);

    // The per-GT policy flags encode the mode: crowd GTs are re-matchable
    // (COCO/LVIS only); under OID `iscrowd` is irrelevant and group-of GTs are
    // held out of the fallback phase, to be matched in the separate pass below.
    //
    // Each mode's *other* mask is uniform, and `None` says so without building
    // it: materializing both was two vectors per cell to restate the matcher's
    // defaults. Only OID fills one, to invert the group-of flags.
    phase2_eligible.clear();
    if is_oid {
        phase2_eligible.extend(gt.is_group_of_sorted.iter().map(|&x| !x));
    }

    // Both matching phases share `ctx.match_floors` — pycocotools' clamped
    // thresholds. See the policy table in `primitives::greedy`.
    crate::primitives::greedy::greedy_match_into(
        (iou_flat, pair.contenders.len(), g),
        gt.num_not_ignored,
        GtMasks {
            rematchable: (ctx.gt_rule.mode == EvalMode::Coco)
                .then_some(gt.iscrowd_sorted.as_slice()),
            phase2_eligible: is_oid.then_some(phase2_eligible.as_slice()),
        },
        ctx.match_floors,
        candidates,
        greedy,
    );

    // Open Images second pass — group-of boxes, worth one ground truth each.
    // `primitives::greedy::match_group_of` owns the rule; `is_group_of_sorted`
    // is the candidate mask, since under OID `ignore` is `is_group_of ||
    // area_ignore`, so every group-of box is already in the ignored tail that
    // both greedy phases held it out of, and `in_denominator_sorted` says
    // which boxes the area range counts. "Inside" is IoA — see `iou.rs`,
    // where group-of columns are flagged crowd so `sim` selects
    // intersection-over-detection-area. Group-of is a minority annotation,
    // so most cells skip the pass and never read `credited`.
    let has_group_of = is_oid && gt.is_group_of_sorted.contains(&true);
    if has_group_of {
        crate::primitives::greedy::match_group_of(
            iou_flat,
            pair.contenders.len(),
            g,
            GroupOfBoxes {
                group_of: &gt.is_group_of_sorted,
                counted: &gt.in_denominator_sorted,
            },
            ctx.match_floors,
            greedy,
            credited,
        );
    }

    // Translate matched indices into annotation ids + ignore flags. Unmatched
    // detections keep the `ignore_unless_matched` flag they were seeded with.
    for t_idx in 0..num_iou_thrs {
        for (ci, &di) in pair.contenders.iter().enumerate() {
            let Some(gi) = greedy.dt_gt[(t_idx, ci)] else {
                continue;
            };
            dt_matches[(t_idx, di)] = gt.id_at(pair, gi);
            dt_matched[(t_idx, di)] = true;
            // A detection matched to an ignored GT is itself ignored — unless it
            // is the one that scores a group-of box.
            let credited_here = has_group_of && credited[(t_idx, ci)];
            dt_ignore[(t_idx, di)] = gt.ignored(gi) && !credited_here;
            // A crowd GT records the last detection it absorbed; a group-of box
            // records the one that scored it.
            let absorbed = has_group_of && gt.is_group_of_sorted[gi] && !credited_here;
            if !absorbed {
                gt_matches[(t_idx, gi)] = dt_anns[di].id;
            }
        }
    }
    // The matcher's buffer becomes the outcome's; the outcome's old one is
    // the matcher's to reset next cell.
    std::mem::swap(gt_matched, &mut greedy.gt_matched);
}

/// Match one area range of a gathered pair into `s`: the partitioned ground
/// truth and the match outcome, with the LVIS not-exhaustive rule applied.
///
/// `not_exhaustive_cat` — when true (LVIS mode), unmatched detections are ignored
/// rather than counted as false positives.
///
/// Every gathered pair yields a cell for every area range; the one skip is in
/// [`gather_pair`].
fn match_area(
    ctx: &EvalImgContext<'_>,
    pair: &PairCell<'_>,
    area_rng: [f64; 2],
    not_exhaustive_cat: bool,
    s: &mut MatchScratch,
) {
    partition_gt(&mut s.gt, pair, area_rng, ctx.gt_rule);
    area_filter_dt(
        &mut s.dt_ignore_unless_matched,
        pair,
        area_rng,
        not_exhaustive_cat,
    );
    match_cell(ctx, pair, s);
}

/// Whether LVIS admits an annotation of this area (`0 < area < inf`).
///
/// `lvis-api`'s `LVISEval._prepare()` fetches GTs and DTs through
/// `LVIS.get_ann_ids(img_ids=..., cat_ids=cat_ids)`, which defaults
/// `area_rng = [0, float("inf")]` with strict bounds (`area > 0` and
/// `area < inf`), silently dropping zero-area (and negative/non-finite)
/// ground truths and detections before `img_pl` and matching.
#[inline]
pub(super) fn lvis_area_admitted(area: f64) -> bool {
    area > 0.0 && area < f64::INFINITY
}

/// How many scores [`push_pair_lean`] will push for a pair, or `None` when
/// [`gather_pair`] would find nothing: the layout pass of [`Cells::build`].
pub(super) fn lean_scores_len(
    ctx: &EvalImgContext<'_>,
    img_id: u64,
    cat_id: u64,
    max_det: usize,
) -> Option<usize> {
    // `pair_ids`, the ground truth read only when it decides: a pair with
    // detections is gathered whatever its ground truth.
    let dt_ids = super::COCOeval::get_anns_static(ctx.dets.index(), ctx.params, img_id, cat_id);
    if ctx.gt_rule.mode == EvalMode::Lvis {
        let n_dt = dt_ids
            .iter()
            .filter(|&&id| {
                ctx.dets
                    .get(id)
                    .is_some_and(|dt| lvis_area_admitted(dt.area))
            })
            .count();
        if n_dt > 0 {
            return Some(n_dt.min(max_det));
        }
        let gt_ids = super::COCOeval::get_anns_static(ctx.gts.index(), ctx.params, img_id, cat_id);
        return gt_ids
            .iter()
            .any(|&id| {
                ctx.gts
                    .get(id)
                    .is_some_and(|gt| lvis_area_admitted(gt.area))
            })
            .then_some(0);
    }
    if !dt_ids.is_empty() {
        return Some(dt_ids.len().min(max_det));
    }
    let gt_ids = super::COCOeval::get_anns_static(ctx.gts.index(), ctx.params, img_id, cat_id);
    (!gt_ids.is_empty()).then_some(0)
}

/// One pair under every area range, written to `cells` as the record
/// `accumulate()` reads; nothing when the pair has neither ground truth nor
/// detections.
pub(super) fn push_pair_lean<'a>(
    ctx: &EvalImgContext<'a>,
    (img_id, cat_id): (u64, u64),
    max_det: usize,
    not_exhaustive_cat: bool,
    scratch: &mut PairScratch<'a>,
    cells: &mut CellWriter<'_>,
) {
    let PairScratch {
        pair,
        cell: s,
        lean,
    } = scratch;
    if !gather_pair(ctx, img_id, cat_id, max_det, pair) {
        return;
    }
    let pair = &*pair;
    cells.begin_pair(img_id, cat_id, &pair.dt_scores);
    // Without a contender — a pair with no ground truth or no detections, or
    // whose detections overlap too little — `match_cell` matches nothing, so the outcome needs no matcher: no
    // detection is matched, each keeps its `ignored_unless_matched` flag, and
    // the denominator counts what `gt_flags` counts. At 10x COCO val2017 that
    // is 96% of pairs. Debug builds check every such pair against the matcher.
    if pair.contenders.is_empty() {
        for ar in &ctx.params.area_ranges {
            let num_gt = pair
                .gt_anns
                .iter()
                .filter(|ann| gt_flags(ann, ar.range, ctx.gt_rule).1)
                .count();
            let ignored =
                |d: usize| ignored_unless_matched(&pair.dt_anns[d], ar.range, not_exhaustive_cat);
            #[cfg(debug_assertions)]
            {
                match_area(ctx, pair, ar.range, not_exhaustive_cat, s);
                debug_assert_eq!(s.gt.num_in_denominator, num_gt);
                for t in 0..ctx.params.iou_thrs.len() {
                    for d in 0..pair.dt_anns.len() {
                        debug_assert!(!s.outcome.dt_matched[(t, d)]);
                        debug_assert_eq!(s.outcome.dt_ignore[(t, d)], ignored(d));
                    }
                }
            }
            cells.push_area_unmatched(num_gt as u32, ignored);
        }
        return;
    }
    if ctx.is_oid {
        for ar in &ctx.params.area_ranges {
            match_area(ctx, pair, ar.range, not_exhaustive_cat, s);
            cells.push_area(
                s.gt.num_in_denominator as u32,
                pair.contenders.iter().copied(),
                &s.dt_ignore_unless_matched,
                &s.outcome.dt_matched,
                &s.outcome.dt_ignore,
            );
        }
        return;
    }
    // Outside Open Images, the matcher reads the area range only through the
    // ground-truth partition — which ground truths it ignores, and so their
    // order — and never the detections' area flags, which only seed the
    // ignore flag of a detection nothing matches. So a range that partitions
    // the pair as an earlier one did reads that range's match: on a pair
    // whose ground truths share a size bucket, `all` and that bucket do, and
    // so do the buckets that ignore every ground truth.
    let n_areas = ctx.params.area_ranges.len();
    lean.ignore_of.resize_with(n_areas, Vec::new);
    lean.matches_of.resize_with(n_areas, GreedyMatches::default);
    for (a, ar) in ctx.params.area_ranges.iter().enumerate() {
        partition_gt(&mut s.gt, pair, ar.range, ctx.gt_rule);
        area_filter_dt(
            &mut s.dt_ignore_unless_matched,
            pair,
            ar.range,
            not_exhaustive_cat,
        );
        let ignore = &mut lean.ignore_of[a];
        ignore.clear();
        ignore.extend(s.gt.flags.iter().map(|&(ignored, _)| ignored));
        let source = (0..a)
            .find(|&b| lean.ignore_of[b] == lean.ignore_of[a])
            .unwrap_or(a);
        if source == a {
            match_lean(ctx, pair, s, &mut lean.matches_of[a]);
        }
        cells.push_area_matches(
            s.gt.num_in_denominator as u32,
            &pair.contenders,
            &s.dt_ignore_unless_matched,
            &lean.matches_of[source].dt_gt,
            s.gt.num_not_ignored,
        );
    }
}

/// The matcher over one cell outside Open Images, into `out`: what
/// [`match_cell`] runs before it translates the result.
fn match_lean(
    ctx: &EvalImgContext<'_>,
    pair: &PairCell<'_>,
    s: &mut MatchScratch,
    out: &mut GreedyMatches,
) {
    debug_assert!(!ctx.is_oid);
    let iou_mat = pair
        .iou_matrix
        .expect("a pair with a contender has an IoU matrix");
    reordered_iou(&mut s.iou_flat, iou_mat, pair, &s.gt);
    crate::primitives::greedy::greedy_match_into(
        (&s.iou_flat, pair.contenders.len(), s.gt.len()),
        s.gt.num_not_ignored,
        GtMasks {
            rematchable: (ctx.gt_rule.mode == EvalMode::Coco)
                .then_some(s.gt.iscrowd_sorted.as_slice()),
            phase2_eligible: None,
        },
        ctx.match_floors,
        &mut s.candidates,
        out,
    );
}

/// One pair under the area ranges at `area_idxs` (indices into
/// `ctx.params.area_ranges`), as full [`EvalImg`]s written into `out` — one
/// slot per index, left `None` when the pair has neither ground truth nor
/// detections.
pub(super) fn evaluate_pair_full<'a>(
    ctx: &EvalImgContext<'a>,
    (img_id, cat_id): (u64, u64),
    max_det: usize,
    not_exhaustive_cat: bool,
    area_idxs: &[usize],
    scratch: &mut PairScratch<'a>,
    out: &mut [Option<EvalImg>],
) {
    let PairScratch { pair, cell: s, .. } = scratch;
    if !gather_pair(ctx, img_id, cat_id, max_det, pair) {
        return;
    }
    for (slot, &a_idx) in out.iter_mut().zip(area_idxs) {
        let area_rng = ctx.params.area_ranges[a_idx].range;
        match_area(ctx, pair, area_rng, not_exhaustive_cat, s);
        // The outcome matrices move out; the next cell's `reset` refills them.
        let (gt, outcome) = (&s.gt, &mut s.outcome);
        *slot = Some(EvalImg {
            image_id: pair.img_id,
            category_id: pair.cat_id,
            area_rng,
            max_det: pair.max_det,
            dt_ids: pair.dt_anns.iter().map(|a| a.id).collect(),
            gt_ids: (0..gt.len()).map(|gi| gt.id_at(pair, gi)).collect(),
            dt_matches: std::mem::take(&mut outcome.dt_matches),
            gt_matches: std::mem::take(&mut outcome.gt_matches),
            dt_matched: std::mem::take(&mut outcome.dt_matched),
            gt_matched: std::mem::take(&mut outcome.gt_matched),
            dt_scores: pair.dt_scores.clone(),
            gt_ignore: (0..gt.len()).map(|gi| gt.ignored(gi)).collect(),
            gt_in_denominator: gt.in_denominator_sorted.clone(),
            dt_ignore: std::mem::take(&mut outcome.dt_ignore),
        });
    }
}

/// One cell's similarity matrix: a row per detection and a column per ground
/// truth, in one row-major buffer. A vector per row cost an allocation per
/// detection, and with a ground truth or two per cell the row headers
/// outweighed the values.
///
/// Inside the detection driver the rows follow the cell's id lists. The
/// matrices [`COCOeval::iou_matrices`](crate::COCOeval::iou_matrices) hand out have their rows
/// in pycocotools' order instead; that method's doc says which.
#[derive(Debug, Clone)]
pub struct IouMatrix {
    cols: usize,
    values: Vec<f64>,
}

impl IouMatrix {
    /// `values` as rows of `cols`.
    pub(in crate::detection) fn new(values: Vec<f64>, cols: usize) -> Self {
        debug_assert!(cols > 0 && values.len() % cols == 0);
        Self { cols, values }
    }

    /// Detection `di`'s similarities, or `None` past the last row.
    pub fn row(&self, di: usize) -> Option<&[f64]> {
        self.values.get(di * self.cols..(di + 1) * self.cols)
    }

    /// Number of rows: one per detection.
    pub fn rows(&self) -> usize {
        self.values.len() / self.cols
    }

    /// Number of columns: one per ground truth.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The values, row-major, without a copy.
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }
}

/// Per-image, per-category evaluation result.
///
/// `#[non_exhaustive]`: evaluation families added later (panoptic, tracking) will
/// need fields here, and this keeps that additive rather than breaking. Construct
/// via evaluation, not by struct literal.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EvalImg {
    pub image_id: u64,
    pub category_id: u64,
    pub area_rng: [f64; 2],
    pub max_det: usize,
    /// Detection annotation IDs (sorted by score descending, truncated to max_det)
    pub dt_ids: Vec<u64>,
    /// Ground truth annotation IDs (sorted: non-ignored first, then ignored)
    pub gt_ids: Vec<u64>,
    /// Matched GT annotation id per IoU threshold: `dt_matches[(t, d)]` = GT id, or **0 as a
    /// sentinel for unmatched**. Do not use a non-zero check for presence — `Annotation.id`
    /// defaults to 0, so a real GT can have id=0. Use `dt_matched[(t, d)]` instead.
    pub dt_matches: ThreshMatrix<u64>,
    /// Matched DT annotation id per IoU threshold: `gt_matches[(t, g)]` = DT id, or **0 as a
    /// sentinel for unmatched**. Same caveat as `dt_matches`. Use `gt_matched[(t, g)]` instead.
    pub gt_matches: ThreshMatrix<u64>,
    /// Whether each detection was matched at each IoU threshold. Authoritative presence check;
    /// avoids the id=0 sentinel ambiguity in `dt_matches`.
    pub dt_matched: ThreshMatrix<bool>,
    /// Whether each GT was matched at each IoU threshold. Authoritative presence check;
    /// avoids the id=0 sentinel ambiguity in `gt_matches`.
    pub gt_matched: ThreshMatrix<bool>,
    /// Detection scores
    pub dt_scores: Vec<f64>,
    /// Whether each GT is ignored *for matching*
    pub gt_ignore: Vec<bool>,
    /// Whether each GT counts toward the recall denominator.
    ///
    /// Equal to `!gt_ignore` in every mode except Open Images, where a group-of
    /// box is held out of matching yet still counts as one ground truth — the
    /// protocol scores an undetected group-of box as a single false negative.
    /// Consumers computing `num_gt` must read this, not `gt_ignore`.
    pub gt_in_denominator: Vec<bool>,
    /// Whether each detection is ignored per IoU threshold
    pub dt_ignore: ThreshMatrix<bool>,
}

impl EvalImg {
    /// How many ground truths in this cell count toward recall.
    ///
    /// Use this rather than counting `!gt_ignore` — see
    /// [`gt_in_denominator`](Self::gt_in_denominator) for when the two differ.
    pub fn num_gt_in_denominator(&self) -> usize {
        self.gt_in_denominator.iter().filter(|&&x| x).count()
    }

    /// Whether ground truth `gi` is a *scored* miss when unmatched.
    ///
    /// The false-negative counterpart of
    /// [`num_gt_in_denominator`](Self::num_gt_in_denominator). Tallying false
    /// negatives from `!gt_ignore` instead disagrees with the recall the same
    /// evaluation reports.
    pub fn counts_as_miss(&self, gi: usize) -> bool {
        self.gt_in_denominator.get(gi).copied().unwrap_or(false)
    }
}

/// Read-only context shared across all [`gather_pair`]/[`match_area`] calls
/// within a single [`COCOeval::evaluate`](super::COCOeval::evaluate) invocation.
pub(super) struct EvalImgContext<'a> {
    pub(super) gts: Gts<'a>,
    pub(super) dets: Dets<'a>,
    pub(super) params: &'a Params,
    pub(super) ious: &'a HashMap<(u64, u64), IouMatrix>,
    /// Whether the evaluator runs Open Images, and the ground-truth ignore
    /// rule: resolved once, since both are read per pair.
    pub(super) is_oid: bool,
    pub(super) gt_rule: GtRule,
    /// `params.iou_thrs` with pycocotools' match floor applied
    /// ([`crate::primitives::greedy::coco_match_floor`]). Resolved once per
    /// `evaluate()` rather than per image-category pair: this is read inside a
    /// rayon fan-out over every (category, area range, image) tuple, so deriving
    /// it at the call site would allocate a short `Vec` hundreds of thousands of
    /// times per evaluation.
    pub(super) match_floors: &'a [f64],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::COCO;
    use crate::detection::COCOeval;
    use crate::params::{AreaRange, IouType};
    use crate::types::{Annotation, Category, Dataset, Image};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Ground truth of every size, some of it crowd or LVIS-ignored, with
    /// detections jittered off it and noise: area ranges then split, and
    /// often repeat, a pair's partition.
    fn datasets(rng: &mut StdRng) -> (COCO, COCO) {
        let images: Vec<Image> = (1..=24)
            .map(|id| Image {
                id,
                width: 640,
                height: 480,
                neg_category_ids: if id % 5 == 0 { vec![2] } else { vec![] },
                not_exhaustive_category_ids: if id % 4 == 0 { vec![3] } else { vec![] },
                ..Default::default()
            })
            .collect();
        let categories: Vec<Category> = (1..=4)
            .map(|id| Category {
                id,
                name: format!("c{id}"),
                ..Default::default()
            })
            .collect();
        let (mut gts, mut dts) = (Vec::new(), Vec::new());
        for img in 1..=23u64 {
            for _ in 0..rng.random_range(0..9) {
                let side = [8.0, 40.0, 70.0, 200.0][rng.random_range(0..4)];
                let (w, h) = (side * rng.random_range(0.8..1.2), side);
                let (x, y) = (rng.random_range(0.0..300.0), rng.random_range(0.0..200.0));
                let mut ann = Annotation {
                    id: gts.len() as u64 + 1,
                    image_id: img,
                    category_id: rng.random_range(1..=4),
                    bbox: Some([x, y, w, h]),
                    area: Some(w * h),
                    iscrowd: rng.random_bool(0.1),
                    is_group_of: Some(rng.random_bool(0.1)),
                    ..Default::default()
                };
                if rng.random_bool(0.1) {
                    ann.extra.insert("ignore", serde_json::json!(1));
                }
                for _ in 0..rng.random_range(0..4) {
                    let mut j = |v: f64| v + rng.random_range(-0.3..0.3) * side;
                    let b = [j(x), j(y), w, h];
                    dts.push(Annotation {
                        id: 10_000 + dts.len() as u64,
                        image_id: img,
                        category_id: ann.category_id,
                        bbox: Some(b),
                        area: Some(b[2] * b[3]),
                        score: Some((rng.random_range(0..20) as f64) / 20.0),
                        ..Default::default()
                    });
                }
                gts.push(ann);
            }
            for _ in 0..rng.random_range(0..3) {
                let b = [rng.random_range(0.0..400.0), 10.0, 30.0, 30.0];
                dts.push(Annotation {
                    id: 10_000 + dts.len() as u64,
                    image_id: img,
                    category_id: rng.random_range(1..=4),
                    bbox: Some(b),
                    area: Some(900.0),
                    score: Some(rng.random_range(0.0..1.0)),
                    ..Default::default()
                });
            }
        }
        let dataset = |annotations| Dataset {
            info: None,
            images: images.clone(),
            annotations,
            categories: categories.clone(),
            licenses: vec![],
        };
        (
            COCO::from_dataset(dataset(gts)),
            COCO::from_dataset(dataset(dts)),
        )
    }

    fn area(lo: f64, hi: f64) -> AreaRange {
        AreaRange {
            label: format!("{lo}-{hi}"),
            range: [lo, hi],
        }
    }

    /// What `accumulate()` reads from the lean cells — each pair's scores,
    /// denominators and flags — is what the full per-image records hold, under
    /// every protocol, ranges that repeat or overlap, a detection cap, and
    /// pooled categories.
    #[test]
    fn lean_cells_hold_what_the_full_records_hold() {
        let mut rng = StdRng::seed_from_u64(0x1EA4);
        for round in 0..12 {
            let (gt, dt) = datasets(&mut rng);
            let mut ev = match round % 3 {
                0 => COCOeval::new(gt, dt, IouType::Bbox),
                1 => COCOeval::new_lvis(gt, dt, IouType::Bbox),
                _ => COCOeval::new_oid(gt, dt, None),
            };
            ev.params.iou_thrs = vec![0.1, 0.3, 0.5, 0.75, 0.9];
            ev.params.area_ranges = match round % 4 {
                0 => vec![
                    area(0.0, 1e10),
                    area(0.0, 1024.0),
                    area(1024.0, 9216.0),
                    area(9216.0, 1e10),
                ],
                1 => vec![
                    area(0.0, 1e10),
                    area(0.0, 1e10),
                    area(0.0, 3000.0),
                    area(0.0, 3000.0),
                ],
                2 => vec![area(1024.0, 9216.0), area(0.0, 1e10), area(500.0, 40_000.0)],
                _ => vec![area(0.0, 1e10)],
            };
            ev.params.max_dets = if round % 5 == 4 {
                vec![1, 3]
            } else {
                vec![100]
            };
            ev.params.use_cats = round % 6 != 5;
            ev.evaluate().expect("evaluable");
            let n_areas = ev.params.area_ranges.len();
            let records: HashMap<(u64, u64, usize), &EvalImg> = ev
                .eval_imgs()
                .chunks(n_areas)
                .flat_map(|chunk| chunk.iter().enumerate())
                .filter_map(|(a, e)| e.as_ref().map(|e| ((e.image_id, e.category_id, a), e)))
                .collect();
            let cells = &ev.cells;
            let t = ev.params.iou_thrs.len();
            for pair in 0..cells.len() {
                let (img, cat) = cells.ids(pair);
                for a in 0..n_areas {
                    let label = format!("round {round} pair ({img}, {cat}) area {a}");
                    let e = records[&(img, cat, a)];
                    let cell = CellRef::new(pair, a);
                    assert_eq!(cells.scores(pair), &e.dt_scores[..], "{label}: scores");
                    let num_gt = e.gt_in_denominator.iter().filter(|&&x| x).count();
                    assert_eq!(cells.num_gt(cell) as usize, num_gt, "{label}: num_gt");
                    let block = cells.block(cell);
                    for d in 0..e.dt_scores.len() {
                        // The two-word read `accumulate()` takes sees what
                        // the block sees, at this range's lanes.
                        if t * n_areas <= 64 {
                            let (m, i) = cells.all_flags(pair, d);
                            let lanes = |w: u64| (w >> (a * t)) & ((1 << t) - 1);
                            assert_eq!(
                                lanes(m),
                                block.matched(d, 0..t),
                                "{label}: det {d} matched word"
                            );
                            assert_eq!(
                                lanes(i),
                                block.ignore(d, 0..t),
                                "{label}: det {d} ignore word"
                            );
                        }
                        for ti in 0..t {
                            assert_eq!(
                                block.matched(d, ti..ti + 1) == 1,
                                e.dt_matched[(ti, d)],
                                "{label}: matched at det {d} threshold {ti}"
                            );
                            assert_eq!(
                                block.ignore(d, ti..ti + 1) == 1,
                                e.dt_ignore[(ti, d)],
                                "{label}: ignore at det {d} threshold {ti}"
                            );
                        }
                    }
                }
            }
        }
    }
}
