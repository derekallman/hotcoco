//! Track mAP (`TrackMAP`) metrics for TAO and BURST tracking evaluation.
//!
//! A port of TrackEval's `trackeval/metrics/track_map.py` (commit `12c8791`):
//! evaluates track-level AP/AR across 10 IoU thresholds (`0.50:0.05:0.95`),
//! 101 recall thresholds (`0.00:0.01:1.00`), the `"all"` range, 3 area ranges
//! (`[0, 1024]`, `[1024, 9216]`, `[9216, 1e10]`), and 3 time ranges
//! (`[0, 3]`, `[3, 10]`, `[10, 1e5]`).
//!
//! Similarity computation stays in [`crate::primitives::sim`]; this module
//! consumes precomputed `[n_dt × n_gt]` 3D-IoU matrices per sequence and turns
//! them into match records and PR-interpolated AP/AR scores.

use serde::{Deserialize, Serialize};

use super::sum::pairwise_sum;

/// Number of IoU thresholds swept by `TrackMAP` (`0.50, 0.55, ..., 0.95`).
pub const NUM_IOU_THRESHOLDS: usize = 10;

/// Number of recall thresholds used for PR interpolation (`0.00, 0.01, ..., 1.00`).
pub const NUM_RECALL_THRESHOLDS: usize = 101;

/// Number of ignore-mask slices: `all` + 3 area ranges + 3 time ranges.
pub const NUM_RANGES: usize = 7;

/// Range labels in TrackEval's exact order.
pub const RANGE_LABELS: [&str; NUM_RANGES] = [
    "all", "area_s", "area_m", "area_l", "time_s", "time_m", "time_l",
];

const AREA_RANGES: [[f64; 2]; 3] = [[0.0, 1024.0], [1024.0, 9216.0], [9216.0, 1e10]];
const TIME_RANGES: [[f64; 2]; 3] = [[0.0, 3.0], [3.0, 10.0], [10.0, 1e5]];

/// How many of the [`RANGE_LABELS`] slices a run evaluates. The time slices
/// come last, so leaving them out leaves a prefix.
fn active_ranges(use_time_ranges: bool) -> usize {
    if use_time_ranges {
        NUM_RANGES
    } else {
        NUM_RANGES - TIME_RANGES.len()
    }
}

/// `np.arange(0.5, 0.96, 0.05)` as TrackEval constructs it: iterative addition
/// of `0.05` starting from `0.5` (matches IEEE-754 bits under numpy 1.23.5).
pub fn trackmap_iou_thresholds() -> [f64; NUM_IOU_THRESHOLDS] {
    let mut out = [0.0; NUM_IOU_THRESHOLDS];
    let mut x = 0.5;
    for slot in &mut out {
        *slot = x;
        x += 0.05;
    }
    out
}

/// `np.linspace(0.0, 1.0, 101, endpoint=True)`.
pub fn trackmap_rec_thresholds() -> [f64; NUM_RECALL_THRESHOLDS] {
    std::array::from_fn(|i| i as f64 / 100.0)
}

/// Options controlling [`evaluate_class_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackMapOptions {
    use_time_ranges: bool,
    max_detections: usize,
}

impl Default for TrackMapOptions {
    fn default() -> Self {
        Self {
            use_time_ranges: true,
            max_detections: 0,
        }
    }
}

impl TrackMapOptions {
    /// Sets whether time-duration slices (`time_s`, `time_m`, `time_l`) are
    /// evaluated (`true` by default).
    #[must_use]
    pub fn with_use_time_ranges(mut self, use_time_ranges: bool) -> Self {
        self.use_time_ranges = use_time_ranges;
        self
    }

    /// Sets the per-sequence maximum detection tracks considered (`0` =
    /// unlimited, default).
    ///
    /// Expects each sequence's `dt_scores` in [`evaluate_class_with`] to be
    /// finite and sorted in descending order (panics otherwise).
    #[must_use]
    pub fn with_max_detections(mut self, max_detections: usize) -> Self {
        self.max_detections = max_detections;
        self
    }

    /// Whether time-duration slices are evaluated.
    pub fn use_time_ranges(&self) -> bool {
        self.use_time_ranges
    }

    /// Per-sequence maximum detection tracks considered (`0` = unlimited).
    pub fn max_detections(&self) -> usize {
        self.max_detections
    }
}

/// Per-sequence track inputs for one `(sequence, class)` pair.
pub struct TrackMapSeqInput<'a> {
    /// Row-major `dt_scores.len() × gt_areas.len()` 3D trajectory IoU matrix.
    pub sims: &'a [f64],
    pub gt_ids: &'a [u64],
    pub gt_areas: &'a [f64],
    pub gt_lengths: &'a [usize],
    pub dt_ids: &'a [u64],
    pub dt_areas: &'a [f64],
    pub dt_lengths: &'a [usize],
    /// Already sorted descending (stable) by score.
    pub dt_scores: &'a [f64],
    pub not_exhaustively_labeled: bool,
}

/// Per-sequence match record for one ignore-mask slice.
struct SeqMatch {
    /// Flat row-major `(NUM_IOU_THRESHOLDS × num_dt)` matched flags.
    dt_matched: Vec<bool>,
    /// Flat row-major `(NUM_IOU_THRESHOLDS × num_dt)` ignore flags.
    dt_ignore: Vec<bool>,
    num_dt: usize,
    num_gt: usize,
}

/// Aggregated `TrackMAP` result for one class or combined across classes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackMapResult {
    /// AP curves for each of the 7 [`RANGE_LABELS`] (`all`, `area_s/m/l`, `time_s/m/l`).
    pub ap: [[f64; NUM_IOU_THRESHOLDS]; NUM_RANGES],
    /// AR curves for each of the 7 [`RANGE_LABELS`].
    pub ar: [[f64; NUM_IOU_THRESHOLDS]; NUM_RANGES],
}

/// The mean of the values that were computed, summed in numpy's order, or
/// `-1.0` when none was.
fn mean_computed(values: impl IntoIterator<Item = f64>) -> f64 {
    let computed: Vec<f64> = values
        .into_iter()
        .filter(|&v| super::is_computed(v))
        .collect();
    super::mean_or_missing(pairwise_sum(&computed), computed.len())
}

impl TrackMapResult {
    /// Sentinel result for an absent class (`-1.0` everywhere).
    pub fn missing() -> Self {
        Self {
            ap: [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES],
            ar: [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES],
        }
    }

    /// `TrackAP`: mean of `AP_all` over all 10 IoU thresholds (using `np.mean` order).
    pub fn track_ap(&self) -> f64 {
        pairwise_sum(&self.ap[0]) / NUM_IOU_THRESHOLDS as f64
    }

    /// `TrackAP50`: `AP_all[0]` (IoU = `0.50`).
    pub fn track_ap50(&self) -> f64 {
        self.ap[0][0]
    }

    /// `TrackAP75`: `AP_all[5]` (IoU = `0.75`).
    pub fn track_ap75(&self) -> f64 {
        self.ap[0][5]
    }

    /// `TrackAPs`: mean of `AP_area_s` over all 10 IoU thresholds, or `-1.0` if uncomputed.
    pub fn track_ap_small(&self) -> f64 {
        mean_computed(self.ap[1])
    }

    /// `TrackAPm`: mean of `AP_area_m` over all 10 IoU thresholds, or `-1.0` if uncomputed.
    pub fn track_ap_medium(&self) -> f64 {
        mean_computed(self.ap[2])
    }

    /// `TrackAPl`: mean of `AP_area_l` over all 10 IoU thresholds, or `-1.0` if uncomputed.
    pub fn track_ap_large(&self) -> f64 {
        mean_computed(self.ap[3])
    }

    /// `TrackAR`: mean of `AR_all` over all 10 IoU thresholds, or `-1.0` if uncomputed.
    pub fn track_ar(&self) -> f64 {
        mean_computed(self.ar[0])
    }

    /// Combines per-class `TrackMapResult`s by taking the mean across classes
    /// whose value is strictly greater than `-1.0` (else `-1.0`), matching both
    /// `combine_classes_class_averaged` and `combine_classes_det_averaged` in
    /// TrackEval.
    pub fn combine<'a>(results: impl IntoIterator<Item = &'a TrackMapResult>) -> Self {
        let items: Vec<&TrackMapResult> = results.into_iter().collect();
        let mut ap = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
        let mut ar = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
        for r in 0..NUM_RANGES {
            for t in 0..NUM_IOU_THRESHOLDS {
                ap[r][t] = mean_computed(items.iter().map(|item| item.ap[r][t]));
                ar[r][t] = mean_computed(items.iter().map(|item| item.ar[r][t]));
            }
        }
        Self { ap, ar }
    }
}

fn in_range(val: f64, rng: [f64; 2]) -> bool {
    rng[0] - f64::EPSILON <= val && val <= rng[1] + f64::EPSILON
}

/// Computes ignore masks for the [`RANGE_LABELS`] slices.
fn compute_ignore_masks(
    areas: &[f64],
    lengths: &[usize],
    ignore_all: bool,
    gt_iscrowd: Option<&[bool]>,
    use_time_ranges: bool,
) -> [Vec<bool>; NUM_RANGES] {
    let n = areas.len();
    if ignore_all {
        return std::array::from_fn(|_| vec![true; n]);
    }
    let mut masks = std::array::from_fn(|_| vec![false; n]);
    for (idx, rng) in AREA_RANGES.iter().enumerate() {
        for i in 0..n {
            masks[1 + idx][i] = !in_range(areas[i], *rng);
        }
    }
    if use_time_ranges {
        for (idx, rng) in TIME_RANGES.iter().enumerate() {
            for i in 0..n {
                masks[4 + idx][i] = !in_range(lengths[i] as f64, *rng);
            }
        }
    }
    if let Some(crowd) = gt_iscrowd {
        for mask in &mut masks {
            for (i, &c) in crowd.iter().enumerate() {
                if c {
                    mask[i] = true;
                }
            }
        }
    }
    masks
}

/// Matches DT tracks against GT tracks for one sequence across active slices.
fn eval_sequence(
    input: &TrackMapSeqInput<'_>,
    gt_iscrowd: Option<&[bool]>,
    use_time_ranges: bool,
    iou_thrs: &[f64; NUM_IOU_THRESHOLDS],
) -> [Option<SeqMatch>; NUM_RANGES] {
    let num_gt = input.gt_ids.len();
    let num_dt = input.dt_ids.len();
    assert_eq!(
        input.gt_areas.len(),
        num_gt,
        "TrackMAP gt_areas length {} must equal num_gt ({num_gt})",
        input.gt_areas.len()
    );
    assert_eq!(
        input.gt_lengths.len(),
        num_gt,
        "TrackMAP gt_lengths length {} must equal num_gt ({num_gt})",
        input.gt_lengths.len()
    );
    if let Some(crowd) = gt_iscrowd {
        assert_eq!(
            crowd.len(),
            num_gt,
            "TrackMAP gt_iscrowd length {} must equal num_gt ({num_gt})",
            crowd.len()
        );
    }
    assert_eq!(
        input.dt_areas.len(),
        num_dt,
        "TrackMAP dt_areas length {} must equal num_dt ({num_dt})",
        input.dt_areas.len()
    );
    assert_eq!(
        input.dt_lengths.len(),
        num_dt,
        "TrackMAP dt_lengths length {} must equal num_dt ({num_dt})",
        input.dt_lengths.len()
    );
    assert_eq!(
        input.dt_scores.len(),
        num_dt,
        "TrackMAP dt_scores length {} must equal num_dt ({num_dt})",
        input.dt_scores.len()
    );
    for &score in input.dt_scores {
        assert!(
            score.is_finite(),
            "TrackMAP dt_scores must be finite, got {score}"
        );
    }
    assert!(
        input.dt_scores.windows(2).all(|w| w[0] >= w[1]),
        "TrackMAP dt_scores must be sorted descending"
    );
    let expected_sims = num_dt
        .checked_mul(num_gt)
        .expect("TrackMAP num_dt * num_gt overflowed usize");
    assert_eq!(
        input.sims.len(),
        expected_sims,
        "TrackMAP sims length {} must equal num_dt ({num_dt}) * num_gt ({num_gt})",
        input.sims.len()
    );
    if num_gt == 0 && num_dt == 0 {
        return std::array::from_fn(|_| None);
    }

    let gt_ig_masks = compute_ignore_masks(
        input.gt_areas,
        input.gt_lengths,
        false,
        gt_iscrowd,
        use_time_ranges,
    );
    let dt_ig_masks = compute_ignore_masks(
        input.dt_areas,
        input.dt_lengths,
        input.not_exhaustively_labeled,
        None,
        use_time_ranges,
    );

    let num_ranges = active_ranges(use_time_ranges);
    let mut out: [Option<SeqMatch>; NUM_RANGES] = std::array::from_fn(|_| None);
    let mut gt_order: Vec<usize> = Vec::with_capacity(num_gt);
    let mut gt_taken = vec![false; num_gt];
    for r in 0..num_ranges {
        let gt_ig_raw = &gt_ig_masks[r];
        // Stably partition non-ignore GTs before ignore GTs in linear time.
        gt_order.clear();
        for (i, &ig) in gt_ig_raw.iter().enumerate() {
            if !ig {
                gt_order.push(i);
            }
        }
        let active_gt = gt_order.len();
        for (i, &ig) in gt_ig_raw.iter().enumerate() {
            if ig {
                gt_order.push(i);
            }
        }

        let dt_ig_raw = &dt_ig_masks[r];
        let mut dt_matched = vec![false; NUM_IOU_THRESHOLDS * num_dt];
        let mut dt_ignore = vec![false; NUM_IOU_THRESHOLDS * num_dt];

        for (thr_idx, &thr) in iou_thrs.iter().enumerate() {
            gt_taken.fill(false);
            let out_offset = thr_idx * num_dt;
            for dt_idx in 0..num_dt {
                let mut cur_thr = thr.min(1.0 - 1e-10);
                let mut chosen: Option<usize> = None;
                let row_offset = dt_idx * num_gt;
                for (pos, &orig_gt) in gt_order.iter().enumerate() {
                    if gt_taken[pos] {
                        continue;
                    }
                    if let Some(prev) = chosen
                        && prev < active_gt
                        && pos >= active_gt
                    {
                        break;
                    }
                    let sim = input.sims[row_offset + orig_gt];
                    if sim < cur_thr - f64::EPSILON {
                        continue;
                    }
                    cur_thr = sim;
                    chosen = Some(pos);
                }
                if let Some(pos) = chosen {
                    gt_taken[pos] = true;
                    dt_matched[out_offset + dt_idx] = true;
                    dt_ignore[out_offset + dt_idx] = pos >= active_gt;
                } else if dt_ig_raw[dt_idx] {
                    dt_ignore[out_offset + dt_idx] = true;
                }
            }
        }

        out[r] = Some(SeqMatch {
            dt_matched,
            dt_ignore,
            num_dt,
            num_gt: active_gt,
        });
    }
    out
}

/// Aggregates precomputed per-sequence match records across sequences for one
/// `max_detections` cap (`0` = unlimited).
fn combine_sequences(
    sequences: &[TrackMapSeqInput<'_>],
    seq_matches: &[[Option<SeqMatch>; NUM_RANGES]],
    use_time_ranges: bool,
    max_detections: usize,
    rec_thrs: &[f64; NUM_RECALL_THRESHOLDS],
) -> TrackMapResult {
    let mut ap = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
    let mut ar = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];

    let num_ranges = active_ranges(use_time_ranges);
    let max_dt = if max_detections == 0 {
        usize::MAX
    } else {
        max_detections
    };
    // Lazily validate/sort all present sequences' DT scores once across active ranges.
    let mut order_cache: Option<Vec<usize>> = None;
    let mut present: Vec<&SeqMatch> = Vec::with_capacity(seq_matches.len());
    let mut matched_cat: Vec<bool> = Vec::new();
    let mut ignore_cat: Vec<bool> = Vec::new();
    let mut rc: Vec<f64> = Vec::new();
    let mut pr: Vec<f64> = Vec::new();

    for r in 0..num_ranges {
        present.clear();
        present.extend(seq_matches.iter().filter_map(|m| m[r].as_ref()));
        if present.is_empty() {
            continue;
        }
        let num_gt: usize = present.iter().map(|s| s.num_gt).sum();
        if num_gt == 0 {
            continue;
        }

        let order = order_cache.get_or_insert_with(|| {
            let mut all_scores: Vec<f64> = Vec::new();
            for (s, m) in sequences.iter().zip(seq_matches) {
                if m[0].is_none() {
                    continue;
                }
                let limit = s.dt_scores.len().min(max_dt);
                all_scores.extend_from_slice(&s.dt_scores[..limit]);
            }
            let mut ord: Vec<usize> = (0..all_scores.len()).collect();
            // Descending score, stable (matches numpy `argsort(-dt_scores, kind="mergesort")`).
            let norm_zero = |x: f64| if x == 0.0 { 0.0 } else { x };
            ord.sort_by(|&a, &b| norm_zero(all_scores[b]).total_cmp(&norm_zero(all_scores[a])));
            ord
        });
        let total_dt = order.len();
        if total_dt == 0 {
            ar[r] = [0.0; NUM_IOU_THRESHOLDS];
            ap[r] = [0.0; NUM_IOU_THRESHOLDS];
            continue;
        }

        let denom_gt = num_gt as f64;
        for thr_idx in 0..NUM_IOU_THRESHOLDS {
            matched_cat.clear();
            ignore_cat.clear();
            for s in &present {
                let start = thr_idx * s.num_dt;
                let end = start + s.num_dt.min(max_dt);
                matched_cat.extend_from_slice(&s.dt_matched[start..end]);
                ignore_cat.extend_from_slice(&s.dt_ignore[start..end]);
            }

            rc.clear();
            pr.clear();
            let mut tp_acc = 0u64;
            let mut fp_acc = 0u64;
            for &idx in order.iter() {
                let ig = ignore_cat[idx];
                let m = matched_cat[idx];
                if m && !ig {
                    tp_acc += 1;
                } else if !m && !ig {
                    fp_acc += 1;
                }
                let t = tp_acc as f64;
                let f = fp_acc as f64;
                rc.push(t / denom_gt);
                // TrackEval uses `tp / (fp + tp + np.spacing(1))` (f64::EPSILON).
                pr.push(t / (f + t + f64::EPSILON));
            }

            ar[r][thr_idx] = *rc.last().expect("total_dt > 0");

            // Monotonic precision envelope right-to-left.
            for i in (1..total_dt).rev() {
                if pr[i] > pr[i - 1] {
                    pr[i - 1] = pr[i];
                }
            }

            // searchsorted(rc, rec_thrs, side="left")
            let mut pr_at_rec = [0.0f64; NUM_RECALL_THRESHOLDS];
            for (k, &rt) in rec_thrs.iter().enumerate() {
                let pos = rc.partition_point(|&v| v < rt);
                if pos < total_dt {
                    pr_at_rec[k] = pr[pos];
                }
            }
            ap[r][thr_idx] = pairwise_sum(&pr_at_rec) / NUM_RECALL_THRESHOLDS as f64;
        }
    }

    TrackMapResult { ap, ar }
}

/// Evaluates `TrackMAP` once at the sequence-matching level and aggregates
/// across multiple `max_detections` caps (`0` = unlimited).
pub(crate) fn evaluate_class_with_caps<const N: usize>(
    sequences: &[TrackMapSeqInput<'_>],
    gt_iscrowd: Option<&[&[bool]]>,
    use_time_ranges: bool,
    caps: [usize; N],
) -> [TrackMapResult; N] {
    if let Some(crowd) = gt_iscrowd {
        assert_eq!(
            crowd.len(),
            sequences.len(),
            "TrackMAP gt_iscrowd length {} must equal sequences length ({})",
            crowd.len(),
            sequences.len()
        );
    }
    let iou_thrs = trackmap_iou_thresholds();
    let rec_thrs = trackmap_rec_thresholds();
    let seq_matches: Vec<[Option<SeqMatch>; NUM_RANGES]> = sequences
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let crowd = gt_iscrowd.map(|c| c[i]);
            eval_sequence(s, crowd, use_time_ranges, &iou_thrs)
        })
        .collect();
    caps.map(|cap| combine_sequences(sequences, &seq_matches, use_time_ranges, cap, &rec_thrs))
}

/// Evaluates `TrackMAP` for a single class across all sequences (passed in
/// sorted sequence-name order so global score ties break deterministically as
/// in TrackEval), with optional per-sequence `gt_iscrowd` ignore flags and
/// [`TrackMapOptions`].
///
/// # Panics
///
/// Panics if any sequence's array lengths disagree, if `dt_scores` contains a
/// non-finite value, or if `dt_scores` is not sorted in descending order.
pub fn evaluate_class_with(
    sequences: &[TrackMapSeqInput<'_>],
    gt_iscrowd: Option<&[&[bool]]>,
    options: &TrackMapOptions,
) -> TrackMapResult {
    let [res] = evaluate_class_with_caps(
        sequences,
        gt_iscrowd,
        options.use_time_ranges,
        [options.max_detections],
    );
    res
}

/// Evaluates `TrackMAP` for a single class across all sequences (passed in
/// sorted sequence-name order so global score ties break deterministically as
/// in TrackEval).
pub fn evaluate_class(sequences: &[TrackMapSeqInput<'_>]) -> TrackMapResult {
    evaluate_class_with(sequences, None, &TrackMapOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_thresholds_match_numpy_arange() {
        let thrs = trackmap_iou_thresholds();
        assert_eq!(thrs[0].to_bits(), 0x3fe0_0000_0000_0000);
        assert_eq!(thrs[2].to_bits(), 0x3fe3_3333_3333_3334);
        assert_eq!(thrs[5].to_bits(), 0x3fe8_0000_0000_0002);
        assert_eq!(thrs[9].to_bits(), 0x3fee_6666_6666_666a);
    }

    #[test]
    fn single_perfect_tp_includes_spacing_eps() {
        let seq = TrackMapSeqInput {
            sims: &[1.0],
            gt_ids: &[1],
            gt_areas: &[100.0],
            gt_lengths: &[2],
            dt_ids: &[1],
            dt_areas: &[100.0],
            dt_lengths: &[2],
            dt_scores: &[0.9],
            not_exhaustively_labeled: false,
        };
        let res = evaluate_class(&[seq]);
        let pr = 1.0 / (1.0 + f64::EPSILON);
        // Matches numpy's `np.mean([1.0 / (1.0 + eps)] * 101) == 0.9999999999999999`.
        let expected_ap = pairwise_sum(&[pr; NUM_RECALL_THRESHOLDS]) / NUM_RECALL_THRESHOLDS as f64;
        assert_eq!(res.ap[0][0], expected_ap);
        assert_eq!(res.ar[0][0], 1.0);
        // Only area_s and time_s are active.
        assert_eq!(res.ap[1][0], expected_ap);
        assert_eq!(res.ap[2][0], -1.0);
        assert_eq!(res.ap[4][0], expected_ap);
        assert_eq!(res.ap[5][0], -1.0);
    }

    #[test]
    #[should_panic(expected = "gt_areas length")]
    fn mismatched_gt_areas_length_panics() {
        let seq = TrackMapSeqInput {
            sims: &[1.0],
            gt_ids: &[1],
            gt_areas: &[],
            gt_lengths: &[1],
            dt_ids: &[1],
            dt_areas: &[1.0],
            dt_lengths: &[1],
            dt_scores: &[0.5],
            not_exhaustively_labeled: false,
        };
        let _ = evaluate_class(&[seq]);
    }

    #[test]
    #[should_panic(expected = "dt_scores must be finite")]
    fn nan_score_panics() {
        let seq = TrackMapSeqInput {
            sims: &[1.0],
            gt_ids: &[1],
            gt_areas: &[1.0],
            gt_lengths: &[1],
            dt_ids: &[1],
            dt_areas: &[1.0],
            dt_lengths: &[1],
            dt_scores: &[f64::NAN],
            not_exhaustively_labeled: false,
        };
        let _ = evaluate_class(&[seq]);
    }

    #[test]
    #[should_panic(expected = "dt_scores must be sorted descending")]
    fn unsorted_dt_scores_panics() {
        let seq = TrackMapSeqInput {
            sims: &[0.5, 0.9],
            gt_ids: &[1],
            gt_areas: &[100.0],
            gt_lengths: &[2],
            dt_ids: &[1, 2],
            dt_areas: &[100.0, 100.0],
            dt_lengths: &[2, 2],
            dt_scores: &[0.5, 0.9],
            not_exhaustively_labeled: false,
        };
        let _ = evaluate_class(&[seq]);
    }

    #[test]
    fn crowd_gt_ignored_one_to_one_and_time_ranges_disabled() {
        // 2 GT tracks: gt1 (non-crowd, medium area), gt2 (crowd, medium area).
        // 3 DT tracks: dt1 matches gt2 (1.0), dt2 also has 0.9 on gt2 (crowd already taken -> FP),
        // dt3 matches gt1 (0.8).
        let seqs = [TrackMapSeqInput {
            // sims: 3 x 2 (dt0: [0.0, 1.0], dt1: [0.0, 0.9], dt2: [0.8, 0.0])
            sims: &[0.0, 1.0, 0.0, 0.9, 0.8, 0.0],
            gt_ids: &[1, 2],
            gt_areas: &[2000.0, 2000.0],
            gt_lengths: &[2, 2],
            dt_ids: &[10, 11, 12],
            dt_areas: &[2000.0, 2000.0, 2000.0],
            dt_lengths: &[2, 2, 2],
            dt_scores: &[0.95, 0.85, 0.5],
            not_exhaustively_labeled: false,
        }];
        let crowd: &[bool] = &[false, true];
        let opts = TrackMapOptions::default().with_use_time_ranges(false);
        let res = evaluate_class_with(&seqs, Some(&[crowd]), &opts);

        // Time ranges remain uncomputed (-1.0) when use_time_ranges = false.
        assert_eq!(res.ap[4], [-1.0; NUM_IOU_THRESHOLDS]);
        assert_eq!(res.ar[4], [-1.0; NUM_IOU_THRESHOLDS]);
        assert_eq!(res.track_ap_small(), -1.0);
        assert_eq!(res.track_ap_large(), -1.0);
        assert!(res.track_ap_medium() > 0.0);
        assert_eq!(res.track_ar(), 0.7); // 1.0 for 0.50..=0.80 (7 thresholds), 0.0 for 0.85..=0.95 (3 thresholds)

        // With max_detections = 1, only dt0 (score 0.95, matched to crowd gt2) is kept:
        // num_gt = 1 (gt1), TP = 0, FP = 0, AR = 0.0.
        let opts_cap1 = TrackMapOptions::default()
            .with_use_time_ranges(false)
            .with_max_detections(1);
        let res_cap1 = evaluate_class_with(&seqs, Some(&[crowd]), &opts_cap1);
        assert_eq!(res_cap1.track_ar(), 0.0);
        assert_eq!(res_cap1.track_ap(), 0.0);

        // Single-pass caps helper agrees with individual evaluate_class_with calls.
        let [c0, c1] = evaluate_class_with_caps(&seqs, Some(&[crowd]), false, [0, 1]);
        assert_eq!(c0, res);
        assert_eq!(c1, res_cap1);
    }
}
