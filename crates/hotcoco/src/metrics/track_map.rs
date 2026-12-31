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
    /// `(n_thrs × n_dt)` matched flags (`true` when matched to a GT track).
    dt_matched: Vec<Vec<bool>>,
    /// `(n_thrs × n_dt)` ignore flags (matched to ignore GT or unmatched NEL/range).
    dt_ignore: Vec<Vec<bool>>,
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

    /// Combines per-class `TrackMapResult`s by taking the mean across classes
    /// whose value is strictly greater than `-1.0` (else `-1.0`), matching both
    /// `combine_classes_class_averaged` and `combine_classes_det_averaged` in
    /// TrackEval.
    pub fn combine<'a>(results: impl IntoIterator<Item = &'a TrackMapResult>) -> Self {
        let items: Vec<&TrackMapResult> = results.into_iter().collect();
        let mut ap = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
        let mut ar = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
        let mut buf: Vec<f64> = Vec::with_capacity(items.len());
        fn mean_computed(buf: &mut Vec<f64>, values: impl Iterator<Item = f64>) -> f64 {
            buf.clear();
            buf.extend(values.filter(|&v| super::is_computed(v)));
            if buf.is_empty() {
                -1.0
            } else {
                pairwise_sum(buf) / buf.len() as f64
            }
        }
        for r in 0..NUM_RANGES {
            for t in 0..NUM_IOU_THRESHOLDS {
                ap[r][t] = mean_computed(&mut buf, items.iter().map(|item| item.ap[r][t]));
                ar[r][t] = mean_computed(&mut buf, items.iter().map(|item| item.ar[r][t]));
            }
        }
        Self { ap, ar }
    }
}

fn in_range(val: f64, rng: [f64; 2]) -> bool {
    rng[0] - f64::EPSILON <= val && val <= rng[1] + f64::EPSILON
}

/// Computes ignore masks for the 7 [`RANGE_LABELS`] slices.
fn compute_ignore_masks(
    areas: &[f64],
    lengths: &[usize],
    ignore_all: bool,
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
    for (idx, rng) in TIME_RANGES.iter().enumerate() {
        for i in 0..n {
            masks[4 + idx][i] = !in_range(lengths[i] as f64, *rng);
        }
    }
    masks
}

/// Matches DT tracks against GT tracks for one sequence across all 7 slices.
fn eval_sequence(
    input: &TrackMapSeqInput<'_>,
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

    let gt_ig_masks = compute_ignore_masks(input.gt_areas, input.gt_lengths, false);
    let dt_ig_masks = compute_ignore_masks(
        input.dt_areas,
        input.dt_lengths,
        input.not_exhaustively_labeled,
    );

    let mut out: [Option<SeqMatch>; NUM_RANGES] = std::array::from_fn(|_| None);
    let mut gt_order: Vec<usize> = Vec::with_capacity(num_gt);
    let mut gt_taken = vec![false; num_gt];
    for r in 0..NUM_RANGES {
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
        let mut dt_matched = vec![vec![false; num_dt]; NUM_IOU_THRESHOLDS];
        let mut dt_ignore = vec![vec![false; num_dt]; NUM_IOU_THRESHOLDS];

        for (thr_idx, &thr) in iou_thrs.iter().enumerate() {
            gt_taken.fill(false);
            if num_gt > 0 && num_dt > 0 {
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
                        dt_matched[thr_idx][dt_idx] = true;
                        dt_ignore[thr_idx][dt_idx] = pos >= active_gt;
                    }
                }
            }
            for dt_idx in 0..num_dt {
                if !dt_matched[thr_idx][dt_idx] && dt_ig_raw[dt_idx] {
                    dt_ignore[thr_idx][dt_idx] = true;
                }
            }
        }

        out[r] = Some(SeqMatch {
            dt_matched,
            dt_ignore,
            num_gt: active_gt,
        });
    }
    out
}

/// Evaluates `TrackMAP` for a single class across all sequences (passed in
/// sorted sequence-name order so global score ties break deterministically as
/// in TrackEval).
pub fn evaluate_class(sequences: &[TrackMapSeqInput<'_>]) -> TrackMapResult {
    let iou_thrs = trackmap_iou_thresholds();
    let rec_thrs = trackmap_rec_thresholds();

    let seq_matches: Vec<[Option<SeqMatch>; NUM_RANGES]> = sequences
        .iter()
        .map(|s| eval_sequence(s, &iou_thrs))
        .collect();

    let mut ap = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];
    let mut ar = [[-1.0; NUM_IOU_THRESHOLDS]; NUM_RANGES];

    // Lazily validate/sort all present sequences' DT scores once across all 7 ranges.
    let mut order_cache: Option<Vec<usize>> = None;
    let mut matched_cat: Vec<bool> = Vec::new();
    let mut ignore_cat: Vec<bool> = Vec::new();
    let mut rc: Vec<f64> = Vec::new();
    let mut pr: Vec<f64> = Vec::new();

    for r in 0..NUM_RANGES {
        let present: Vec<&SeqMatch> = seq_matches.iter().filter_map(|m| m[r].as_ref()).collect();
        if present.is_empty() {
            continue;
        }
        let num_gt: usize = present.iter().map(|s| s.num_gt).sum();
        if num_gt == 0 {
            continue;
        }

        let order = order_cache.get_or_insert_with(|| {
            let mut all_scores: Vec<f64> = Vec::new();
            for (s, m) in sequences.iter().zip(&seq_matches) {
                if m[0].is_none() {
                    continue;
                }
                for &score in s.dt_scores {
                    assert!(
                        score.is_finite(),
                        "TrackMAP dt_scores must be finite, got {score}"
                    );
                }
                all_scores.extend_from_slice(s.dt_scores);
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
                matched_cat.extend_from_slice(&s.dt_matched[thr_idx]);
                ignore_cat.extend_from_slice(&s.dt_ignore[thr_idx]);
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
}
