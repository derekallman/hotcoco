//! The summary reduction: accumulated eval arrays + metric definitions -> numbers.
//!
//! This module computes and nothing else. The catalog of *which* metrics exist
//! is [`super::catalog`]; turning the resulting numbers into printed lines,
//! result maps, or DTOs is [`super::report`].

use std::collections::BTreeMap;
use std::ops::Range;

use super::EvalMode;
use super::accumulate::{AccumulatedEval, EvalGrouping, ImageScope, accumulate_impl};
use super::catalog::MetricDef;
use super::mode::FreqGroups;

use crate::metrics::mean_or_missing;

/// Mean of the values that were actually computed, or the `-1.0` sentinel.
///
/// [`mean_or_missing`]'s companion: that function owns what an empty mean *is*,
/// this one owns **which values are allowed into it** — averaging a `-1.0` in
/// treats "not computed" as a real score of minus one.
///
/// Sums with [`pairwise_sum`](crate::metrics::sum::pairwise_sum), numpy's order,
/// so a caller that visits values in the order numpy flattens the reference's
/// array gets the reference's mean to the last bit. The values are collected into
/// `scratch` because pairwise order depends on how many survive the filter;
/// callers that take many means pass one buffer for all of them.
pub(super) fn mean_of_valid(values: impl Iterator<Item = f64>, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(values.filter(|&v| crate::metrics::is_computed(v)));
    mean_or_missing(crate::metrics::sum::pairwise_sum(scratch), scratch.len())
}

/// B minus A, treating a metric missing from either side as no evidence.
///
/// The subtraction counterpart of [`mean_or_missing`]: `-1.0` is "not computed",
/// so subtracting it manufactures a swing of up to 1.0 out of missing data. The
/// comparison point estimate, its bootstrap CIs, and the per-slice deltas all
/// route through here so they agree on that.
#[inline]
pub(super) fn metric_delta(a: f64, b: f64) -> f64 {
    if a >= 0.0 && b >= 0.0 { b - a } else { 0.0 }
}

/// Metric names paired with their values, in catalog order.
///
/// `BTreeMap` rather than `HashMap`: these maps are serialized and iterated by
/// callers, and key order is part of what makes a saved comparison or slice
/// diffable.
pub(super) fn stats_to_map(metric_keys: &[&str], stats: &[f64]) -> BTreeMap<String, f64> {
    metric_keys
        .iter()
        .zip(stats.iter())
        .map(|(&k, &v)| (k.to_string(), v))
        .collect()
}

/// Re-accumulate an evaluated `COCOeval` over an image subset and summarize it.
///
/// The single entry point for re-summarization — `compare`, its bootstrap
/// statistic, and both halves of `slice_by`. `scope` selects which images enter
/// the accumulation and with what multiplicity. Both halves of the result are
/// returned because callers need different parts: comparison reads the
/// accumulated eval for per-category AP, slicing and bootstrapping only the
/// stats.
///
/// The evaluator arrives inside the [`EvalGrouping`] rather than beside it, so a
/// grouping bucketed under one evaluator's categories cannot be accumulated under
/// another's params.
pub(super) fn accumulate_and_summarize(
    grouping: &EvalGrouping<'_>,
    scope: ImageScope<'_>,
    metrics: &[MetricDef],
) -> (AccumulatedEval, Vec<f64>) {
    let ev = grouping.eval();
    let acc = accumulate_impl(grouping, scope);
    let stats = summarize_impl(
        &acc,
        ev.eval_mode,
        &ev.coco_gt().dataset.categories,
        metrics,
    );
    (acc, stats)
}

/// The AP samples over `t_indices × R × k_indices`, in the order numpy flattens
/// `precision[t, :, k, a, m]` — `k` fastest — with `-1.0` sentinels included.
///
/// Which integration applies is a property of the *mode*, not of the caller. COCO
/// and LVIS average the precision envelope over the 101 recall thresholds, so a
/// `(t, k)` cell yields `r` samples; Open Images takes the exact area under that
/// same envelope, so it yields one. Every AP path routes through here, so the two
/// integrations cannot split.
fn ap_samples<'a>(
    eval: &'a AccumulatedEval,
    eval_mode: EvalMode,
    t_indices: Range<usize>,
    k_indices: &'a [usize],
    a_idx: usize,
    m_idx: usize,
) -> impl Iterator<Item = f64> + 'a {
    let all_points = eval_mode == EvalMode::OpenImages;
    let n_r = if all_points { 1 } else { eval.shape.r };
    t_indices.flat_map(move |t_idx| {
        (0..n_r).flat_map(move |r_idx| {
            k_indices.iter().map(move |&k_idx| {
                if all_points {
                    eval.ap_all_points[eval.recall_idx(t_idx, k_idx, a_idx, m_idx)]
                } else {
                    eval.precision[eval.precision_idx(t_idx, r_idx, k_idx, a_idx, m_idx)]
                }
            })
        })
    })
}

/// The values of [`ap_samples`] that were computed, into `out`, in the same
/// order: the samples `mean_of_valid` keeps. COCO and LVIS read them in
/// plain loops over the precision array, which a chain of iterators per
/// sample read several times slower at an LVIS category count.
fn ap_valid_into(
    eval: &AccumulatedEval,
    eval_mode: EvalMode,
    t_indices: Range<usize>,
    k_indices: &[usize],
    (a_idx, m_idx): (usize, usize),
    out: &mut Vec<f64>,
) {
    out.clear();
    if eval_mode == EvalMode::OpenImages {
        let samples = ap_samples(eval, eval_mode, t_indices, k_indices, a_idx, m_idx);
        out.extend(samples.filter(|&v| crate::metrics::is_computed(v)));
        return;
    }
    let stride = eval.shape.a * eval.shape.m;
    let precision = &eval.precision;
    for t_idx in t_indices {
        for r_idx in 0..eval.shape.r {
            let base = eval.precision_idx(t_idx, r_idx, 0, a_idx, m_idx);
            for &k_idx in k_indices {
                let v = precision[base + k_idx * stride];
                if crate::metrics::is_computed(v) {
                    out.push(v);
                }
            }
        }
    }
}

/// Per-category mean AP — over every IoU and recall threshold, at area `"all"`
/// and the M slot holding the detection cap ([`Params::max_det_idx`](crate::Params::max_det_idx), not the
/// last slot) — paired with its category id; `-1.0` for a category with no
/// valid precision.
///
/// Ids come from the K axis this accumulation used
/// ([`AccumulatedEval::cat_ids`]), paired here so no caller can zip the values
/// against another list. A `use_cats = false` run yields nothing: its one K slot
/// is the pool, not a category. The slots resolve against the accumulation's
/// own [`params`](AccumulatedEval::params), never a caller's.
pub(super) fn per_cat_ap_static(eval: &AccumulatedEval, eval_mode: EvalMode) -> Vec<(u64, f64)> {
    let a_idx = eval.params.all_area_idx();
    let m_idx = eval.params.max_det_idx();
    let n_k = eval.cat_ids.len();
    // No category, no AP: and with none, the K axis may be empty too, so
    // the count below would read a slot that is not there.
    if n_k == 0 {
        return Vec::new();
    }
    let all_k: Vec<usize> = (0..n_k).collect();
    // One walk over every category's samples, `k` fastest as the array is
    // laid out, rather than one strided walk per category: each category's
    // valid samples land in its own window of `kept`, in the `(t, r)` order a
    // walk of that category alone reads them, so each pairwise sum is the
    // same to the bit.
    let per_cat = ap_samples(eval, eval_mode, 0..eval.shape.t, &[0], a_idx, m_idx).count();
    let mut kept = vec![0.0; n_k * per_cat];
    let mut len = vec![0usize; n_k];
    let samples = ap_samples(eval, eval_mode, 0..eval.shape.t, &all_k, a_idx, m_idx);
    for (at, v) in samples.enumerate() {
        let k = at % n_k;
        if crate::metrics::is_computed(v) {
            kept[k * per_cat + len[k]] = v;
            len[k] += 1;
        }
    }
    (eval.cat_ids.iter().enumerate())
        .map(|(k, &cat_id)| {
            let valid = &kept[k * per_cat..k * per_cat + len[k]];
            let ap = mean_or_missing(crate::metrics::sum::pairwise_sum(valid), valid.len());
            (cat_id, ap)
        })
        .collect()
}

/// [`per_cat_ap_static`], and the mean precision over the K slots at each
/// IoU and recall threshold, at area `"all"` and the cap's M slot: the
/// precision curves a report draws, `-1.0` at a point no slot has a value.
///
/// COCO and LVIS read both from the same samples, so one walk over the
/// precision array gives both, each category's samples and each point's in
/// the order a walk of their own reads them. Open Images integrates its AP
/// over every point instead, and reads the two apart.
pub(super) fn per_cat_ap_and_curves(
    eval: &AccumulatedEval,
    eval_mode: EvalMode,
) -> (Vec<(u64, f64)>, Vec<Vec<f64>>) {
    let a_idx = eval.params.all_area_idx();
    let m_idx = eval.params.max_det_idx();
    let (n_t, n_r, n_k) = (eval.shape.t, eval.shape.r, eval.shape.k);
    let mut point = Vec::with_capacity(n_k);
    let curve_point = |t_idx: usize, r_idx: usize, point: &mut Vec<f64>| {
        let samples = (0..n_k)
            .map(|k_idx| eval.precision[eval.precision_idx(t_idx, r_idx, k_idx, a_idx, m_idx)]);
        mean_of_valid(samples, point)
    };
    if eval_mode == EvalMode::OpenImages {
        let curves = (0..n_t)
            .map(|t| (0..n_r).map(|r| curve_point(t, r, &mut point)).collect())
            .collect();
        return (per_cat_ap_static(eval, eval_mode), curves);
    }
    let n_cats = eval.cat_ids.len().min(n_k);
    let per_cat = n_t * n_r;
    let mut kept = vec![0.0; n_cats * per_cat];
    let mut len = vec![0usize; n_cats];
    let mut curves = Vec::with_capacity(n_t);
    for t_idx in 0..n_t {
        let mut curve = Vec::with_capacity(n_r);
        for r_idx in 0..n_r {
            point.clear();
            for k_idx in 0..n_k {
                let v = eval.precision[eval.precision_idx(t_idx, r_idx, k_idx, a_idx, m_idx)];
                if !crate::metrics::is_computed(v) {
                    continue;
                }
                point.push(v);
                if k_idx < n_cats {
                    kept[k_idx * per_cat + len[k_idx]] = v;
                    len[k_idx] += 1;
                }
            }
            curve.push(mean_or_missing(
                crate::metrics::sum::pairwise_sum(&point),
                point.len(),
            ));
        }
        curves.push(curve);
    }
    let aps = (eval.cat_ids.iter().take(n_cats).enumerate())
        .map(|(k, &cat_id)| {
            let valid = &kept[k * per_cat..k * per_cat + len[k]];
            let ap = mean_or_missing(crate::metrics::sum::pairwise_sum(valid), valid.len());
            (cat_id, ap)
        })
        .collect();
    (aps, curves)
}

/// Per-category mean recall, over every IoU threshold at area `"all"` and the
/// cap's M slot, paired with its category id: the category's share of the AR
/// that [`summarize_impl`] averages over categories. `-1.0` for a category
/// with no ground truth.
pub(super) fn per_cat_ar(eval: &AccumulatedEval) -> Vec<(u64, f64)> {
    let a_idx = eval.params.all_area_idx();
    let m_idx = eval.params.max_det_idx();
    let mut scratch = Vec::with_capacity(eval.shape.t);
    (eval.cat_ids.iter().take(eval.shape.k).enumerate())
        .map(|(k_idx, &cat_id)| {
            let samples =
                (0..eval.shape.t).map(|t| eval.recall[eval.recall_idx(t, k_idx, a_idx, m_idx)]);
            (cat_id, mean_of_valid(samples, &mut scratch))
        })
        .collect()
}

/// Pure computation of summary statistics from accumulated eval data.
///
/// Returns one `f64` per metric in the same order as the MetricDef vec for the
/// current evaluation mode.
///
/// `categories` are the ground truth's, read for their LVIS frequency tags and
/// bucketed over [`AccumulatedEval::cat_ids`] (see there for why not
/// `params.cat_ids`). Only an LVIS run builds the buckets; no other catalog has
/// a frequency-group metric, and this runs 2·n times inside a bootstrapped
/// `compare()`.
///
/// Every area label, detection cap, and IoU threshold resolves against the
/// accumulation's own [`params`](AccumulatedEval::params): `params` edited
/// after `accumulate()` describe a different layout.
pub(super) fn summarize_impl(
    eval: &AccumulatedEval,
    eval_mode: EvalMode,
    categories: &[crate::types::Category],
    metrics: &[MetricDef],
) -> Vec<f64> {
    // One buffer for every mean below; see `mean_of_valid`. Sized for the
    // largest, AP over every IoU threshold and category.
    let mut scratch = Vec::with_capacity(eval.shape.t * eval.shape.r * eval.shape.k);
    let all_k: Vec<usize> = (0..eval.shape.k).collect();
    let freq_groups = if eval_mode == EvalMode::Lvis {
        FreqGroups::from_categories(categories, &eval.cat_ids)
    } else {
        FreqGroups::default()
    };
    // `k_indices` is every category, or for an LVIS frequency-group AP, the
    // categories in that bucket.
    let params = &eval.params;
    let summarize_stat = |m: &MetricDef, k_indices: &[usize], scratch: &mut Vec<f64>| {
        // A missing area label or max-det setting degrades to the `-1.0` "not
        // computed" sentinel, like the missing-IoU-threshold branch below.
        // Falling back to index 0 would report the "all" slice under a per-size
        // metric's name — a plausible wrong number with nothing to flag it.
        let Some(a_idx) = params.area_range_idx(m.area_lbl) else {
            return -1.0;
        };
        let Some(m_idx) = params.max_dets.iter().position(|&d| d == m.max_det) else {
            return -1.0;
        };

        let t_indices = match m.iou_thr {
            // `Params::iou_thr_idx` owns this lookup: a single-threshold metric
            // like AP50 means exactly one slice of the IoU axis, never the
            // average of every threshold within tolerance.
            Some(thr) => params.iou_thr_idx(thr).map_or(0..0, |i| i..i + 1),
            None => 0..eval.shape.t,
        };

        // Visit order is the reference's flattening order: `s[s > -1]` over the
        // `[T, R, K]` precision slice or the `[T, K]` recall slice, `k` fastest,
        // with lvis-api's frequency-group slice `[T, R, K in bucket]` the same
        // way. With pairwise summation on top, every stat is `np.mean`'s to the
        // last bit.
        if m.ap {
            ap_valid_into(
                eval,
                eval_mode,
                t_indices,
                k_indices,
                (a_idx, m_idx),
                scratch,
            );
            mean_or_missing(crate::metrics::sum::pairwise_sum(scratch), scratch.len())
        } else {
            let samples = t_indices.flat_map(|t_idx| {
                k_indices
                    .iter()
                    .map(move |&k_idx| eval.recall[eval.recall_idx(t_idx, k_idx, a_idx, m_idx)])
            });
            mean_of_valid(samples, scratch)
        }
    };

    metrics
        .iter()
        .map(|m| {
            let k_indices = m
                .freq_group
                .map_or(all_k.as_slice(), |fg| freq_groups.get(fg));
            summarize_stat(m, k_indices, &mut scratch)
        })
        .collect()
}
