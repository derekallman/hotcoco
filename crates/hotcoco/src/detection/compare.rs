use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::error::Error;
use crate::metrics::bootstrap::bootstrap_ci_weighted;
use crate::metrics::{is_computed, or_missing};
use crate::params::IouType;

use super::COCOeval;
use super::accumulate::{AccumulatedEval, EvalGrouping, ImageScope, accumulate_impl};
use super::catalog::{MetricDef, build_metric_defs};
use super::diagnostics::ImageSummary;
use super::summarize::{accumulate_and_summarize, metric_delta, per_cat_ap_static, stats_to_map};
use super::tide::TideErrors;

/// Options for pairwise model comparison.
#[derive(Debug, Clone)]
pub struct CompareOpts {
    /// Number of bootstrap samples for confidence intervals. 0 = no bootstrap.
    pub n_bootstrap: usize,
    /// Random seed for reproducibility.
    pub seed: u64,
    /// Confidence level for bootstrap intervals, for example 0.95 for a 95% CI.
    pub confidence: f64,
}

impl Default for CompareOpts {
    fn default() -> Self {
        Self {
            n_bootstrap: 0,
            seed: 42,
            confidence: 0.95,
        }
    }
}

// Private: `BootstrapCI` belongs to `metrics::bootstrap` and reaches the crate
// root from there. Re-exporting it publicly here would create
// `hotcoco::detection::BootstrapCI` — a detection path for a type detection does
// not own, which 1.0 would then freeze.
use crate::metrics::bootstrap::BootstrapCI;

/// Per-category AP comparison entry.
#[derive(Debug, Clone, Serialize)]
pub struct CategoryDelta {
    /// COCO category ID.
    pub cat_id: u64,
    /// Human-readable category name.
    pub cat_name: String,
    /// AP for model A.
    pub ap_a: f64,
    /// AP for model B.
    pub ap_b: f64,
    /// Delta (B - A).
    pub delta: f64,
}

/// Full pairwise comparison result.
#[derive(Debug, Clone, Serialize)]
pub struct ComparisonResult {
    /// Metric names in canonical display order (from the evaluation mode's MetricDef vec).
    pub metric_keys: Vec<String>,
    /// All summary metrics for model A.
    pub metrics_a: BTreeMap<String, f64>,
    /// All summary metrics for model B.
    pub metrics_b: BTreeMap<String, f64>,
    /// Per-metric delta (B - A).
    pub deltas: BTreeMap<String, f64>,
    /// Bootstrap CIs on summary metric deltas. `None` if bootstrap disabled.
    pub ci: Option<BTreeMap<String, BootstrapCI>>,
    /// Per-category AP comparison, sorted by delta ascending (worst regressions first).
    pub per_category: Vec<CategoryDelta>,
    /// Number of bootstrap samples used (0 if disabled).
    pub n_bootstrap: usize,
    /// Number of shared images in the comparison.
    pub num_images: usize,
}

/// Shared-image precision-recall curve overlay for HTML diff rendering.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ComparePrCurve {
    pub iou_thr: f64,
    pub rec: Vec<f64>,
    pub prec_a: Vec<Option<f64>>,
    pub prec_b: Vec<Option<f64>>,
}

/// Non-mutating shared-image diagnostics bundled for `hotcoco.compare_html`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct CompareHtmlExtras {
    pub num_images: usize,
    pub iou_type: IouType,
    pub pr_curves: Vec<ComparePrCurve>,
    pub tide_a: Option<TideErrors>,
    pub tide_b: Option<TideErrors>,
    pub crop_iou_thr_a: Option<f64>,
    pub crop_iou_thr_b: Option<f64>,
    pub img_summary_a: Option<HashMap<u64, ImageSummary>>,
    pub img_summary_b: Option<HashMap<u64, ImageSummary>>,
}

fn validate_compare_pair(
    eval_a: &COCOeval,
    eval_b: &COCOeval,
) -> crate::error::Result<HashSet<u64>> {
    // --- Validation ---
    if !eval_a.evaluated() {
        return Err(Error::InvalidState(
            "evaluate() must be called on eval_a before compare()".into(),
        ));
    }
    if !eval_b.evaluated() {
        return Err(Error::InvalidState(
            "evaluate() must be called on eval_b before compare()".into(),
        ));
    }
    if eval_a.eval_mode != eval_b.eval_mode {
        return Err(Error::InvalidInput(format!(
            "eval_mode mismatch: {:?} vs {:?}",
            eval_a.eval_mode, eval_b.eval_mode
        )));
    }
    if eval_a.params.iou_type != eval_b.params.iou_type {
        return Err(Error::InvalidInput(format!(
            "iou_type mismatch: {:?} vs {:?}",
            eval_a.params.iou_type, eval_b.params.iou_type
        )));
    }
    // The two runs are summarized under one metric catalog (built from A's
    // params) and their stats are differenced position by position, so every
    // axis that catalog reads must be identical on both sides. Without these
    // checks, B's numbers were silently resolved under A's metric names — the
    // same class of defect as the index-0 fallback in `summarize`.
    if eval_a.params.iou_thrs != eval_b.params.iou_thrs {
        return Err(Error::InvalidInput(
            "iou_thrs mismatch: compare() differences the two runs metric by metric, \
                    so both evaluators must use the same IoU threshold grid"
                .into(),
        ));
    }
    if eval_a.params.rec_thrs != eval_b.params.rec_thrs {
        return Err(Error::InvalidInput(
            "rec_thrs mismatch: the recall grid defines what AP means, so comparing \
                    runs averaged over different grids compares two different metrics"
                .into(),
        ));
    }
    if eval_a.params.max_dets != eval_b.params.max_dets {
        return Err(Error::InvalidInput(format!(
            "max_dets mismatch: {:?} vs {:?}. The metric catalog reads specific max-det \
             slots, so both evaluators must use the same list",
            eval_a.params.max_dets, eval_b.params.max_dets
        )));
    }
    if eval_a.params.area_ranges != eval_b.params.area_ranges {
        return Err(Error::InvalidInput(
            "area_ranges mismatch: per-size metrics would measure different \
                    object-size buckets on each side, so both evaluators must use the same \
                    area-range labels and bounds"
                .into(),
        ));
    }
    // Every summary metric is a mean over the K axis, so the two runs must
    // average over the same categories. The order may differ: K is only ever
    // averaged, and the per-category table pairs the sides by id. With
    // `use_cats = false` every category is pooled into one K slot and
    // `cat_ids` does not select anything, so only `use_cats` itself must agree.
    if eval_a.params.use_cats != eval_b.params.use_cats {
        return Err(Error::InvalidInput(format!(
            "use_cats mismatch: {} vs {}. Per-category and category-agnostic AP \
             are different metrics, so both evaluators must use the same setting",
            eval_a.params.use_cats, eval_b.params.use_cats
        )));
    }
    if eval_a.params.use_cats {
        let sorted = |ids: &[u64]| {
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            ids
        };
        let (cats_a, cats_b) = (
            sorted(&eval_a.params.cat_ids),
            sorted(&eval_b.params.cat_ids),
        );
        if cats_a != cats_b {
            return Err(Error::InvalidInput(format!(
                "cat_ids mismatch: {} vs {} categories. Every summary metric \
                 averages over the categories, so a delta between runs over \
                 different category sets compares two different means — both \
                 evaluators must use the same cat_ids",
                cats_a.len(),
                cats_b.len()
            )));
        }
    }

    // --- Shared image set ---
    let imgs_a: HashSet<u64> = eval_a.params.img_ids.iter().copied().collect();
    let imgs_b: HashSet<u64> = eval_b.params.img_ids.iter().copied().collect();
    let shared_set: HashSet<u64> = imgs_a.intersection(&imgs_b).copied().collect();
    if shared_set.is_empty() {
        return Err(Error::InvalidInput(
            "no shared images between eval_a and eval_b".into(),
        ));
    }
    Ok(shared_set)
}

fn mean_precision_curve(
    acc: &AccumulatedEval,
    t_idx: usize,
    a_idx: usize,
    m_idx: usize,
) -> Vec<Option<f64>> {
    let r = acc.shape.r;
    let k = acc.shape.k;
    (0..r)
        .map(|r_idx| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for k_idx in 0..k {
                let p = acc.precision[acc.precision_idx(t_idx, r_idx, k_idx, a_idx, m_idx)];
                if is_computed(p) {
                    sum += p;
                    count += 1;
                }
            }
            (count > 0).then(|| sum / count as f64)
        })
        .collect()
}

fn extract_pr_curves(acc_a: &AccumulatedEval, acc_b: &AccumulatedEval) -> Vec<ComparePrCurve> {
    let params = &acc_a.params;
    let thrs = &params.iou_thrs;
    if thrs.is_empty() || params.area_ranges.is_empty() || params.max_dets.is_empty() {
        return Vec::new();
    }
    let a_idx = params.all_area_idx();
    let m_idx = params
        .max_dets
        .iter()
        .enumerate()
        .max_by_key(|&(_, v)| v)
        .map_or(0, |(i, _)| i);

    const IOU_TOL: f64 = 1e-6;
    let mut picked: Vec<usize> = Vec::new();
    for target in [0.50, 0.75] {
        if let Some(idx) = thrs.iter().position(|&t| (t - target).abs() < IOU_TOL)
            && !picked.contains(&idx)
        {
            picked.push(idx);
        }
    }
    if picked.is_empty() {
        picked.push(0);
    }

    picked
        .into_iter()
        .filter_map(|t_idx| {
            let prec_a = mean_precision_curve(acc_a, t_idx, a_idx, m_idx);
            let prec_b = mean_precision_curve(acc_b, t_idx, a_idx, m_idx);
            if prec_a.iter().all(Option::is_none) && prec_b.iter().all(Option::is_none) {
                return None;
            }
            Some(ComparePrCurve {
                iou_thr: thrs[t_idx],
                rec: params.rec_thrs.clone(),
                prec_a,
                prec_b,
            })
        })
        .collect()
}

fn categories_match_evaluate_time(ev: &COCOeval) -> bool {
    let Some(inputs) = ev.eval_inputs.as_ref() else {
        return false;
    };
    if ev.params.use_cats != inputs.params.use_cats {
        return false;
    }
    let mut now = ev.params.cat_ids.clone();
    let mut then = inputs.params.cat_ids.clone();
    now.sort_unstable();
    then.sort_unstable();
    now == then
}

/// Compute shared-image PR curves, TIDE errors, and optional crop summaries for
/// `hotcoco.compare_html` without mutating either evaluator.
#[doc(hidden)]
pub fn compare_html_extras(
    eval_a: &COCOeval,
    eval_b: &COCOeval,
    include_crop_summaries: bool,
    crop_iou_thr: f64,
    crop_score_thr: f64,
) -> crate::error::Result<CompareHtmlExtras> {
    let shared_set = validate_compare_pair(eval_a, eval_b)?;
    let num_images = shared_set.len();

    let grouping_a = EvalGrouping::build(eval_a);
    let grouping_b = EvalGrouping::build(eval_b);
    let acc_a = accumulate_impl(&grouping_a, ImageScope::Subset(&shared_set));
    let acc_b = accumulate_impl(&grouping_b, ImageScope::Subset(&shared_set));
    let pr_curves = extract_pr_curves(&acc_a, &acc_b);

    let (tide_a, tide_b) = if eval_a.params.use_cats
        && eval_b.params.use_cats
        && categories_match_evaluate_time(eval_a)
        && categories_match_evaluate_time(eval_b)
    {
        match (
            eval_a.tide_errors_scoped(0.5, 0.1, Some(&shared_set)).ok(),
            eval_b.tide_errors_scoped(0.5, 0.1, Some(&shared_set)).ok(),
        ) {
            (Some(ta), Some(tb)) => (Some(ta), Some(tb)),
            _ => (None, None),
        }
    } else {
        (None, None)
    };

    let (crop_iou_thr_a, crop_iou_thr_b, img_summary_a, img_summary_b) = if include_crop_summaries {
        let sa = eval_a.crop_image_summaries(crop_iou_thr, crop_score_thr, &shared_set)?;
        let sb = eval_b.crop_image_summaries(crop_iou_thr, crop_score_thr, &shared_set)?;
        (
            Some(sa.iou_thr),
            Some(sb.iou_thr),
            Some(sa.images),
            Some(sb.images),
        )
    } else {
        (None, None, None, None)
    };

    Ok(CompareHtmlExtras {
        num_images,
        iou_type: eval_a.params.iou_type,
        pr_curves,
        tide_a,
        tide_b,
        crop_iou_thr_a,
        crop_iou_thr_b,
        img_summary_a,
        img_summary_b,
    })
}

/// Compare two evaluations on the same dataset.
///
/// Both evaluators must have had [`evaluate()`](COCOeval::evaluate) called and must
/// use the same `eval_mode`, `iou_type`, `iou_thrs`, `rec_thrs`, `max_dets`,
/// `area_ranges` (labels and bounds), `use_cats`, and set of `cat_ids` (in any
/// order) — the comparison summarizes both runs under one metric catalog and
/// averages over one category set, so a mismatch on any of those axes is an
/// error rather than a silently wrong delta. Accumulation and summarization are performed
/// internally on the shared image set — callers do not need to call
/// `accumulate()` or `summarize()` first.
///
/// When `opts.n_bootstrap > 0`, bootstrap confidence intervals are computed on
/// the summary metric deltas by resampling images with replacement and
/// re-accumulating for each sample. This is parallelized with rayon.
pub fn compare(
    eval_a: &COCOeval,
    eval_b: &COCOeval,
    opts: &CompareOpts,
) -> crate::error::Result<ComparisonResult> {
    let shared_set = validate_compare_pair(eval_a, eval_b)?;
    // The bootstrap sizes its buffers by the sample count up front.
    if u32::try_from(opts.n_bootstrap).is_err() {
        return Err(Error::InvalidInput(format!(
            "n_bootstrap must be at most {}, got {}",
            u32::MAX,
            opts.n_bootstrap
        )));
    }
    // Written so that NaN, which is on neither side of a bound, fails too.
    if !(opts.confidence > 0.0 && opts.confidence < 1.0) {
        return Err(Error::InvalidInput(format!(
            "confidence must be in (0, 1), got {}",
            opts.confidence
        )));
    }
    let num_images = shared_set.len();
    let shared_sorted: Vec<u64> = {
        let mut v: Vec<u64> = shared_set.iter().copied().collect();
        v.sort_unstable();
        v
    };

    // --- Accumulate + summarize on shared images ---
    let metrics = build_metric_defs(&eval_a.params, eval_a.eval_mode);
    let metric_keys: Vec<&str> = metrics.iter().map(|m| m.name).collect();

    // One bucketing per evaluator for the whole comparison — the point estimate
    // and all `n_bootstrap` resamples differ only in which images they cover.
    let grouping_a = EvalGrouping::build(eval_a);
    let grouping_b = EvalGrouping::build(eval_b);

    let (acc_a, stats_a) =
        accumulate_and_summarize(&grouping_a, ImageScope::Subset(&shared_set), &metrics);
    let (acc_b, stats_b) =
        accumulate_and_summarize(&grouping_b, ImageScope::Subset(&shared_set), &metrics);

    // --- Metric maps ---
    let metrics_a = stats_to_map(&metric_keys, &stats_a);
    let metrics_b = stats_to_map(&metric_keys, &stats_b);

    let deltas: BTreeMap<String, f64> = metric_keys
        .iter()
        .zip(stats_a.iter().zip(stats_b.iter()))
        .map(|(&k, (&a, &b))| (k.to_string(), metric_delta(a, b)))
        .collect();

    // --- Per-category AP ---
    // Keyed by category id, never by position: the two evaluators hold the same
    // categories (checked above) but may list them in different orders. Ids come
    // from each accumulation's K axis, so a pooled (`use_cats = false`) side
    // contributes none.
    let by_cat = |ev: &COCOeval, acc: &_| -> HashMap<u64, f64> {
        per_cat_ap_static(acc, ev.eval_mode).into_iter().collect()
    };
    let per_cat_a = by_cat(eval_a, &acc_a);
    let per_cat_b = by_cat(eval_b, &acc_b);

    // Union, so a category only one side evaluated is reported rather than
    // dropped.
    let mut all_cat_ids: Vec<u64> = acc_a
        .cat_ids
        .iter()
        .chain(acc_b.cat_ids.iter())
        .copied()
        .collect();
    all_cat_ids.sort_unstable();
    all_cat_ids.dedup();

    let mut per_category: Vec<CategoryDelta> = all_cat_ids
        .into_iter()
        .filter_map(|cat_id| {
            let ap_a = or_missing(per_cat_a.get(&cat_id).copied());
            let ap_b = or_missing(per_cat_b.get(&cat_id).copied());
            // Skip categories with no data in either model
            if ap_a < 0.0 && ap_b < 0.0 {
                return None;
            }
            // `COCO::cat_name` owns the unnamed-category fallback, so a category
            // neither side has a record for renders as `cat_7` here and in the
            // confusion matrix alike, rather than as a bare `7`.
            let cat_name = if eval_a.coco_gt().get_cat(cat_id).is_some() {
                eval_a.coco_gt().cat_name(cat_id)
            } else {
                eval_b.coco_gt().cat_name(cat_id)
            };
            Some(CategoryDelta {
                cat_id,
                cat_name,
                ap_a,
                ap_b,
                // `metric_delta`, not a raw subtraction: a category missing from
                // one side is no evidence, not a swing of up to 1.0. Since the
                // table sorts ascending as "worst regressions first", the raw form
                // put every B-missing category at the top.
                delta: metric_delta(ap_a, ap_b),
            })
        })
        .collect();

    // Sort by delta ascending (worst regressions first)
    per_category.sort_by(|a, b| {
        a.delta
            .partial_cmp(&b.delta)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // --- Bootstrap ---
    let ci = if opts.n_bootstrap > 0 {
        Some(bootstrap_compare(
            &grouping_a,
            &grouping_b,
            &shared_sorted,
            opts,
            &metrics,
            &metric_keys,
        ))
    } else {
        None
    };

    Ok(ComparisonResult {
        metric_keys: metric_keys.iter().map(|&k| k.to_string()).collect(),
        metrics_a,
        metrics_b,
        deltas,
        ci,
        per_category,
        n_bootstrap: opts.n_bootstrap,
        num_images,
    })
}

/// Run weighted Efron bootstrap resampling to compute confidence intervals on
/// metric deltas.
///
/// The resampling (preserving draw multiplicities), the percentile bounds, and
/// `prob_positive` all belong to
/// [`metrics::bootstrap::bootstrap_ci_weighted`](crate::metrics::bootstrap::bootstrap_ci_weighted).
/// What is detection-specific — and all this function supplies — is the statistic:
/// re-accumulate both evaluators over the weighted images and take the metric
/// deltas. Missing metrics (`-1.0`) contribute a zero delta rather than a spurious
/// swing, since a metric undefined for a subset is not evidence either way.
fn bootstrap_compare(
    grouping_a: &EvalGrouping<'_>,
    grouping_b: &EvalGrouping<'_>,
    shared_img_ids: &[u64],
    opts: &CompareOpts,
    metrics: &[MetricDef],
    metric_keys: &[&str],
) -> BTreeMap<String, BootstrapCI> {
    let cis = bootstrap_ci_weighted(
        shared_img_ids,
        opts.n_bootstrap,
        opts.seed,
        opts.confidence,
        |sample| {
            let (_, stats_a) =
                accumulate_and_summarize(grouping_a, ImageScope::Weighted(sample), metrics);
            let (_, stats_b) =
                accumulate_and_summarize(grouping_b, ImageScope::Weighted(sample), metrics);

            stats_a
                .iter()
                .zip(stats_b.iter())
                .map(|(&a, &b)| metric_delta(a, b))
                .collect()
        },
    );

    metric_keys
        .iter()
        .zip(cis)
        .map(|(&name, ci)| (name.to_string(), ci))
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::COCO;
    use crate::params::IouType;
    use std::path::PathBuf;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    fn make_eval() -> COCOeval {
        let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
        let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
        let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
        ev.evaluate().expect("evaluable inputs");
        ev
    }

    #[test]
    fn test_compare_identical_models() {
        let ev_a = make_eval();
        let ev_b = make_eval();
        let result = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap();

        assert_eq!(result.num_images, ev_a.params.img_ids.len());
        for (key, delta) in &result.deltas {
            assert!(
                delta.abs() < 1e-10,
                "expected zero delta for {key}, got {delta}"
            );
        }
        assert!(result.ci.is_none());
    }

    /// Pairing the two sides by position reports B's category-2 AP under A's category-1
    /// name whenever the evaluators list their categories in different orders.
    #[test]
    fn per_category_pairs_by_cat_id_not_position() {
        let ev_a = make_eval();
        let cat_ids = ev_a.params.cat_ids.clone();
        assert!(cat_ids.len() >= 2, "fixture must have >= 2 categories");

        // Same data, but B lists its categories reversed — so a positional
        // read pairs A's first category with B's last.
        let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
        let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
        let mut ev_b = COCOeval::new(gt, dt, IouType::Bbox);
        ev_b.params.cat_ids = cat_ids.iter().rev().copied().collect();
        ev_b.evaluate().expect("evaluable inputs");

        let result = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap();

        let aps: Vec<f64> = result.per_category.iter().map(|c| c.ap_a).collect();
        assert!(
            aps.windows(2).any(|w| w[0] != w[1]),
            "fixture must give categories different APs, or a positional \
             pairing would pass unnoticed"
        );
        for cat in &result.per_category {
            assert_eq!(
                cat.ap_a, cat.ap_b,
                "category {} must carry B's AP for the same category",
                cat.cat_id
            );
        }
    }

    /// Every summary metric averages over the categories, so two runs over
    /// different category sets have no delta to report.
    #[test]
    fn compare_rejects_a_category_subset() {
        let ev_a = make_eval();
        let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
        let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
        let mut ev_b = COCOeval::new(gt, dt, IouType::Bbox);
        ev_b.params.cat_ids = vec![ev_a.params.cat_ids[1]];
        ev_b.evaluate().expect("evaluable inputs");

        let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
        assert!(err.to_string().contains("cat_ids"), "{err}");
    }

    #[test]
    fn test_compare_with_bootstrap() {
        let ev_a = make_eval();
        let ev_b = make_eval();
        let opts = CompareOpts {
            n_bootstrap: 50,
            seed: 42,
            confidence: 0.95,
        };
        let result = compare(&ev_a, &ev_b, &opts).unwrap();

        assert!(result.ci.is_some());
        let ci = result.ci.as_ref().unwrap();
        assert!(!ci.is_empty());

        // For identical models, CIs should be tight around zero
        for (key, boot_ci) in ci {
            assert!(
                boot_ci.lower.abs() < 0.1 && boot_ci.upper.abs() < 0.1,
                "expected tight CI for {key}, got [{}, {}]",
                boot_ci.lower,
                boot_ci.upper
            );
            assert_eq!(boot_ci.confidence, 0.95);
        }
    }

    #[test]
    fn test_bootstrap_seed_reproducibility() {
        let ev_a = make_eval();
        let ev_b = make_eval();
        let opts = CompareOpts {
            n_bootstrap: 20,
            seed: 123,
            confidence: 0.95,
        };

        let r1 = compare(&ev_a, &ev_b, &opts).unwrap();
        let r2 = compare(&ev_a, &ev_b, &opts).unwrap();

        let ci1 = r1.ci.as_ref().unwrap();
        let ci2 = r2.ci.as_ref().unwrap();
        for key in ci1.keys() {
            assert_eq!(
                ci1[key].lower, ci2[key].lower,
                "CI lower mismatch for {key}"
            );
            assert_eq!(
                ci1[key].upper, ci2[key].upper,
                "CI upper mismatch for {key}"
            );
        }
    }

    #[test]
    fn test_compare_before_evaluate_errors() {
        let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
        let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
        let ev_a = COCOeval::new(gt, dt, IouType::Bbox);
        // ev_a has not called evaluate(), so compare should fail
        let gt2 = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
        let dt2 = gt2.load_res(&fixtures_dir().join("dt.json")).unwrap();
        let ev_b = COCOeval::new(gt2, dt2, IouType::Bbox);

        let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
        assert!(err.to_string().contains("evaluate()"));
    }

    #[test]
    fn test_compare_per_category() {
        let ev_a = make_eval();
        let ev_b = make_eval();
        let result = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap();

        // Per-category deltas should all be zero for identical models
        for cat in &result.per_category {
            assert!(
                cat.delta.abs() < 1e-10,
                "expected zero delta for {}, got {}",
                cat.cat_name,
                cat.delta
            );
            assert!(cat.ap_a >= 0.0 || cat.ap_b >= 0.0);
        }
    }

    #[test]
    fn test_compare_invalid_confidence() {
        let ev_a = make_eval();
        let ev_b = make_eval();
        let opts = CompareOpts {
            confidence: 1.5,
            ..Default::default()
        };
        let err = compare(&ev_a, &ev_b, &opts).unwrap_err();
        assert!(err.to_string().contains("confidence"));
    }
}
