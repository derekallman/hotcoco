//! Presentation of summary metrics: printed lines, result maps, and DTOs.
//!
//! Everything here formats or reshapes numbers computed elsewhere: the reduction
//! is [`super::summarize`]'s, the metric formulas are
//! [`metrics::counts`](crate::metrics::counts)'. What this module owns is the
//! presentation — which numbers appear, under which names, in which order — plus
//! assembling [`EvalReport`].

use std::collections::BTreeMap;

use crate::metrics::mean_or_missing;
use crate::params::{IouType, Params, is_rounded_default};
use crate::report::{EvalReport, Provenance};

use super::accumulate::AccumulatedEval;
use super::catalog::{MetricDef, build_metric_defs};
use super::results::{EvalParams, EvalResults};
use super::summarize::{per_cat_ap_and_curves, per_cat_ap_static, per_cat_ar, summarize_impl};
use super::{COCOeval, EvalMode, Stage};

impl COCOeval {
    /// Ways this run's parameters depart from the reference configuration.
    ///
    /// Public because [`Provenance`] is a single bit and the *reason* is what a
    /// caller can act on. The Python bindings turn each entry into a
    /// `warnings.warn`, which is how these reach a notebook — `summarize()`
    /// writes them to fd 2, and that bypasses `sys.stderr` entirely.
    ///
    /// Empty means the numbers are directly comparable to the reference
    /// implementation's published output. "Default" is read up to float
    /// rounding: a grid within 1e-6 of the default (`torch.linspace` in `f32`
    /// drifts a few `f32` ulps) is the default grid, because pycocotools
    /// evaluates it to the same bits, while a
    /// changed `max_dets` or area range is a different metric wearing the same
    /// name however faithfully it is computed. Non-empty means they are not, and the
    /// same fact drives both the `summarize()` warnings and [`Provenance`]: a
    /// report claiming `ParityVerified` on custom `iou_thrs` is claiming a check
    /// nobody ran.
    ///
    /// This is the *whole* comparability predicate, not part of one — geometry,
    /// eval mode and parameters all. Anything that can make a run incomparable
    /// belongs in this list; testing a condition at the `report()` call site
    /// instead downgrades the run silently, with no matching `summarize()`
    /// warning.
    pub fn reference_deviations(&self) -> Vec<String> {
        self.deviations_for(&self.params)
    }

    /// The [`reference_deviations`](Self::reference_deviations) of what
    /// [`summarize`](Self::summarize) reports: the params the last
    /// `accumulate()` recorded ([`AccumulatedEval::params`]), or `params`
    /// before anything is accumulated. `summarize()` warns with these, so its
    /// warnings describe the configuration of the table beneath them, edited
    /// `params` or not.
    pub fn summary_deviations(&self) -> Vec<String> {
        self.deviations_for(self.eval.as_ref().map_or(&self.params, |eval| &eval.params))
    }

    /// The one body behind both deviation lists, over `params`.
    fn deviations_for(&self, params: &Params) -> Vec<String> {
        let mut out = Vec::new();

        // Incomparable whatever the parameters, so these are checked first.
        if params.iou_type == IouType::Obb {
            out.push(
                "oriented-box evaluation has no reference implementation to check against; \
                 these numbers are a hotcoco extension, not leaderboard-comparable."
                    .to_string(),
            );
        }
        if self.eval_mode == EvalMode::OpenImages {
            // `tests/test_parity_oid.py` matches the TensorFlow reference on group-of
            // handling, IoA containment and all-points AP. What remains unimplemented
            // is the Challenge's non-exhaustive image-level-label rule — detections
            // of an unverified class are ignored, and of a negatively-labeled class
            // are false positives — which needs per-image label data COCO JSON
            // cannot carry. So a real challenge submission would still differ.
            out.push(
                "Open Images evaluation matches the TensorFlow reference for group-of \
                 handling and AP, but does not implement the challenge's non-exhaustive \
                 image-level-label rule, so these numbers are not leaderboard-comparable."
                    .to_string(),
            );
        }

        // Parameter deviations only mean something where there is a reference to
        // deviate *from*: `scripts/parity.py` (pycocotools) and `tests/test_parity_lvis.py`.
        //
        // Exhaustive rather than an early return, so a fourth `EvalMode` cannot
        // inherit `parity_verified` for free — a mode with no checked reference
        // must say so, not skip the checks and stay silent.
        match self.eval_mode {
            EvalMode::Coco | EvalMode::Lvis => {}
            EvalMode::OpenImages => return out, // already flagged above
        }

        let defaults = Params::new(params.iou_type);

        // A default grid rounded through `f32` (what torchmetrics passes) matches
        // pycocotools bit for bit, so it is not a deviation; see `is_rounded_default`.
        // Its allowance is wider than `iou_thr_idx`'s, though, so a grid can be
        // "the default" while AP50 or AP75 cannot find its threshold and prints
        // -1.000; that grid is flagged, since the message says exactly that.
        let unresolved = build_metric_defs(params, self.eval_mode)
            .iter()
            .filter_map(|m| m.iou_thr)
            .any(|thr| params.iou_thr_idx(thr).is_none());
        let iou_off = unresolved || !is_rounded_default(&params.iou_thrs, &defaults.iou_thrs);
        let rec_off = !is_rounded_default(&params.rec_thrs, &defaults.rec_thrs);

        if iou_off {
            out.push(
                "iou_thrs differ from default (0.50:0.05:0.95). AP50/AP75 lines might show -1.000."
                    .to_string(),
            );
        }

        let expected_max_dets = if self.eval_mode == EvalMode::Lvis {
            vec![crate::coco::LVIS_MAX_DETS_PER_IMAGE]
        } else {
            defaults.max_dets.clone()
        };
        if params.max_dets != expected_max_dets {
            out.push(format!(
                "max_dets differ from expected ({:?}). AR lines may use unexpected max_dets values.",
                expected_max_dets
            ));
        }

        let default_labels: Vec<&str> = defaults
            .area_ranges
            .iter()
            .map(|ar| ar.label.as_str())
            .collect();
        if !params
            .area_ranges
            .iter()
            .map(|ar| ar.label.as_str())
            .eq(default_labels.iter().copied())
        {
            out.push(format!(
                "area range labels differ from default ({:?}). Per-size metrics may not find their area range.",
                default_labels
            ));
        }

        // Area-range *bounds*, not just labels. The `params.areaRng` setter
        // deliberately preserves the existing labels, so redefining "small" as
        // [0, 100] passes the label check above while measuring a different
        // object-size bucket — the one path a Python caller actually takes.
        if !params
            .area_ranges
            .iter()
            .map(|ar| ar.range)
            .eq(defaults.area_ranges.iter().map(|ar| ar.range))
        {
            out.push(
                "area range bounds differ from default. APs/APm/APl measure different \
                 object-size buckets than the reference."
                    .to_string(),
            );
        }

        // The 101-point recall grid defines what AP *means*: it is the x-axis the
        // precision curve is averaged over. A different grid is a different metric
        // wearing the same name.
        if rec_off {
            out.push(format!(
                "rec_thrs differ from the default {}-point grid. AP is averaged over a \
                 different recall axis than the reference.",
                defaults.rec_thrs.len()
            ));
        }

        // Class-agnostic pooling is a different question than the leaderboard asks.
        if !params.use_cats {
            out.push(
                "use_cats is false, so detections are pooled across categories. This is \
                 not the per-category AP any COCO or LVIS leaderboard reports."
                    .to_string(),
            );
        }

        // Custom sigmas redefine OKS, and OKS is the similarity keypoint AP is built on.
        if params.iou_type == IouType::Keypoints && params.kpt_oks_sigmas != defaults.kpt_oks_sigmas
        {
            out.push(
                "kpt_oks_sigmas differ from the COCO defaults, which redefines OKS. \
                 Keypoint AP is no longer COCO keypoint AP."
                    .to_string(),
            );
        }

        out
    }

    /// Whether this run's numbers can be presented as leaderboard-comparable.
    ///
    /// The single mapping from [`reference_deviations`](Self::reference_deviations)
    /// to a [`Provenance`] bit, exposed separately so a renderer can have the bit
    /// without building a whole report. Read it; never re-derive it from
    /// `iou_type` or `eval_mode` — that is the silent downgrade [`Provenance`]
    /// exists to prevent.
    pub fn provenance(&self) -> Provenance {
        if self.reference_deviations().is_empty() {
            Provenance::ParityVerified
        } else {
            Provenance::Extension
        }
    }

    /// Return the summary metric lines as strings without printing.
    ///
    /// Computes stats (setting `self.stats`) and returns each formatted line.
    /// Prints nothing — not the lines, and not the
    /// [`summary_deviations`](Self::summary_deviations) warnings either;
    /// [`summarize`](Self::summarize) owns those.
    ///
    /// Reads the last [`accumulate`](Self::accumulate)'s arrays under the
    /// params it recorded ([`AccumulatedEval::params`]), so `params` edited
    /// since then neither relabel nor reshuffle its numbers.
    pub fn summarize_lines(&mut self) -> Vec<String> {
        let eval = match &self.eval {
            Some(e) => e,
            None => return Vec::new(),
        };

        let metrics = build_metric_defs(&eval.params, self.eval_mode);
        let stats = summarize_impl(
            eval,
            self.eval_mode,
            &self.coco_gt().dataset.categories,
            &metrics,
        );
        let lines = self.summary_text(eval, &stats);
        self.stats = Some(stats);
        self.advance_to(Stage::Summarized);
        lines
    }

    /// The printed table for `stats`, summarized from `eval`: pycocotools'
    /// lines, or one `KEY = value` line per metric for LVIS and Open Images.
    fn summary_text(&self, eval: &AccumulatedEval, stats: &[f64]) -> Vec<String> {
        let metrics = build_metric_defs(&eval.params, self.eval_mode);
        let mut lines = Vec::with_capacity(metrics.len() + 1);
        let sweep = iou_sweep_label(&eval.params.iou_thrs);

        for (m, &val) in metrics.iter().zip(stats.iter()) {
            let val_str = Self::format_metric(val);

            if self.eval_mode == EvalMode::Lvis || self.eval_mode == EvalMode::OpenImages {
                lines.push(format!(" {:>10} = {}", m.name, val_str));
            } else {
                let metric_name = if m.ap {
                    "Average Precision"
                } else {
                    "Average Recall"
                };
                let metric_short = if m.ap { "(AP)" } else { "(AR)" };
                let iou_str = match m.iou_thr {
                    Some(thr) => format!("{:.2}", thr),
                    None => sweep.clone(),
                };
                // pycocotools' `iStr`, character for character: log parsers
                // read this table.
                lines.push(format!(
                    " {:<18} {} @[ IoU={:<9} | area={:>6} | maxDets={:>3} ] = {}",
                    metric_name, metric_short, iou_str, m.area_lbl, m.max_det, val_str
                ));
            }
        }
        lines
    }

    /// Print the standard COCO evaluation summary.
    ///
    /// Each [`summary_deviations`](Self::summary_deviations) warning goes
    /// to stderr first, then each [`Self::summarize_lines`] line to stdout.
    /// When the last `accumulate()` does not describe the current run
    /// ([`check_accumulated`](Self::check_accumulated) fails), it still
    /// reports it, as pycocotools does, and says so on stderr first.
    pub fn summarize(&mut self) {
        if self.eval.is_none() {
            eprintln!("Please run evaluate() and accumulate() first.");
            return;
        }
        if let Err(e) = self.check_accumulated() {
            eprintln!(
                "Warning: summarize() reports the last accumulate(), which does not describe \
                 the current run: {e}."
            );
        }
        for w in &self.summary_deviations() {
            eprintln!("Warning: {}", w);
        }
        for line in self.summarize_lines() {
            println!("{}", line);
        }
    }

    /// Format a metric value with three decimal places.
    ///
    /// The `-1.0` "not computed" sentinel prints as `-1.000` on its own, the
    /// same string pycocotools prints. No other value is coerced onto it: no
    /// metric here can legitimately be negative, so any other negative is a
    /// defect and must print as itself to stay visible.
    pub(super) fn format_metric(val: f64) -> String {
        format!("{:0.3}", val)
    }

    /// The summary-metric catalog for the current evaluation mode.
    ///
    /// One [`MetricDef`] per headline number, in the order `summarize()`,
    /// [`metric_keys`](Self::metric_keys) and [`stats`](Self::stats) use — so
    /// `metric_defs()[i]` describes `stats()[i]`, and a renderer can label a
    /// value from its definition instead of parsing its name.
    ///
    /// Built from `params` as they stand. After `params` are edited past the
    /// last `accumulate()`, `stats()` follow the params it recorded
    /// ([`AccumulatedEval::params`]) instead, and [`report`](Self::report)
    /// refuses until the run is redone.
    ///
    /// The list depends on `params` (it resolves the max-detection axis) and on
    /// `eval_mode`, so it is a method rather than a constant: COCO bbox/segm has
    /// 12 entries, keypoints 10, LVIS 13, Open Images 1.
    pub fn metric_defs(&self) -> Vec<MetricDef> {
        build_metric_defs(&self.params, self.eval_mode)
    }

    /// Metric key names in canonical display order for the current evaluation mode.
    ///
    /// Returns the same ordered list that drives `summarize()` and `get_results()`.
    /// For standard COCO bbox/segm: `["AP", "AP50", ..., "ARl"]` (12 keys).
    /// For keypoints: 10 keys. For LVIS: 13 keys.
    ///
    /// The names projected out of [`metric_defs`](Self::metric_defs) — one list,
    /// so the keys and the definitions cannot fall out of order with each other.
    pub fn metric_keys(&self) -> Vec<&'static str> {
        self.metric_defs().into_iter().map(|m| m.name).collect()
    }

    /// Per-category AP keyed by category *name*, in the accumulation's K-axis
    /// order ([`AccumulatedEval::cat_ids`]).
    ///
    /// The one place the name→AP table is derived, so [`report`](Self::report)
    /// and [`get_results`](Self::get_results) agree on which classes exist.
    /// Categories reporting the `-1.0` "not computed" sentinel, and ids with no
    /// category record to name them, are dropped. A `use_cats = false` run has
    /// no per-class entries: its one K slot is the pool, not the first category.
    fn per_class_ap_named(&self, eval: &AccumulatedEval) -> Vec<(String, f64)> {
        self.named(per_cat_ap_static(eval, self.eval_mode))
    }

    /// `per_cat`, one metric of each category by id, named as
    /// [`per_class_ap_named`](Self::per_class_ap_named) names them.
    fn named(&self, per_cat: Vec<(u64, f64)>) -> Vec<(String, f64)> {
        per_cat
            .into_iter()
            .filter(|&(_, v)| v >= 0.0)
            .filter_map(|(cat_id, v)| self.coco_gt().get_cat(cat_id).map(|c| (c.name.clone(), v)))
            .collect()
    }

    /// Return summary metrics as a `BTreeMap<metric_name, value>`.
    ///
    /// Must be called after [`summarize`](COCOeval::summarize). Returns an empty map
    /// if `summarize` has not run since the last `evaluate()` and `accumulate()`,
    /// or `params` changed after them — the summary would describe another run.
    ///
    /// # Arguments
    ///
    /// * `prefix` — When `Some("val/bbox")`, keys become `"val/bbox/AP"` and so on.
    ///   When `None`, keys are bare metric names (`"AP"`, `"AR100"`, …).
    /// * `per_class` — When `true` and [`accumulate`](COCOeval::accumulate) has been
    ///   run, adds per-category AP entries keyed as `"AP/{cat_name}"` (or
    ///   `"{prefix}/AP/{cat_name}"` with a prefix). Categories where all precision
    ///   values are −1 are skipped.
    ///
    /// # Metric keys
    ///
    /// For LVIS mode: `AP`, `AP50`, `AP75`, `APs`, `APm`, `APl`, `APr`, `APc`, `APf`,
    /// `AR@300`, `ARs@300`, `ARm@300`, `ARl@300`.
    ///
    /// For standard COCO bbox/segm: `AP`, `AP50`, `AP75`, `APs`, `APm`, `APl`,
    /// `AR1`, `AR10`, `AR100`, `ARs`, `ARm`, `ARl`.
    ///
    /// For keypoints: `AP`, `AP50`, `AP75`, `APm`, `APl`,
    /// `AR`, `AR50`, `AR75`, `ARm`, `ARl`.
    pub fn get_results(&self, prefix: Option<&str>, per_class: bool) -> BTreeMap<String, f64> {
        let Ok((eval, stats)) = self.current_summary("get_results()") else {
            return BTreeMap::new();
        };

        let keys = self.metric_keys();

        let make_key = |metric: &str| -> String {
            match prefix {
                Some(p) => format!("{p}/{metric}"),
                None => metric.to_string(),
            }
        };

        let mut results: BTreeMap<String, f64> = keys
            .iter()
            .zip(stats.iter())
            .map(|(&k, &v)| (make_key(k), v))
            .collect();

        if per_class {
            for (name, ap) in self.per_class_ap_named(eval) {
                results.insert(make_key(&format!("AP/{name}")), ap);
            }
        }

        results
    }

    /// Compute F-beta scores after `accumulate()`.
    ///
    /// Returns three metrics analogous to AP/AP50/AP75, but using max F-beta instead of
    /// mean precision. For each (IoU threshold, category), finds the recall operating point
    /// that maximizes F-beta, then averages across categories.
    ///
    /// `beta` controls the precision/recall trade-off:
    /// - `beta = 1.0`  → F1 (harmonic mean, equal weight)
    /// - `beta < 1.0`  → weights precision more heavily
    /// - `beta > 1.0`  → weights recall more heavily
    ///
    /// Returns an empty map if `accumulate()` has not run since the last
    /// `evaluate()`, or `params` changed after it.
    ///
    /// Keys are `F1`, `F1_50`, `F1_75` (or `F2`, `F0.5`, `F0.5_50`, … for other
    /// betas — integer betas print undecorated, fractional ones with minimal
    /// digits). The separator is not decorative: `F1` + `50` reads as an
    /// unrelated metric named `F150`.
    pub fn f_scores(&self, beta: f64) -> BTreeMap<String, f64> {
        let Ok(eval) = self.current_accumulation("f_scores()") else {
            return BTreeMap::new();
        };
        let params = &eval.params;

        let a_idx = params.all_area_idx();
        // `max_det_idx`, not `shape.m - 1`: the F-scores are the AP/AP50/AP75
        // rows in another metric, so they must read the same M slot those do.
        let m_idx = params.max_det_idx();

        // `Params::iou_thr_idx` owns this lookup, tolerance included: `F1_50`
        // names the 0.50 slice or nothing, exactly as `AP50` does.
        let t50 = params.iou_thr_idx(0.5);
        let t75 = params.iou_thr_idx(0.75);

        // Single pass: compute max-F-beta per (t_idx, k_idx), accumulate into
        // three (sum, count) buckets — overall, then the two single-threshold ones.
        let mut buckets = [(0.0_f64, 0_usize); 3];

        for t_idx in 0..eval.shape.t {
            for k_idx in 0..eval.shape.k {
                let precisions: Vec<f64> = (0..eval.shape.r)
                    .map(|r_idx| {
                        eval.precision[eval.precision_idx(t_idx, r_idx, k_idx, a_idx, m_idx)]
                    })
                    .collect();

                if let Some(max_f) =
                    crate::metrics::counts::max_f_beta(&precisions, &params.rec_thrs, beta)
                {
                    let in_bucket = [true, Some(t_idx) == t50, Some(t_idx) == t75];
                    for (bucket, hit) in buckets.iter_mut().zip(in_bucket) {
                        if hit {
                            bucket.0 += max_f;
                            bucket.1 += 1;
                        }
                    }
                }
            }
        }

        // `f64`'s `Display` prints the minimal digits: `1.0` → "F1", `2.0` →
        // "F2", `0.5` → "F0.5". One rule for every beta, so the key spelling
        // never depends on which branch produced it.
        let prefix = format!("F{}", beta);

        let names = [
            prefix.clone(),
            format!("{prefix}_50"),
            format!("{prefix}_75"),
        ];
        names
            .into_iter()
            .zip(buckets)
            .map(|(name, (sum, count))| (name, mean_or_missing(sum, count)))
            .collect()
    }

    /// The [`print_results`](Self::print_results) lines, without printing.
    ///
    /// Empty when [`get_results`](Self::get_results) is: until
    /// [`summarize`](COCOeval::summarize) has run on the current run. Bindings
    /// whose stdout is not fd 1 (Python's `sys.stdout`, a notebook cell) print
    /// these themselves.
    pub fn print_results_lines(&self) -> Vec<String> {
        // Zipped straight against `stats`, which `metric_keys()` is parallel to.
        // Round-tripping through a map would need an `unwrap_or(-1.0)` default
        // that is indistinguishable from a real `-1.000`.
        let Ok((eval, stats)) = self.current_summary("print_results()") else {
            return Vec::new();
        };
        let keys = self.metric_keys();
        if self.eval_mode == EvalMode::Lvis {
            let sweep = iou_sweep_label(&eval.params.iou_thrs);
            let max_dets = eval.params.max_det();
            return keys
                .iter()
                .zip(stats)
                .map(|(&key, &val)| lvis_api_line(key, val, &sweep, max_dets))
                .collect();
        }
        keys.iter()
            .zip(stats)
            .map(|(&key, &val)| format!(" {:>10} = {}", key, Self::format_metric(val)))
            .collect()
    }

    /// Print results to stdout in a compact key=value format.
    ///
    /// Must be called after [`summarize`](COCOeval::summarize). Prints nothing if
    /// `summarize` has not been run (emits a warning to stderr instead).
    pub fn print_results(&self) {
        let lines = self.print_results_lines();
        if lines.is_empty() {
            eprintln!(
                "No results to print. Run evaluate(), accumulate(), and summarize() first, \
                 and again after changing params."
            );
            return;
        }
        for line in lines {
            println!("{line}");
        }
    }

    /// Build a serializable [`EvalResults`] from the current evaluation state.
    ///
    /// Must be called after [`summarize`](COCOeval::summarize).
    ///
    /// # Errors
    ///
    /// [`report`](Self::report)'s: an [`Error::InvalidState`](crate::Error::InvalidState) until the current
    /// run is summarized.
    ///
    /// # Arguments
    ///
    /// * `per_class` — When `true`, includes per-category AP values in the result.
    ///   Categories where all precision values are −1 are excluded.
    pub fn results(&self, per_class: bool) -> crate::error::Result<EvalResults> {
        // A projection of the report, so the two can never disagree about a
        // metric. `params` is taken from the typed `Params` rather than from the
        // report's opaque `serde_json::Value`, which keeps the serialized shape
        // of `EvalResults` byte-stable for anyone parsing saved result files.
        let report = self.report_for("results()")?;

        let per_class_map = per_class.then(|| {
            report
                .per_class
                .iter()
                .filter_map(|(name, m)| m.get("AP").map(|&ap| (name.clone(), ap)))
                .collect()
        });

        Ok(EvalResults {
            hotcoco_version: env!("CARGO_PKG_VERSION").to_string(),
            provenance: report.provenance,
            reference_deviations: self.reference_deviations(),
            params: EvalParams::from_eval(self),
            metrics: report
                .metrics
                .into_iter()
                .map(|(k, v)| (k, crate::metrics::or_missing(v)))
                .collect(),
            per_class: per_class_map,
        })
    }

    /// Assemble a [`EvalReport`] from this evaluation.
    ///
    /// Requires [`summarize`](COCOeval::summarize) to have been called. This is
    /// the shape every metric family reports in, so a renderer that can draw a
    /// detection report can draw a panoptic or tracking one unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`](crate::Error::InvalidState) until the current run is summarized: before
    /// `evaluate()`, `accumulate()`, and `summarize()` have run in turn, after
    /// a later `evaluate()` or `accumulate()` retires the summary, and after
    /// `params` change. A report of a retired summary would describe one run
    /// under another's configuration.
    ///
    /// # Provenance
    ///
    /// [`Provenance::ParityVerified`] only when this run is actually comparable to
    /// a reference implementation's published numbers — COCO bbox/segm/keypoints
    /// against pycocotools, or LVIS against `lvis-api`, **with reference
    /// parameters**. Anything else is [`Provenance::Extension`]:
    ///
    /// - oriented boxes, which are a real metric with no reference to be standard against
    /// - Open Images, whose protocol hotcoco implements but has no checked reference for
    /// - any run with custom `iou_thrs`, `rec_thrs`, `max_dets`, area-range labels or
    ///   bounds, `use_cats = false`, or `kpt_oks_sigmas` — parity is a property
    ///   of the *configuration*, not of the `iou_type`
    ///
    /// # Per class
    ///
    /// `AP` and `AR` for each category with ground truth, over every IoU
    /// threshold at `area="all"` and the largest `max_dets`. Open Images
    /// reports `AP` alone.
    ///
    /// # Curves
    ///
    /// The aggregate precision-recall curve per IoU threshold (`pr@0.50` …),
    /// averaged over categories at `area="all"` and the largest `max_dets`, plus
    /// the shared `rec_thrs` x-axis. That is the slice a chart actually draws;
    /// the full `T×R×K×A×M` tensor stays reachable through
    /// [`accumulated`](COCOeval::accumulated) rather than being copied in here
    /// (on COCO it is ~1M floats).
    pub fn report(&self) -> crate::error::Result<EvalReport> {
        self.report_for("report()")
    }

    /// [`report`](Self::report), with `method` naming the caller in the
    /// error, since [`results`](Self::results) is built from it.
    fn report_for(&self, method: &str) -> crate::error::Result<EvalReport> {
        let (eval, stats) = self.current_summary(method)?;
        self.report_of(eval, stats)
    }

    /// The report of one accumulation of this run and its summary: the whole
    /// run's, or a slice of its images.
    pub(super) fn report_of(
        &self,
        eval: &AccumulatedEval,
        stats: &[f64],
    ) -> crate::error::Result<EvalReport> {
        let provenance = self.provenance();

        let keys = self.metric_keys();
        let mut report = EvalReport::new("detection", provenance)
            .with_metrics(
                keys.iter()
                    .copied()
                    .zip(stats.iter().map(|&v| crate::metrics::computed(v))),
            )
            .with_params(serde_json::to_value(EvalParams::from_eval(self))?)
            .with_deviations(self.reference_deviations())
            .with_summary(self.summary_text(eval, stats));

        // Per-class AP. Categories with no valid precision anywhere report -1.0
        // and are omitted rather than recorded as a real score.
        // Per-class AP and the curves below come from one walk over the
        // precision array.
        let (per_cat, curves) = per_cat_ap_and_curves(eval, self.eval_mode);
        for (name, ap) in self.named(per_cat) {
            report = report.with_class_metric(name, "AP", ap);
        }
        // Open Images has no AR: its one metric is AP.
        if self.eval_mode != EvalMode::OpenImages {
            for (name, ar) in self.named(per_cat_ar(eval)) {
                report = report.with_class_metric(name, "AR", ar);
            }
        }

        // LVIS frequency buckets as a structured group axis. Same values as the
        // APr/APc/APf headline metrics — this is a view of them, not a second
        // computation — but it saves renderers from string-matching metric names
        // to discover that a grouping exists.
        if self.eval_mode == EvalMode::Lvis {
            for (group, key) in [("rare", "APr"), ("common", "APc"), ("frequent", "APf")] {
                if let Some(v) = report.metric(key) {
                    report = report.with_group_metric(group, "AP", v);
                }
            }
        }

        // Aggregate PR curves: mean precision over categories at each recall
        // threshold, for each IoU threshold. The curve a chart draws must be
        // the curve the headline AP was averaged from, so it reads the same M
        // slot — `max_det_idx`, not the last one.
        let params = &eval.params;
        for (&thr, curve) in params.iou_thrs.iter().zip(curves) {
            report = report.with_curve(format!("pr@{thr:.2}"), curve);
        }
        report = report.with_curve("rec_thrs", params.rec_thrs.clone());

        Ok(report)
    }
}

/// The IoU sweep as pycocotools and lvis-api label it: the first and last
/// thresholds, `"0.50:0.95"` for the default grid.
fn iou_sweep_label(iou_thrs: &[f64]) -> String {
    match (iou_thrs.first(), iou_thrs.last()) {
        (Some(first), Some(last)) => format!("{first:.2}:{last:.2}"),
        _ => "none".to_string(),
    }
}

/// One line of lvis-api's `print_results()` table, read off the metric's key
/// as lvis-api reads it: a digit after `AP` is an IoU threshold, `r`/`c`/`f`
/// a frequency group, `s`/`m`/`l` an area range.
fn lvis_api_line(key: &str, val: f64, sweep: &str, max_dets: usize) -> String {
    let (title, kind) = if key.contains("AP") {
        ("Average Precision", "(AP)")
    } else {
        ("Average Recall", "(AR)")
    };
    let third = key.chars().nth(2);
    let iou = match third {
        Some(c) if c.is_ascii_digit() => key[2..]
            .parse::<f64>()
            .map_or_else(|_| sweep.to_string(), |pct| format!("{:.2}", pct / 100.0)),
        _ => sweep.to_string(),
    };
    let group = match third {
        Some(c @ ('r' | 'c' | 'f')) => c.to_string(),
        _ => "all".to_string(),
    };
    let area = match third {
        Some(c @ ('s' | 'm' | 'l')) => c.to_string(),
        _ => "all".to_string(),
    };
    format!(
        " {:<18} {} @[ IoU={:<9} | area={:>6} | maxDets={:>3} catIds={:>3}] = {}",
        title,
        kind,
        iou,
        area,
        max_dets,
        group,
        COCOeval::format_metric(val)
    )
}

#[cfg(test)]
mod tests {
    use super::COCOeval;

    /// Only the `-1.0` sentinel may render as `-1.000`. The previous
    /// implementation collapsed *every* negative value to `-1.000`, so a
    /// defect score masqueraded as "not computed" on every printed surface.
    #[test]
    fn format_metric_does_not_mask_negative_defects() {
        assert_eq!(COCOeval::format_metric(-1.0), "-1.000");
        assert_eq!(COCOeval::format_metric(-0.5), "-0.500");
        assert_eq!(COCOeval::format_metric(0.0), "0.000");
        assert_eq!(COCOeval::format_metric(0.12345), "0.123");
        assert_eq!(COCOeval::format_metric(1.0), "1.000");
    }
}
