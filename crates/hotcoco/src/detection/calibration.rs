use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use super::COCOeval;
use super::matching::CellRef;
use crate::metrics::calibration::{calibration_curve, calibration_error, scores_in_unit_interval};

// Private for the same reason as `BootstrapCI` in `compare.rs`.
use crate::metrics::calibration::CalibrationBin;

/// Confidence calibration analysis result.
///
/// Measures how well a model's predicted confidence scores align with actual
/// detection accuracy. A perfectly calibrated model produces detections at
/// confidence 0.8 that are correct 80% of the time.
///
/// Use [`COCOeval::calibration`] to compute. For the underlying math on arbitrary
/// `(score, correct)` arrays — no evaluator required — see
/// [`metrics::calibration`](crate::metrics::calibration).
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationResult {
    /// Expected Calibration Error — weighted mean of |accuracy - confidence| per bin.
    pub ece: f64,
    /// Maximum Calibration Error — worst per-bin |accuracy - confidence|.
    pub mce: f64,
    /// Per-bin breakdown.
    pub bins: Vec<CalibrationBin>,
    /// Per-category ECE, keyed by category ID. A category with no counted
    /// detection — ground truth only, or every detection ignored — has no
    /// calibration to measure and is absent, not `0.0`.
    pub per_category: BTreeMap<u64, f64>,
    /// IoU threshold used to define "correct" (TP).
    pub iou_threshold: f64,
    /// Number of bins.
    pub n_bins: usize,
    /// Total number of (non-ignored) detections analyzed.
    pub num_detections: usize,
}

/// Confidences and outcomes as parallel arrays — the shape every metric function
/// in [`metrics`](crate::metrics) takes.
type ScoredOutcomes = (Vec<f64>, Vec<bool>);

impl COCOeval {
    /// Compute confidence calibration metrics.
    ///
    /// Requires [`evaluate`](COCOeval::evaluate) to have been called first.
    /// Buckets the matched detections by confidence score and computes accuracy
    /// (fraction of TPs) per bin. It reads the match results and no dataset, so
    /// the evaluator [`StreamingEval::finalize`](super::StreamingEval::finalize)
    /// returns answers too.
    ///
    /// This is the detection adapter over
    /// [`metrics::calibration`](crate::metrics::calibration): it decides which
    /// detections count (the "all" area range, non-ignored, at `iou_threshold`)
    /// and the metric functions do the rest. To calibrate scores that did not come
    /// from a `COCOeval`, call those functions directly.
    ///
    /// # Arguments
    ///
    /// - `n_bins` — number of equal-width bins in [0, 1] (default 10)
    /// - `iou_threshold` — IoU threshold for TP/FP classification (default 0.5).
    ///   Must match one of `params.iou_thrs`.
    ///
    /// # Errors
    ///
    /// Returns `Err` if `evaluate()` has not been called, if `iou_threshold` is
    /// not found in `params.iou_thrs`, or if any detection score falls outside
    /// `[0, 1]`. The last is rejected rather than clamped: binning saturates an
    /// out-of-range score into an end bin while keeping its raw magnitude in the
    /// bin mean, so unnormalized scores would otherwise yield a calibration error
    /// above 1.0 with nothing to indicate why.
    pub fn calibration(
        &self,
        n_bins: usize,
        iou_threshold: f64,
    ) -> crate::error::Result<CalibrationResult> {
        let Some(inputs) = self.eval_inputs.as_ref() else {
            return Err(crate::error::Error::InvalidState(
                "calibration() requires evaluate() to be called first".into(),
            ));
        };

        if n_bins == 0 {
            // No bin holds no detection, and the error over none is 0.0:
            // a perfect score for an argument that asked for nothing.
            return Err(crate::error::Error::InvalidInput(
                "n_bins must be at least 1".into(),
            ));
        }

        // An exact threshold, not a snap: it names the definition of "correct".
        // Listed in the current grid and resolved to its evaluate-time row.
        if self.params.iou_thr_idx(iou_threshold).is_none() {
            return Err(crate::error::Error::InvalidInput(format!(
                "iou_threshold={iou_threshold} not found in params.iou_thrs={:?}",
                self.params.iou_thrs
            )));
        }
        let t_idx = self
            .evaluated_iou_row(iou_threshold)
            .ok_or_else(|| super::not_evaluated_at(iou_threshold))?;

        // Collect detections globally and per-category
        let mut all: ScoredOutcomes = (Vec::new(), Vec::new());
        let mut per_cat: HashMap<u64, ScoredOutcomes> = HashMap::new();

        // The "all" area range of the run `evaluate()` made, each cell cut at that
        // run's largest cap: the cells `default_cells` selects for TIDE and
        // per-image diagnostics, read here without their records. A run with no
        // area range matched nothing in any.
        let area = inputs.params.all_area_idx();
        let pairs = if inputs.params.area_ranges.is_empty() {
            0
        } else {
            self.cells.len()
        };
        for pair in 0..pairs {
            let block = self.cells.block(CellRef::new(pair, area));
            let scores = self.cells.scores(pair);
            let ignored = |d: usize| block.ignore(d, t_idx..t_idx + 1) != 0;
            // A pair with no detection that counts (ground truth only, or every
            // detection ignored) creates no entry. A category whose pairs are
            // all like that has no calibration error to report, and an entry
            // over empty arrays would report a perfect 0.0 for it.
            if (0..scores.len()).all(ignored) {
                continue;
            }
            // Looked up once per pair rather than once per detection. A pooled
            // (`use_cats` off) pair belongs to no category: it counts toward the
            // whole, and `per_category` stays empty.
            let (_, cat_id) = self.cells.ids(pair);
            let mut cat = (cat_id != super::POOLED_CAT).then(|| per_cat.entry(cat_id).or_default());
            for (d, &score) in scores.iter().enumerate() {
                if ignored(d) {
                    continue;
                }
                let correct = block.matched(d, t_idx..t_idx + 1) != 0;
                if let Some(cat) = cat.as_mut() {
                    cat.0.push(score);
                    cat.1.push(correct);
                }
                all.0.push(score);
                all.1.push(correct);
            }
        }

        // Scores must be confidences in [0, 1]. Detection scores arrive straight
        // from user JSON, so a model exporting logits lands here; failing loudly
        // beats a plausible-looking number nobody can interpret. Checking `all`
        // covers the per-category vectors too, since every detection is pushed to
        // both. The predicate itself belongs to `metrics::calibration` — it is a
        // property of the functions being called, not of detection.
        scores_in_unit_interval(&all.0)
            .map_err(|e| crate::error::Error::InvalidInput(format!("calibration(): {e}")))?;

        let bins = calibration_curve(&all.0, &all.1, n_bins);
        let (ece, mce) = calibration_error(&bins);

        let per_category: BTreeMap<u64, f64> = per_cat
            .iter()
            .map(|(&cat_id, (scores, matched))| {
                let cat_bins = calibration_curve(scores, matched, n_bins);
                (cat_id, calibration_error(&cat_bins).0)
            })
            .collect();

        Ok(CalibrationResult {
            ece,
            mce,
            bins,
            per_category,
            iou_threshold,
            n_bins,
            num_detections: all.0.len(),
        })
    }
}
