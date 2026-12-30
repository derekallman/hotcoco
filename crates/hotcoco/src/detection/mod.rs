//! The detection metric family.
//!
//! [`COCOeval`] is the driver: a faithful port of `pycocotools/cocoeval.py`'s
//! `evaluate` → `accumulate` → `summarize` lifecycle for bbox, segm, keypoint
//! and oriented-box geometry, plus the two protocol variants that share it —
//! LVIS federated evaluation ([`COCOeval::new_lvis`]) and Open Images
//! ([`COCOeval::new_oid`]).
//!
//! Layered on the same evaluated cells are the analysis methods, which are
//! adapters rather than metric implementations: they decide which detections
//! count, marshal them into flat arrays, and call
//! [`crate::metrics`]. TIDE's error taxonomy ([`TideErrors`]) and per-image
//! diagnostics ([`ImageDiagnostics`]) are the exceptions that stay here, being
//! genuinely detection-shaped.

mod accumulate;
mod calibration;
mod catalog;
mod compare;
mod confusion;
mod dets;
mod diagnostics;
mod eval;
mod evaluate;
pub mod expand;
pub mod hierarchy;
mod iou;
mod matching;
mod mode;
mod report;
mod results;
pub mod slice;
mod streaming;
mod summarize;
mod tide;

pub use accumulate::{AccumulatedEval, EvalShape};
pub use calibration::CalibrationResult;
pub use catalog::MetricDef;
pub use compare::{
    CategoryDelta, CompareHtmlExtras, CompareOpts, ComparePrCurve, ComparisonResult, compare,
    compare_html_extras,
};
pub use confusion::ConfusionMatrix;
pub use diagnostics::{
    AnnotationIndex, CropAnnotationStatuses, DtStatus, ErrorProfile, FilteredCropSummaries,
    GtStatus, ImageDiagnostics, ImageSummary, LabelError, LabelErrorType,
};
pub use eval::{DetectionEval, ImageUpdate};
pub use matching::{EvalImg, IouMatrix};
pub use mode::{EvalMode, FreqGroup};
pub use results::{EvalParams, EvalResults};
pub use slice::{SliceResult, SlicedResults};
pub use streaming::StreamingEval;
pub use tide::TideErrors;

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::coco::{AreaRule, COCO, GtSource};
use crate::detection::hierarchy::Hierarchy;
use crate::error::Error;
use crate::params::{IouType, Params};
use crate::primitives::greedy::score_order;

/// The category key of the one pooled cell per image under `use_cats = false`:
/// a value no real category id takes, so the pooled cell cannot collide with
/// category 0. `COCOeval::iou_matrices` keys the pooled cell by it; the Python
/// `ious` dict spells it `-1`, as pycocotools does.
pub const POOLED_CAT: u64 = u64::MAX;

/// The ids of `now` absent from `then`, as text, the first few of them.
fn ids_not_in(now: &[u64], then: &[u64]) -> Vec<String> {
    const SHOWN: usize = 5;
    let then: std::collections::HashSet<u64> = then.iter().copied().collect();
    let missing: Vec<u64> = now
        .iter()
        .copied()
        .filter(|id| !then.contains(id))
        .collect();
    let mut out: Vec<String> = missing.iter().take(SHOWN).map(u64::to_string).collect();
    if missing.len() > SHOWN {
        out.push(format!("and {} more", missing.len() - SHOWN));
    }
    out
}

/// `ids` sorted and without repeats: the shape every id list evaluation walks
/// has, and the one `np.unique` gives pycocotools'.
pub(in crate::detection) fn sorted_unique(mut ids: Vec<u64>) -> Vec<u64> {
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// How many of `n` items each parallel run takes, at least one.
fn run_len(n: usize) -> usize {
    n.div_ceil(crate::RUNS_PER_THREAD * crate::primitives::sim::pool_threads())
        .max(1)
}

/// The error for an analysis asked about a threshold the cells have no row for
/// — see [`COCOeval::evaluated_iou_row`].
fn not_evaluated_at(thr: f64) -> Error {
    Error::InvalidState(format!(
        "IoU threshold {thr} was not in params.iou_thrs when evaluate() ran; \
         call evaluate() again after changing iou_thrs"
    ))
}

/// The inputs of an evaluator's current run, from [`COCOeval::replay`]: build
/// an evaluator on the datasets in the same mode, then run each step under
/// the `params` recorded for it.
#[derive(Clone)]
pub struct Replay {
    /// The ground truth as the evaluator was built on it. Open Images: before
    /// hierarchy expansion.
    pub coco_gt: Arc<COCO>,
    /// The detections as the evaluator was built on them. LVIS: already cut
    /// to the per-image cap, and marked so.
    pub coco_dt: Arc<COCO>,
    /// `params` as `evaluate()` resolved them; `None` if it has not run.
    pub evaluated: Option<Params>,
    /// `params` as `accumulate()` read them; `None` if it has not run on the
    /// current evaluation.
    pub accumulated: Option<Params>,
    /// Whether `summarize()` has run on that accumulation.
    pub summarized: bool,
}

/// How far the current run has got. [`evaluate`](COCOeval::evaluate) starts a
/// run and each later step moves it on.
///
/// A step's output — `eval` from `accumulate()`, `stats` from `summarize()` —
/// stays in place when a new run starts, as pycocotools' `E.eval` and
/// `E.stats` do, so its presence does not say which run it describes. This
/// does. [`COCOeval::current_accumulation`] and
/// [`COCOeval::current_summary`] are the checks against it, and the policy on
/// which readers check lives there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    /// `evaluate()` has not run.
    New,
    Evaluated,
    Accumulated,
    Summarized,
}

/// Each step, beside the stage it moves a run to.
const STEPS: [(Stage, &str); 3] = [
    (Stage::Evaluated, "evaluate()"),
    (Stage::Accumulated, "accumulate()"),
    (Stage::Summarized, "summarize()"),
];

impl Stage {
    /// The steps that take a run from `self` (exclusive) to `to`, joined for a
    /// message: `"accumulate() and summarize()"`.
    fn steps_to(self, to: Stage) -> String {
        let names: Vec<&str> = STEPS
            .iter()
            .filter(|&&(s, _)| s > self && s <= to)
            .map(|&(_, name)| name)
            .collect();
        match names.as_slice() {
            [] => String::new(),
            [one] => (*one).to_string(),
            [a, b] => format!("{a} and {b}"),
            [init @ .., last] => format!("{}, and {last}", init.join(", ")),
        }
    }
}

/// COCO evaluation engine.
///
/// Computes AP and AR metrics for bbox, segmentation, and keypoint predictions.
/// Also supports LVIS federated evaluation via [`COCOeval::new_lvis`].
///
/// The standard workflow is three steps:
///
/// ```no_run
/// # use hotcoco::{COCO, COCOeval, params::IouType};
/// # fn main() -> hotcoco::error::Result<()> {
/// # let coco_gt = COCO::new(std::path::Path::new("gt.json"))?;
/// # let coco_dt = coco_gt.load_res(std::path::Path::new("dt.json"))?;
/// let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
/// ev.evaluate()?;  // per-image IoU matching
/// ev.accumulate(); // aggregate into precision/recall curves
/// ev.summarize();  // print + store the summary metrics in ev.stats
/// # Ok(())
/// # }
/// ```
///
/// For LVIS, use [`run`](COCOeval::run) as a convenience:
///
/// ```no_run
/// # use hotcoco::{COCO, COCOeval, params::IouType};
/// # fn main() -> hotcoco::error::Result<()> {
/// # let coco_gt = COCO::new(std::path::Path::new("gt.json"))?;
/// # let coco_dt = coco_gt.load_res(std::path::Path::new("dt.json"))?;
/// let mut ev = COCOeval::new_lvis(coco_gt, coco_dt, IouType::Segm);
/// ev.run()?;
/// let results = ev.get_results(None, false); // BTreeMap<metric_name, f64>
/// # Ok(())
/// # }
/// ```
pub struct COCOeval {
    /// The ground truth: a `COCO` and the table filled from it, or the
    /// columns of a `data::Dataset` — see [`dets::GtHandle`]. Read through
    /// [`coco_gt`](Self::coco_gt), or [`gts`](Self::gts) on the paths that
    /// can take the columns.
    gt: dets::GtHandle,
    /// The detections: a results `COCO`, or the columns `load_res` kept for
    /// an array of boxes — see [`dets::DtHandle`]. Read through
    /// [`coco_dt`](Self::coco_dt), or [`dets`](Self::dets) on the paths that
    /// can take the columns.
    dt: dets::DtHandle,
    pub params: Params,
    /// The full per-image records, built on first access — see
    /// [`eval_imgs`](Self::eval_imgs). Reset by every `evaluate()`.
    eval_imgs: std::sync::OnceLock<Vec<Option<EvalImg>>>,
    /// The `"all"` area range's records alone, for the in-crate analyses that
    /// read only that range (see [`default_cells`](Self::default_cells)) —
    /// a quarter of [`eval_imgs`](Self::eval_imgs) on COCO's four ranges.
    default_eval_imgs: std::sync::OnceLock<Vec<Option<EvalImg>>>,
    /// Every gathered (image, category) pair, in the order `evaluate()` visits
    /// them — what `accumulate()` reads. Empty until `evaluate()` runs.
    cells: matching::Cells,
    /// What the last `evaluate()` saw; `None` until it runs.
    eval_inputs: Option<evaluate::EvalInputs>,
    ious: HashMap<(u64, u64), matching::IouMatrix>,
    pub(crate) eval: Option<AccumulatedEval>,
    pub(crate) stats: Option<Vec<f64>>,
    /// Which run `eval` and `stats` describe — see [`Stage`].
    stage: Stage,
    /// Open Images: the detections as constructed, while `coco_dt` holds their
    /// expansion — see [`evaluate`](Self::evaluate).
    unexpanded_dt: Option<Arc<COCO>>,
    /// Open Images: the ground truth as constructed, kept when `evaluate()`
    /// replaces `coco_gt` with its expansion. `confusion_matrix()` reads it,
    /// so the matrix is the same before and after `evaluate()`.
    unexpanded_gt: Option<Arc<COCO>>,
    /// Built by [`StreamingEval::finalize`]: the cells came from elsewhere and
    /// the datasets are empty — see [`needs_datasets`](Self::needs_datasets).
    streamed: bool,
    /// Evaluation mode (COCO, LVIS, or OpenImages).
    pub eval_mode: EvalMode,
    /// Open Images: category hierarchy for GT/DT expansion.
    pub hierarchy: Option<Hierarchy>,
}

/// [`COCO::fill_missing_areas`] on an evaluator's dataset, by `rule`, copying a
/// shared dataset only when there is an area to fill.
fn fill_areas(coco: &mut Arc<COCO>, rule: AreaRule) {
    let derived = coco.missing_areas(rule);
    if !derived.is_empty() {
        Arc::make_mut(coco).set_areas_at(derived);
    }
}

/// A large evaluation's working state is freed off the caller's thread, as a
/// large [`COCO`]'s annotations are: the IoU cache alone holds a vector per
/// detection row of every scored pair, and a Python caller would hold the GIL
/// while they are freed one by one.
impl Drop for COCOeval {
    fn drop(&mut self) {
        let full = self.eval_imgs.get().map_or(0, Vec::len);
        if self.cells.len() + full >= crate::coco::BACKGROUND_DROP {
            let state = (
                std::mem::take(&mut self.ious),
                std::mem::take(&mut self.cells),
                self.eval_inputs.take(),
                std::mem::take(&mut self.eval_imgs),
                std::mem::take(&mut self.default_eval_imgs),
            );
            crate::primitives::sim::drop_in_background(state);
        }
    }
}

impl COCOeval {
    /// The one struct literal behind all three public constructors. What they
    /// differ in is a parameter here; everything else is the same empty
    /// pre-`evaluate()` state, so a field added later is initialized once.
    ///
    /// LVIS replaces `coco_dt` here with its per-image-capped copy — see
    /// [`new_lvis`](Self::new_lvis) — so every constructor path, streaming
    /// batches included, applies the cap the way lvis-api's `LVISResults` does:
    /// [`LVIS_MAX_DETS_PER_IMAGE`](crate::coco::LVIS_MAX_DETS_PER_IMAGE), never
    /// `params.max_dets`, which `LVISEval` does not pass to `LVISResults`.
    /// A set [`COCO::cap_detections_per_image`] already capped is kept as is.
    fn with_mode(
        gt: GtSource,
        dt: dets::DtSource,
        params: Params,
        eval_mode: EvalMode,
        hierarchy: Option<Hierarchy>,
    ) -> Self {
        // A ground truth held as columns has the table a box, keypoint, or
        // mask evaluation reads, its areas filled, and lends its keypoints
        // and masks.
        // Anything else reads the records, so it takes the ones built for
        // its geometry and fills its table from the result.
        let gt = match gt {
            GtSource::Columns(columns) if dets::reads_columns(params.iou_type, eval_mode) => {
                dets::GtHandle::Columns(columns)
            }
            gt => {
                let mut coco_gt = match &gt {
                    GtSource::Records(coco) => Arc::clone(coco),
                    GtSource::Columns(columns) => {
                        Arc::clone(columns.evaluated_coco(params.iou_type))
                    }
                };
                // A missing area would read as 0 and put the object in `small`.
                fill_areas(&mut coco_gt, AreaRule::Instance);
                dets::GtHandle::records(coco_gt)
            }
        };
        // Columns are box results, every one with the area `load_res` gives
        // it: in COCO mode, nothing to cap or fill, and their table is the one
        // to read. LVIS changes box results in one way, its cap on an image's
        // detections, so columns with no image over the cap are read as they
        // are too. Anything else changes the records, so it takes them and
        // fills its table from the result.
        let as_columns = match (&dt, eval_mode) {
            (dets::DtSource::Columns(columns), EvalMode::Coco) => Some(columns),
            (dets::DtSource::Columns(columns), EvalMode::Lvis)
                if !columns.any_image_over(crate::coco::LVIS_MAX_DETS_PER_IMAGE) =>
            {
                Some(columns)
            }
            _ => None,
        };
        let dt = if let Some(columns) = as_columns {
            dets::DtHandle::Columns(Arc::clone(columns))
        } else {
            let mut coco_dt = match dt {
                dets::DtSource::Records(coco) => coco,
                dets::DtSource::Columns(columns) => Arc::clone(columns.coco()),
            };
            if eval_mode == EvalMode::Lvis && !coco_dt.is_per_image_capped() {
                if let Some(capped) = coco_dt.capped_copy(crate::coco::LVIS_MAX_DETS_PER_IMAGE) {
                    coco_dt = Arc::new(capped);
                }
            }
            fill_areas(&mut coco_dt, AreaRule::Result);
            dets::DtHandle::records(coco_dt)
        };
        COCOeval {
            gt,
            dt,
            params,
            eval_imgs: std::sync::OnceLock::new(),
            default_eval_imgs: std::sync::OnceLock::new(),
            cells: matching::Cells::default(),
            eval_inputs: None,
            ious: HashMap::new(),
            eval: None,
            stats: None,
            stage: Stage::New,
            unexpanded_dt: None,
            unexpanded_gt: None,
            streamed: false,
            eval_mode,
            hierarchy,
        }
    }

    /// Take out of this evaluator the inputs something else holds too,
    /// leaving empty ones in their place, for an evaluator about to be freed
    /// off the caller's thread: dropping what is returned lets go of the
    /// shared inputs here, and frees nothing the caller still holds.
    fn release_shared_inputs(&mut self) -> (Option<dets::GtHandle>, Option<dets::DtHandle>) {
        let empty = || Arc::new(COCO::from_dataset(crate::types::Dataset::default()));
        let gt = (self.gt.is_shared())
            .then(|| std::mem::replace(&mut self.gt, dets::GtHandle::records(empty())));
        let dt = (self.dt.is_shared())
            .then(|| std::mem::replace(&mut self.dt, dets::DtHandle::records(empty())));
        (gt, dt)
    }

    /// An evaluator in the state `evaluate()` leaves, from cells matched
    /// elsewhere: what [`StreamingEval::finalize`] returns. `coco_gt` carries
    /// what the summary surfaces read off it — category names — and no
    /// annotations, so the full per-image records cannot be rebuilt; the
    /// `eval_imgs` cache is seeded empty to say so, and `default_cells()`
    /// reads that same cache.
    fn from_cells(
        coco_gt: COCO,
        params: Params,
        eval_mode: EvalMode,
        cells: matching::Cells,
    ) -> Self {
        // Every pair `evaluate()` collects has a side, so the cells hold them all.
        let sparse_pairs = (0..cells.len()).map(|p| cells.ids(p)).collect();
        let inputs = evaluate::EvalInputs {
            params: params.clone(),
            sparse_pairs,
            // Read only by the rebuild, which the seeded cache makes unreachable.
            not_exhaustive: HashMap::new(),
        };
        let mut ev = Self::with_mode(
            GtSource::Records(Arc::new(coco_gt)),
            dets::DtSource::Records(Arc::new(COCO::from_dataset(
                crate::types::Dataset::default(),
            ))),
            params,
            eval_mode,
            None,
        );
        ev.cells = cells;
        ev.streamed = true;
        ev.eval_inputs = Some(inputs);
        ev.eval_imgs = std::sync::OnceLock::from(Vec::new());
        ev.advance_to(Stage::Evaluated);
        ev
    }

    /// Create a new COCOeval from ground truth and detection COCO objects.
    pub fn new(
        coco_gt: impl Into<Arc<COCO>>,
        coco_dt: impl Into<Arc<COCO>>,
        iou_type: IouType,
    ) -> Self {
        Self::with_mode(
            GtSource::Records(coco_gt.into()),
            dets::DtSource::Records(coco_dt.into()),
            EvalMode::Coco.default_params(iou_type),
            EvalMode::Coco,
            None,
        )
    }

    /// An evaluator over detections `load_res` kept as columns: the same
    /// evaluation as `COCOeval::new(coco_gt, columns.coco(), iou_type)`, with
    /// the records built only when something reads one: a geometry other
    /// than a box, `report()`, TIDE, the per-image records.
    ///
    /// Plumbing for the Python bindings' `load_res(array)`, not an API to
    /// build on — see [`DetectionColumns`](crate::DetectionColumns).
    #[doc(hidden)]
    pub fn new_columns(
        coco_gt: impl Into<Arc<COCO>>,
        columns: Arc<crate::DetectionColumns>,
        iou_type: IouType,
    ) -> Self {
        Self::with_mode(
            GtSource::Records(coco_gt.into()),
            dets::DtSource::Columns(columns),
            EvalMode::Coco.default_params(iou_type),
            EvalMode::Coco,
            None,
        )
    }

    /// The ground-truth dataset this evaluator reads. The evaluator never
    /// writes through it: an annotation without an `area` gets one in the
    /// evaluator's own copy ([`COCO::fill_missing_areas`]), and Open Images
    /// [`evaluate`](Self::evaluate) replaces it with an expanded copy.
    pub fn coco_gt(&self) -> &Arc<COCO> {
        self.gt.coco()
    }

    /// The detection dataset this evaluator reads — see [`coco_gt`](Self::coco_gt).
    /// Under LVIS, the per-image-capped copy [`new_lvis`](Self::new_lvis) made.
    pub fn coco_dt(&self) -> &Arc<COCO> {
        self.dt.coco()
    }

    /// What the matcher reads of the detections: their table, index, and id
    /// lookup. A geometry other than a box is still read off
    /// [`coco_dt`](Self::coco_dt).
    fn dets(&self) -> dets::Dets<'_> {
        self.dt.dets()
    }

    /// What the matcher reads of the ground truth — see [`dets`](Self::dets).
    fn gts(&self) -> dets::Gts<'_> {
        self.gt.gts()
    }

    /// Per-image evaluation results (sparse — indexed by image position).
    ///
    /// Empty until [`evaluate`](Self::evaluate) runs. Built on first access and
    /// cached: `evaluate()` itself keeps only the lean per-cell bits that
    /// `accumulate()` reads, about 20 bytes per detection, and these full
    /// records — every id, both sides of the match, about 460 bytes per
    /// detection — are materialized from the same inputs when something asks
    /// for them. They describe what `evaluate()` produced, whatever `params`
    /// has been set to since.
    ///
    /// Also empty for an evaluator [`StreamingEval::finalize`] built: it holds
    /// the lean cells and no dataset to rebuild the records from.
    pub fn eval_imgs(&self) -> &[Option<EvalImg>] {
        match &self.eval_inputs {
            None => &[],
            Some(inputs) => self.eval_imgs.get_or_init(|| {
                let every_range: Vec<usize> = (0..inputs.params.area_ranges.len()).collect();
                self.evaluate_pairs_full(inputs, &every_range)
            }),
        }
    }

    /// pycocotools' `evalImgs`, slot for slot: one entry per category, area
    /// range and image of the last [`evaluate`](Self::evaluate), nested in
    /// that order, so slot `(k * A + a) * I + i` is category `k` under area
    /// range `a` on image `i`. Categories and images are that run's ids,
    /// sorted and unique as `np.unique` leaves pycocotools'; with `use_cats`
    /// off there is one pooled category. A slot is `None` where the image has
    /// neither a ground truth nor a detection of the category.
    ///
    /// [`eval_imgs`](Self::eval_imgs) holds the same records without the
    /// empty slots, which is what to iterate: this layout is for code that
    /// reshapes the list to `(K, A, I)`, and on a dataset with many
    /// categories nearly all of it is `None`. Empty wherever `eval_imgs` is.
    pub fn eval_imgs_grid(&self) -> Vec<Option<&EvalImg>> {
        let Some(inputs) = self.eval_inputs.as_ref() else {
            return Vec::new();
        };
        // A finalized stream has no records to lay out; a run that matched
        // nothing has a grid of holes, as pycocotools' does.
        if self.streamed {
            return Vec::new();
        }
        let records = self.eval_imgs();
        let params = &inputs.params;
        let img_ids = sorted_unique(params.img_ids.clone());
        let cat_ids = if params.use_cats {
            sorted_unique(params.cat_ids.clone())
        } else {
            vec![POOLED_CAT]
        };
        let slots = |ids: &[u64]| -> HashMap<u64, usize> {
            ids.iter().enumerate().map(|(i, &id)| (id, i)).collect()
        };
        let (img_slot, cat_slot) = (slots(&img_ids), slots(&cat_ids));
        let (a, i) = (params.area_ranges.len(), img_ids.len());
        let mut grid = vec![None; cat_ids.len() * a * i];
        for (pair, (img_id, cat_id)) in inputs.sparse_pairs.iter().enumerate() {
            let (Some(&img), Some(&k)) = (img_slot.get(img_id), cat_slot.get(cat_id)) else {
                continue;
            };
            for area in 0..a {
                grid[(k * a + area) * i + img] =
                    records.get(pair * a + area).and_then(Option::as_ref);
            }
        }
        grid
    }

    /// The check of every method that reads the datasets: an evaluator
    /// [`StreamingEval::finalize`] built has none. `evaluate()` there would
    /// match two empty datasets and replace the streamed run with nothing,
    /// and an analysis that rebuilds per-image records would answer over no
    /// cells.
    pub(in crate::detection) fn needs_datasets(&self, method: &str) -> crate::error::Result<()> {
        if self.streamed {
            return Err(Error::InvalidState(format!(
                "{method} reads the datasets, and the evaluator StreamingEval's finalize() \
                 returns holds match results only; build a COCOeval for it"
            )));
        }
        Ok(())
    }

    /// What a copy of this evaluator needs to repeat the current run, or
    /// `None` for an evaluator [`StreamingEval::finalize`] built, which has no
    /// datasets to repeat it on.
    ///
    /// Only the current run is described: an accumulation or summary that a
    /// later `evaluate()` retired is left out.
    pub fn replay(&self) -> Option<Replay> {
        if self.streamed {
            return None;
        }
        let evaluated = self
            .eval_inputs
            .as_ref()
            .filter(|_| self.stage >= Stage::Evaluated)
            .map(|inputs| inputs.params.clone());
        let accumulated = self
            .eval
            .as_ref()
            .filter(|_| self.stage >= Stage::Accumulated)
            .map(|eval| eval.params.clone());
        Some(Replay {
            coco_gt: Arc::clone(self.unexpanded_gt.as_ref().unwrap_or(self.coco_gt())),
            coco_dt: Arc::clone(self.unexpanded_dt.as_ref().unwrap_or(self.coco_dt())),
            evaluated,
            accumulated,
            summarized: self.stage == Stage::Summarized && self.stats.is_some(),
        })
    }

    /// Whether [`evaluate`](Self::evaluate) has run.
    pub fn evaluated(&self) -> bool {
        self.eval_inputs.is_some()
    }

    /// The row IoU threshold `thr` occupies in the cells `evaluate()` matched,
    /// or `None` if `evaluate()` never matched at it (or has not run).
    ///
    /// The only lookup from a threshold to a matched row. The cells hold one
    /// row per threshold of the grid `evaluate()` saw; `params.iou_thrs` may
    /// have been reordered or grown since, so a threshold's position there is
    /// not its row. `accumulate()` and every per-threshold analysis resolve by
    /// value through here. [`Params::iou_thr_idx`](crate::Params::iou_thr_idx)
    /// owns the matching tolerance.
    pub(in crate::detection) fn evaluated_iou_row(&self, thr: f64) -> Option<usize> {
        self.eval_inputs.as_ref()?.params.iou_thr_idx(thr)
    }

    /// For the analyses that take an approximate threshold (TIDE, per-image
    /// diagnostics): snap `thr` to the nearest entry of `params.iou_thrs`, and
    /// return that grid value with its [`evaluated_iou_row`](Self::evaluated_iou_row).
    ///
    /// # Errors
    ///
    /// When `params.iou_thrs` is empty, or the snapped threshold was not in the
    /// grid `evaluate()` matched on.
    pub(in crate::detection) fn snapped_iou_row(
        &self,
        thr: f64,
    ) -> crate::error::Result<(f64, usize)> {
        let snapped = *self
            .params
            .iou_thrs
            .get(self.params.nearest_iou_thr_idx(thr))
            .ok_or_else(|| Error::InvalidInput("params.iou_thrs is empty".into()))?;
        let row = self
            .evaluated_iou_row(snapped)
            .ok_or_else(|| not_evaluated_at(snapped))?;
        Ok((snapped, row))
    }

    /// The last `accumulate()`'s output, when it is the current run's: when
    /// the last `evaluate()` came before it and `params` are as it recorded
    /// them. Otherwise an [`Error::InvalidState`] for `method` naming the
    /// steps to run.
    ///
    /// With [`current_summary`](Self::current_summary), the one check hotcoco's
    /// own readers of `eval` and `stats` make — [`f_scores`](Self::f_scores)
    /// here; [`report`](Self::report), [`results`](Self::results),
    /// [`get_results`](Self::get_results), and
    /// [`print_results_lines`](Self::print_results_lines) there. The last two
    /// share lvis-api's names but not its answer for a retired run, which is
    /// the last summary whatever ran since. The pycocotools surfaces,
    /// [`stats`](Self::stats), [`accumulated`](Self::accumulated), and
    /// [`summarize`](Self::summarize), skip the check and keep pycocotools'
    /// answer, whatever a step last left behind.
    //
    // Whether the drop-in surfaces should refuse a retired run too, and whether
    // `get_results()`/`print_results()` should go back to lvis-api's answer, is
    // open: `tests/test_run_state.py` pins pycocotools keeping a stale `E.stats`.
    pub(in crate::detection) fn current_accumulation(
        &self,
        method: &str,
    ) -> crate::error::Result<&AccumulatedEval> {
        self.accumulation_at(Stage::Accumulated, Some(method))
    }

    /// The current run's summary, with the accumulation it summarizes — see
    /// [`current_accumulation`](Self::current_accumulation).
    pub(in crate::detection) fn current_summary(
        &self,
        method: &str,
    ) -> crate::error::Result<(&AccumulatedEval, &[f64])> {
        self.summary_at(Some(method))
    }

    /// What `params` asks [`accumulate`](Self::accumulate) for that the last
    /// [`evaluate`](Self::evaluate) never matched, one entry per field:
    /// IoU thresholds, area ranges, category or image ids it did not run, a
    /// `use_cats` switched since, a detection cap above the one it cut at.
    /// Empty when the two agree, and before `evaluate()`.
    ///
    /// `accumulate()` resolves each axis by value, so these slots are not
    /// misread: they keep the `-1.0` "not computed" fill and drop out of every
    /// mean, and a larger cap reads the detections the old cap kept. That is
    /// quiet in the numbers, which is why a caller passes this on as a warning.
    pub fn unevaluated_params(&self) -> Vec<String> {
        let Some(inputs) = self.eval_inputs.as_ref() else {
            return Vec::new();
        };
        let (now, then) = (&self.params, &inputs.params);
        let mut out = Vec::new();
        let mut note = |field: &str, missing: Vec<String>| {
            if !missing.is_empty() {
                out.push(format!("{field} {}", missing.join(", ")));
            }
        };
        note(
            "iou_thrs",
            now.iou_thrs
                .iter()
                .filter(|&&thr| then.iou_thr_idx(thr).is_none())
                .map(f64::to_string)
                .collect(),
        );
        note(
            "area_ranges",
            now.area_ranges
                .iter()
                .filter(|ar| {
                    !then
                        .area_ranges
                        .iter()
                        .any(|old| old.range.map(f64::to_bits) == ar.range.map(f64::to_bits))
                })
                .map(|ar| format!("[{}, {}]", ar.range[0], ar.range[1]))
                .collect(),
        );
        if now.use_cats != then.use_cats {
            note("use_cats", vec![now.use_cats.to_string()]);
        } else if now.use_cats {
            note("cat_ids", ids_not_in(&now.cat_ids, &then.cat_ids));
        }
        note("img_ids", ids_not_in(&now.img_ids, &then.img_ids));
        if now.max_det() > then.max_det() {
            note(
                "max_dets",
                vec![format!(
                    "{} (evaluate() kept {} per image)",
                    now.max_det(),
                    then.max_det()
                )],
            );
        }
        out
    }

    /// `Ok` when [`f_scores`](Self::f_scores) answers: the last `accumulate()`
    /// came after the last `evaluate()`, with `params` unchanged since.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] naming the steps to run, and what retired the
    /// accumulation on hand — the reason `f_scores()` returns an empty map,
    /// for a caller to pass on.
    pub fn check_accumulated(&self) -> crate::error::Result<()> {
        self.accumulation_at(Stage::Accumulated, None).map(drop)
    }

    /// `Ok` when [`get_results`](Self::get_results) and
    /// [`report`](Self::report) answer: [`check_accumulated`](Self::check_accumulated),
    /// and a `summarize()` after the last `accumulate()`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] naming the steps to run — the reason
    /// `get_results()` returns an empty map, for a caller to pass on.
    pub fn check_summarized(&self) -> crate::error::Result<()> {
        self.summary_at(None).map(drop)
    }

    /// The summary and its accumulation; `method`, when given, names the
    /// caller in the error.
    fn summary_at(&self, method: Option<&str>) -> crate::error::Result<(&AccumulatedEval, &[f64])> {
        let eval = self.accumulation_at(Stage::Summarized, method)?;
        let stats = self
            .stats
            .as_deref()
            .ok_or_else(|| self.missing_steps(Stage::Summarized, method))?;
        Ok((eval, stats))
    }

    /// The accumulation, once the current run has reached `stage` with
    /// `params` unchanged since `accumulate()`.
    fn accumulation_at(
        &self,
        stage: Stage,
        method: Option<&str>,
    ) -> crate::error::Result<&AccumulatedEval> {
        let eval = match &self.eval {
            Some(eval) if self.stage >= stage => eval,
            _ => return Err(self.missing_steps(stage, method)),
        };
        if let Some(field) = streaming::params_mismatch(&eval.params, &self.params) {
            let before = method.map(|m| format!(" before {m}")).unwrap_or_default();
            return Err(Error::InvalidState(format!(
                "params.{field} changed after accumulate(), so call {} again{before}",
                Stage::New.steps_to(stage)
            )));
        }
        // Every reader behind this gate indexes the area and max-detection
        // axes, and an empty axis has no slot: `summarize()` prints its row of
        // `-1.0` without one, and these would index past the end.
        for (len, field) in [(eval.shape.a, "area_ranges"), (eval.shape.m, "max_dets")] {
            if len == 0 {
                return Err(Error::InvalidInput(format!(
                    "params.{field} is empty, so the accumulation has nothing to read"
                )));
            }
        }
        Ok(eval)
    }

    /// The error naming the steps that take the current run to `stage`, and,
    /// when the output it would read is on hand from a retired run, what
    /// retired it. Ends `before {method}`, or `first` with no method.
    fn missing_steps(&self, stage: Stage, method: Option<&str>) -> Error {
        let steps = self.stage.steps_to(stage);
        let retired_by = match self.stage {
            Stage::Evaluated if self.eval.is_some() => {
                "evaluate() has run since the last accumulate(), so "
            }
            Stage::Accumulated if self.stats.is_some() => {
                "accumulate() has run since the last summarize(), so "
            }
            _ => "",
        };
        let when = method.map_or_else(|| "first".to_string(), |m| format!("before {m}"));
        Error::InvalidState(format!("{retired_by}call {steps} {when}"))
    }

    /// Move the run to `to`, the stage a step just completed, when it had
    /// reached the stage before: accumulating nothing evaluated, or summarizing
    /// a retired accumulation, does not bring a run forward.
    fn advance_to(&mut self, to: Stage) {
        let needs = match to {
            Stage::New | Stage::Evaluated => Stage::New,
            Stage::Accumulated => Stage::Evaluated,
            Stage::Summarized => Stage::Accumulated,
        };
        if self.stage >= needs {
            self.stage = to;
        }
    }

    /// Accumulated precision/recall curves (set after `accumulate()`).
    ///
    /// pycocotools' `E.eval`, kept when a later `evaluate()` starts a new run.
    //
    // The pyo3 binding caches the dict built from this value and invalidates
    // it in `evaluate()`/`accumulate()`/`run()`. A new mutation path that
    // replaces `self.eval` must also invalidate that cache.
    pub fn accumulated(&self) -> Option<&AccumulatedEval> {
        self.eval.as_ref()
    }

    /// Summary statistics (set after `summarize()`).
    ///
    /// pycocotools' `E.stats`, kept when a later step starts over;
    /// [`report`](Self::report) refuses a summary the current run has retired.
    pub fn stats(&self) -> Option<&[f64]> {
        self.stats.as_deref()
    }

    /// Cached similarity matrix for one (image, category) cell, if `evaluate()`
    /// computed one.
    ///
    /// # Deliberately one cell at a time
    ///
    /// `self.ious` is a **whole-dataset** similarity cache. Exposing it as one
    /// would foreclose the memory lever the tracking family depends on: HOTA's
    /// second pass must be free to *recompute* similarity rather than retain it,
    /// because at MOT20 scale retention costs hundreds of megabytes per sequence
    /// per thread.
    ///
    /// So this accessor hands out one cell, never the map. The detection driver may
    /// cache as much as it likes; no analysis, `metrics`, or `primitives` code may
    /// learn that a whole-dataset cache exists. **Keep this driver-private** — it
    /// must not gain a `pub` variant, and it must not return `&HashMap<..>`.
    /// `pub(in crate::detection)`, not `pub(super)`: the visibility is the
    /// enforcement. `tests/integration/architecture.rs` separately bans direct `.ious` access
    /// outside this module. [`iou_matrices`](Self::iou_matrices) copies cells out
    /// at the driver's boundary for pycocotools' `ious`; nothing in the crate
    /// reads it.
    pub(in crate::detection) fn cell_ious(
        &self,
        img_id: u64,
        cat_id: u64,
    ) -> Option<&matching::IouMatrix> {
        self.ious.get(&(img_id, cat_id))
    }

    /// pycocotools' `ious`, cell for cell: for every image and category the
    /// last [`evaluate`](Self::evaluate) ran over — its image ids and, with
    /// `use_cats`, its category ids, each sorted and unique as `np.unique`
    /// leaves pycocotools' — the cell's similarity matrix, or `None` where
    /// either side is empty (pycocotools' `[]`). Rows are the cell's detections
    /// in the order `evaluate()` ranked them, cut at [`Params::max_det`]
    /// (pycocotools' `maxDets[-1]`; the same on a sorted list); columns are its
    /// ground truths in annotation order. With `use_cats` off there is one
    /// pooled cell per image, keyed by [`POOLED_CAT`]. Empty before
    /// `evaluate()` and on the evaluator [`StreamingEval::finalize`] returns,
    /// which keeps no IoUs, and fixed at that call as pycocotools' attribute is: it
    /// reads the params that run resolved, so caps or category settings edited
    /// afterwards for `accumulate()` do not move it. Built from the driver's
    /// cache on every call.
    ///
    /// One known divergence: pycocotools' `computeOks` ignores `useCats`, so
    /// for keypoints with it off pycocotools lists `[]` in every cell where
    /// this returns the pooled OKS matrix.
    pub fn iou_matrices(&self) -> Vec<((u64, u64), Option<IouMatrix>)> {
        let Some(params) = self.eval_inputs.as_ref().map(|inputs| &inputs.params) else {
            return Vec::new();
        };
        // A key per cell with no matrix in it would read as "nothing
        // overlapped", where the truth is "nothing was kept", as in
        // `eval_imgs_grid`.
        if self.streamed {
            return Vec::new();
        }
        let img_ids = sorted_unique(params.img_ids.clone());
        let cat_ids = if params.use_cats {
            sorted_unique(params.cat_ids.clone())
        } else {
            vec![POOLED_CAT]
        };
        let cap = params.max_det();
        let lvis = self.eval_mode == EvalMode::Lvis;
        let in_rank_order = |img_id: u64, cat_id: u64, matrix: &IouMatrix| {
            let dets = self.dets();
            let dt_ids = Self::get_anns_static(dets.index(), params, img_id, cat_id);
            let scores: Vec<f64> = if lvis {
                dt_ids
                    .iter()
                    .filter_map(|&id| {
                        let dt = dets.get(id)?;
                        matching::lvis_area_admitted(dt.area).then_some(dt.score)
                    })
                    .collect()
            } else {
                dt_ids
                    .iter()
                    .map(|&id| dets.get(id).map_or(0.0, |dt| dt.score))
                    .collect()
            };
            let mut order = score_order(&scores);
            order.truncate(cap);
            if order.is_empty() {
                return None;
            }
            let mut values = Vec::with_capacity(order.len() * matrix.cols());
            for &di in &order {
                values.extend_from_slice(matrix.row(di).unwrap_or(&[]));
            }
            Some(IouMatrix::new(values, matrix.cols()))
        };
        img_ids
            .iter()
            .flat_map(|&img_id| cat_ids.iter().map(move |&cat_id| (img_id, cat_id)))
            .map(|key| {
                let matrix = self
                    .ious
                    .get(&key)
                    .and_then(|m| in_rank_order(key.0, key.1, m));
                (key, matrix)
            })
            .collect()
    }

    /// The evaluated cells every whole-dataset analysis reads: `area = "all"` at
    /// the default per-image detection cap.
    ///
    /// TIDE, calibration and per-image diagnostics all want exactly this subset
    /// of `eval_imgs`. The `max_det` leg is inert today — `evaluate()` stamps one
    /// cap on every cell, taken from [`Params::max_det`](crate::Params::max_det)
    /// — but it is what keeps a future second cap per cell from making these
    /// analyses double-count every detection.
    ///
    /// Both legs come from the params `evaluate()` resolved, as the cells do:
    /// `max_dets` or `area_ranges` edited since describe the next run, and an
    /// analysis of this one must not come back empty for them.
    pub(in crate::detection) fn default_cells(&self) -> impl Iterator<Item = &EvalImg> {
        // The full set if something already built it; otherwise only the
        // `"all"` range, which is all these analyses read.
        // A run with no area range matched nothing in any: no cells.
        let inputs = self
            .eval_inputs
            .as_ref()
            .filter(|inputs| !inputs.params.area_ranges.is_empty());
        let cells: &[Option<EvalImg>] = match (inputs, self.eval_imgs.get()) {
            (None, _) => &[],
            (Some(_), Some(all)) => all,
            (Some(inputs), None) => self
                .default_eval_imgs
                .get_or_init(|| self.evaluate_pairs_full(inputs, &[inputs.params.all_area_idx()])),
        };
        let scope = inputs.map(|i| (i.params.all_area_range(), i.params.max_det()));
        cells.iter().flatten().filter(move |e| {
            scope.is_some_and(|(area_rng, max_det)| e.area_rng == area_rng && e.max_det == max_det)
        })
    }

    /// The image and category ids this evaluation covers, without mutating anything.
    ///
    /// User-set `params` filters win; otherwise the ids come from `COCO`'s
    /// unfiltered getters, which return them sorted — the order the whole
    /// evaluation is keyed on. Borrowed when `params` already holds them, so the
    /// common path allocates nothing.
    ///
    /// **Non-mutating** on purpose, because its two callers differ: `evaluate()`
    /// writes the answer back into `params`, while `confusion_matrix()` is a
    /// `&self` method that must cover the same ids without a prior `evaluate()`
    /// and without touching state.
    pub(in crate::detection) fn resolved_ids(&self) -> (Cow<'_, [u64]>, Cow<'_, [u64]>) {
        let img_ids = if self.params.img_ids.is_empty() {
            Cow::Owned(self.gt.img_ids())
        } else {
            Cow::Borrowed(self.params.img_ids.as_slice())
        };
        let cat_ids = if self.params.cat_ids.is_empty() {
            Cow::Owned(self.gt.cat_ids())
        } else {
            Cow::Borrowed(self.params.cat_ids.as_slice())
        };
        (img_ids, cat_ids)
    }

    /// Create a new COCOeval configured for LVIS federated evaluation.
    ///
    /// LVIS uses federated annotation — each image is only exhaustively labeled
    /// for a subset of categories. This constructor sets `max_dets=300` and
    /// enables federated filtering so unmatched detections on unlabeled or
    /// unchecked categories are not penalized as false positives.
    ///
    /// # LVIS replaces `coco_dt`
    ///
    /// The 300 cap applies per image across every category, not per
    /// `(image, category)` cell: the evaluator holds the detections you pass
    /// capped to each image's 300 highest-scoring, as lvis-api's
    /// `LVISResults` does at load time, and [`coco_dt`](Self::coco_dt) returns
    /// that capped copy. Your own handle is untouched. The cap is always 300,
    /// lvis-api's `LVISResults` default, whatever `params.max_dets` says:
    /// `LVISEval` wraps raw results without passing its own `max_dets`, so the
    /// two are separate there too, and `params.max_dets` only sets the per-cell
    /// cap.
    ///
    /// Detections that [`COCO::cap_detections_per_image`] already capped —
    /// at any value, or `None` for none — are used as is, the way lvis-api's
    /// `LVISEval` takes an `LVISResults` unchanged. That is how to evaluate
    /// under a cap other than 300.
    ///
    /// Behavior controlled by per-image GT fields:
    /// - `neg_category_ids`: categories confirmed absent → unmatched DTs count as FP.
    /// - `not_exhaustive_category_ids`: categories not fully checked → unmatched DTs ignored.
    ///
    /// Produces 13 metrics: AP, AP50, AP75, APs, APm, APl, APr (rare), APc (common),
    /// APf (frequent), AR@300, ARs@300, ARm@300, ARl@300.
    pub fn new_lvis(
        coco_gt: impl Into<Arc<COCO>>,
        coco_dt: impl Into<Arc<COCO>>,
        iou_type: IouType,
    ) -> Self {
        Self::with_mode(
            GtSource::Records(coco_gt.into()),
            dets::DtSource::Records(coco_dt.into()),
            EvalMode::Lvis.default_params(iou_type),
            EvalMode::Lvis,
            None,
        )
    }

    /// Run the full evaluation pipeline in one call: `evaluate` → `accumulate` → `summarize`.
    ///
    /// Equivalent to calling the three methods in sequence. Primarily used with LVIS
    /// pipelines such as Detectron2 and MMDetection that expect a single `run()` entry point.
    ///
    /// # Errors
    ///
    /// [`evaluate`](Self::evaluate)'s: nothing runs then.
    pub fn run(&mut self) -> crate::error::Result<()> {
        self.evaluate()?;
        self.accumulate();
        self.summarize();
        Ok(())
    }

    /// Create a new COCOeval configured for Open Images detection evaluation.
    ///
    /// OID uses a single IoU threshold (0.5), one area range ("all"), and
    /// `max_dets=100`. If a [`Hierarchy`] is provided, GT annotations are expanded
    /// up the hierarchy during `evaluate()`. Set `params.expand_dt = true` to
    /// also expand detections.
    pub fn new_oid(
        coco_gt: impl Into<Arc<COCO>>,
        coco_dt: impl Into<Arc<COCO>>,
        hierarchy: Option<Hierarchy>,
    ) -> Self {
        Self::with_mode(
            GtSource::Records(coco_gt.into()),
            dets::DtSource::Records(coco_dt.into()),
            EvalMode::OpenImages.default_params(IouType::Bbox),
            EvalMode::OpenImages,
            hierarchy,
        )
    }
}
