//! Perception evaluation in pure Rust.
//!
//! Detection — bbox, segmentation, keypoints, and oriented boxes across the
//! COCO, LVIS, and Open Images protocols — panoptic and semantic segmentation,
//! and multi-object tracking, on a layered engine that the metric families
//! share.
//!
//! ```no_run
//! use hotcoco::{COCO, COCOeval, params::IouType};
//! # fn main() -> hotcoco::error::Result<()> {
//! let gt = COCO::new(std::path::Path::new("instances_val2017.json"))?;
//! let dt = gt.load_res(std::path::Path::new("detections.json"))?;
//!
//! let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
//! ev.run()?;                      // evaluate -> accumulate -> summarize
//! let report = ev.report()?;      // metrics, per-class, curves, provenance
//! # Ok(())
//! # }
//! ```
//!
//! # How the crate is laid out
//!
//! | Module | What lives there |
//! |---|---|
//! | [`types`] | The COCO schema — `Dataset`, `Image`, `Annotation`, `Category`, `Rle`. |
//! | [`coco`] | The dataset object: load, index, query, filter, merge, split, sample. |
//! | [`predictions`] | A model's detections, loaded without the ground truth. |
//! | [`data`] | The native data model: masks, classes, and the columns an evaluator reads. Preview. |
//! | [`mask`], [`geometry`] | RLE codec and rotated-rect mechanics. |
//! | [`primitives`] | Matching kernels — similarity, greedy assignment, LSAP. |
//! | [`metrics`] | Metric functions over flat arrays — AP, calibration, confusion, bootstrap. |
//! | [`report`] | [`EvalReport`] — the shape every metric family reports in. |
//! | [`detection`] | The detection metric family: AP/AR, LVIS, Open Images, TIDE. |
//! | [`panoptic`] | The panoptic metric family: PQ, SQ, RQ against panopticapi. |
//! | [`semantic`] | The semantic segmentation family: mIoU, fwIoU, mAcc, aAcc against mmsegmentation. |
//! | [`tracking`] | The tracking metric family: HOTA, CLEAR, Identity against TrackEval (MOT15–20, MOTS). |
//! | [`io`] | Sequence and dataset loaders (`load_mot`, `load_mots`, and prediction counterparts). |
//! | [`quality`] | Dataset introspection: health checks and statistics. |
//! | [`convert`] | YOLO, Pascal VOC, CVAT, DOTA, and Open Images conversion. |
//!
//! # The functional layer
//!
//! [`primitives`] and [`metrics`] are free functions over flat arrays — no
//! evaluator required, the way `sklearn.metrics` and `torchmetrics.functional`
//! work:
//!
//! ```
//! use hotcoco::metrics::counts::average_precision;
//!
//! let ap = average_precision(&[0.9, 0.8, 0.3], &[true, false, true], None, 3, &[0.0, 0.5, 1.0]);
//! ```
//!
//! The two split by what a function *produces*: [`primitives`] produces matches,
//! [`metrics`] produces numbers from matches (see [`metrics`] for the full
//! split). Between them they hold *the* implementation of every similarity,
//! matching and accumulation rule in the crate — exactly one of each, with
//! `tests/integration/architecture.rs` failing the build if a second appears. That is what
//! makes them the place for an auditor to look.
//!
//! [`COCOeval`] is the stateful driver on top — it owns the pycocotools-compatible
//! `evaluate`/`accumulate`/`summarize` lifecycle, and its analysis methods are
//! adapters that marshal `eval_imgs` into arrays and call the functions above.
//!
//! # Coming from 0.x
//!
//! 1.0 renamed several module paths (`eval` → [`detection`] and friends) with no
//! aliases; the crate-root re-exports resolve unchanged. The rename table is in
//! the [migration guide](https://derekallman.github.io/hotcoco/getting-started/migration/).

mod ann_index;
pub mod coco;
pub mod convert;
pub mod data;
pub mod detection;
pub mod error;
pub mod geometry;
pub mod io;
mod json;
pub mod mask;
pub mod metrics;
pub mod panoptic;
pub mod params;
pub mod predictions;
pub mod primitives;
pub mod quality;
pub mod report;
pub mod semantic;
mod table;
pub mod tracking;
pub mod types;

/// How many parallel runs each thread draws when work is cut into runs: a
/// few, so a thread that draws the heavy items (polygon-dense records, busy
/// image-category pairs) does not hold everyone else, and few enough that
/// per-run setup stays noise.
pub(crate) const RUNS_PER_THREAD: usize = 4;

pub use coco::{AnnotationColumns, COCO, DetectionColumns, GroundTruthColumns, ResultsFile};
pub use convert::{
    ConvertError, CvatImportStats, CvatStats, DotaStats, OidStats, VocStats, YoloStats,
};
pub use detection::{
    AccumulatedEval, AnnotationIndex, COCOeval, CalibrationResult, CategoryDelta, CompareOpts,
    ComparisonResult, ConfusionMatrix, DetectionEval, DtStatus, ErrorProfile, EvalImg, EvalMode,
    EvalParams, EvalResults, EvalShape, FreqGroup, GtStatus, ImageDiagnostics, ImageSummary,
    IouMatrix, LabelError, LabelErrorType, MetricDef, POOLED_CAT, Replay, SliceResult,
    SlicedResults, StreamingEval, TideErrors, compare,
};
#[doc(hidden)]
pub use detection::{
    CompareHtmlExtras, ComparePrCurve, CropAnnotationStatuses, FilteredCropSummaries,
    compare_html_extras,
};
pub use error::Error;
// Re-exported at the root because it is the shape of `EvalImg`'s per-threshold
// fields — a consumer holding an `EvalImg` needs the type nameable.
pub use primitives::greedy::ThreshMatrix;

pub use detection::hierarchy::Hierarchy;
// Re-exported from where they are defined, not through `detection`. Both are
// family-agnostic — any family that resamples gets a `BootstrapCI`, any family
// that bins confidences gets a `CalibrationBin` — so routing the crate-root path
// through the detection driver would make the next family import a detection path
// for a type detection does not own.
pub use metrics::bootstrap::BootstrapCI;
pub use metrics::calibration::CalibrationBin;
pub use panoptic::{PanopticDataset, PanopticEval, PanopticResult, PanopticResults};
pub use params::{AreaRange, IouType, Params};
pub use predictions::{BoxDetections, BoxFormat, Predictions};
pub use quality::{
    CategoryStats, DatasetStats, DatasetSummary, Finding, HealthReport, Layer, SummaryStats,
};
pub use report::{EvalReport, Provenance};
pub use semantic::{SemanticEval, SemanticResults};
pub use tracking::{Benchmark, TrackingEval, TrackingResult};
pub use types::{Annotation, Category, Dataset, Extra, Image, PolygonText, Rle, Segmentation};
