//! The panoptic metric family: PQ, SQ, and RQ.
//!
//! [`PanopticEval`] is the driver — a port of panopticapi's `pq_compute`,
//! checked against it on COCO val2017 (`scripts/parity_panoptic.py`) and on
//! synthetic label maps in CI (`tests/test_parity_panoptic.py`). It owns the
//! control flow only: pairing ground truth with predictions by image,
//! turning each image into two label maps, and summing counts per category.
//! The matching rules are [`crate::primitives::panoptic`]'s, the formulas
//! [`crate::metrics::panoptic`]'s.
//!
//! ```no_run
//! use std::path::Path;
//! use hotcoco::panoptic::{PanopticDataset, PanopticEval};
//! # fn main() -> hotcoco::error::Result<()> {
//! let gt = PanopticDataset::from_file(Path::new("panoptic_val2017.json"))?;
//! let pred = PanopticDataset::from_file(Path::new("predictions.json"))?;
//! let mut ev = PanopticEval::new(gt, pred);
//! ev.run()?;
//! ev.summarize();                      // the panopticapi table
//! let pq = ev.result().expect("ran").all.scores.pq;
//! # Ok(())
//! # }
//! ```
//!
//! # Three ways in
//!
//! The COCO panoptic format is a JSON file plus a folder of PNG files, one per
//! image, where each pixel's color encodes a segment id —
//! [`PanopticDataset::from_file`] reads that. The second way needs no PNG
//! files: a detection-style [`Dataset`](crate::types::Dataset) whose
//! annotations carry masks, one annotation per segment, through
//! [`PanopticDataset::from_dataset`]. The third needs no dataset: a loop makes
//! its evaluator with [`PanopticEval::with_categories`] and gives it each
//! image's label maps with [`PanopticEval::update_images`]. All become the same
//! label maps, so they score identically on the same pixels.
//!
//! # What the reference does with bad input, and what this does
//!
//! panopticapi raises on a prediction segment that is in the JSON but not
//! the PNG, on a PNG id missing from the JSON, on an unknown prediction
//! category, and on a ground-truth image with no prediction. Those are
//! errors here too, reported from [`PanopticEval::run`] with the image id.
//! Where the reference would divide by zero — a things or stuff split with
//! no evaluable category — this reports the `-1.0` "not computed" sentinel
//! instead, with `n == 0` saying why.

mod dataset;
mod images;
mod raster;

pub use self::dataset::{PanopticAnnotation, PanopticDataset, SegmentInfo};
pub use self::images::ImageUpdate;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rayon::prelude::*;

use crate::id_names::IdNames;
use crate::primitives::sim::ForkSafe;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::metrics::panoptic::{PqCounts, PqScores, pq_average};
use crate::metrics::semantic::{PixelConfusion, SemanticScores};
use crate::primitives::panoptic::{
    Overlaps, Segment, SegmentMatches, VOID, dict_order, match_segments,
};
use crate::report::{EvalReport, Provenance};
use crate::types::{Category, Segmentation, placeholder_cat_name};

use self::raster::LabelMap;

/// The headline metrics, in the order [`PanopticResult::stats`] reports them:
/// PQ, SQ, RQ over all categories, then over things, then over stuff.
pub const METRIC_NAMES: [&str; 9] = [
    "PQ", "SQ", "RQ", "PQ_th", "SQ_th", "RQ_th", "PQ_st", "SQ_st", "RQ_st",
];

/// PQ, SQ, RQ averaged over a set of categories, and how many were averaged.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PqSplit {
    /// The three means — the sentinel when `n == 0`. Flattened in JSON, so a
    /// split reads `{"pq", "sq", "rq", "n"}` as panopticapi writes it.
    #[serde(flatten)]
    pub scores: PqScores,
    /// Categories with at least one segment on either side.
    pub n: usize,
}

/// What a run produced: counts per category and the three averages.
///
/// `#[non_exhaustive]`: a breakdown added later must not be a breaking change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PanopticResult {
    /// Counts for every ground-truth category, by id. A category nothing
    /// was seen for holds zeros and is left out of the averages.
    pub per_category: BTreeMap<u64, PqCounts>,
    /// Every category.
    pub all: PqSplit,
    /// Categories with `isthing: true`.
    pub things: PqSplit,
    /// Categories with `isthing: false`.
    pub stuff: PqSplit,
    /// Images evaluated: one per ground-truth annotation.
    pub n_images: usize,
    /// The same pixels read as semantic segmentation: every segment painted
    /// with its category, crowd included, and the two label maps compared
    /// pixel by pixel. Row and column `i` are the `i`th key of
    /// `per_category`; the matrix has the unlabeled-prediction column, where a
    /// predicted void lands, so a void prediction is a miss for the
    /// ground-truth class and a false positive for none. Ground-truth void is
    /// ignored, as are PNG ids with no `segments_info` entry and a
    /// ground-truth segment whose `category_id` is not in `categories`
    /// (which PQ matches but never reports, as panopticapi does).
    /// [`semantic`](Self::semantic) reads mIoU off it.
    pub pixels: PixelConfusion,
}

/// One image's matching outcome, by segment id: the image and its
/// [`MatchIds`]. Detection's `evalImgs` is the counterpart. Provisional,
/// like the matcher.
///
/// `#[non_exhaustive]`: an output record that callers read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ImageMatches {
    pub image_id: u64,
    #[serde(flatten)]
    pub matches: MatchIds,
}

/// What [`match_image`] decided, with the indices it returns turned into the
/// `id` of each [`SegmentInfo`] — the lists `primitives.match_segments`
/// returns, and the payload of [`ImageMatches`].
///
/// Every non-crowd ground-truth segment is in `matched` or `missed`; every
/// predicted segment is in `matched`, `false_positives`, or `ignored`. A
/// segment can be in `matched` twice when a stated area below a segment's
/// pixels, or the void id 0 listed as a ground truth, lets it match two, as
/// panopticapi counts it. Crowd
/// segments appear nowhere, since PQ never scores one, and neither does an
/// entry a later one with the same id overwrites, as panopticapi's dict over
/// `segments_info` overwrites it. Ids are what the input
/// states — the PNG color in the COCO panoptic format, the annotation id for
/// a dataset built by [`PanopticDataset::from_dataset`], where ids the
/// annotations repeat are repeated here too.
///
/// `#[non_exhaustive]`: an output record that callers read; build one with
/// [`from_indices`](Self::from_indices).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MatchIds {
    /// `(gt id, pred id, iou)` for every matched pair, in the order their
    /// IoUs are summed: by the ground truth's label in the map, which is its
    /// id in the COCO panoptic format and its position among the image's
    /// annotations for a dataset built by [`PanopticDataset::from_dataset`].
    pub matched: Vec<(u64, u64, f64)>,
    /// Ground-truth segments nothing matched, in `segments_info` order.
    pub missed: Vec<u64>,
    /// Predicted segments that matched nothing and count against the model,
    /// in `segments_info` order.
    pub false_positives: Vec<u64>,
    /// Predicted segments that matched nothing but lie mostly on void or on a
    /// crowd region of their category, and count for nothing.
    pub ignored: Vec<u64>,
}

impl MatchIds {
    /// `m`, the indices [`match_image`] returned for `gt` and `pred`, by the
    /// ids of the entries they point at.
    pub fn from_indices(
        m: &SegmentMatches,
        gt: &[(u32, &SegmentInfo)],
        pred: &[(u32, &SegmentInfo)],
    ) -> Self {
        let ids = |side: &[(u32, &SegmentInfo)], idx: &[usize]| -> Vec<u64> {
            idx.iter().map(|&i| side[i].1.id).collect()
        };
        MatchIds {
            matched: m
                .matched
                .iter()
                .map(|&(gi, pi, iou)| (gt[gi].1.id, pred[pi].1.id, iou))
                .collect(),
            missed: ids(gt, &m.missed),
            false_positives: ids(pred, &m.false_positives),
            ignored: ids(pred, &m.ignored),
        }
    }
}

impl PanopticResult {
    /// mIoU, fwIoU, mAcc, aAcc, mDice, and per-category IoU, Acc, and Dice,
    /// over the categories in `per_category` order — the panoptic prediction
    /// scored as a semantic one, the way Mask2Former's and Panoptic-DeepLab's
    /// papers report mIoU beside PQ. The predicted-void column is not a
    /// class: it feeds each category's `FN` and nothing else. No boundary
    /// IoU: that needs the maps, and this is the confusion matrix.
    pub fn semantic(&self) -> SemanticScores {
        self.pixels.scores()
    }

    /// The nine headline values, in [`METRIC_NAMES`] order.
    pub fn stats(&self) -> [f64; 9] {
        let s = |split: &PqSplit| [split.scores.pq, split.scores.sq, split.scores.rq];
        let [a, b, c] = s(&self.all);
        let [d, e, f] = s(&self.things);
        let [g, h, i] = s(&self.stuff);
        [a, b, c, d, e, f, g, h, i]
    }
}

/// One category in [`PanopticResults`]: its scores — the sentinel when
/// nothing was seen — beside the counts they came from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PqClassResult {
    #[serde(flatten)]
    pub scores: PqScores,
    #[serde(flatten)]
    pub counts: PqCounts,
}

/// A run's results in panopticapi's shape, plus what makes them auditable.
///
/// `All`, `Things`, and `Stuff` each hold `pq`, `sq`, `rq`, and `n`;
/// `per_class` maps category id to scores and counts. The three fields
/// panopticapi does not have — version, provenance, deviations — ride along
/// because this is the struct that gets archived: `save()` writes it, the
/// CLIs emit it, and provenance that exists only in a live process cannot be
/// audited afterwards. Serialized, the `per_class` keys are strings, as JSON
/// object keys are; the Python binding hands them back as integers.
///
/// `#[non_exhaustive]`: an output DTO that callers read, never construct.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct PanopticResults {
    /// hotcoco version that produced these results.
    pub hotcoco_version: String,
    pub provenance: Provenance,
    pub reference_deviations: Vec<String>,
    #[serde(rename = "All")]
    pub all: PqSplit,
    #[serde(rename = "Things")]
    pub things: PqSplit,
    #[serde(rename = "Stuff")]
    pub stuff: PqSplit,
    pub per_class: BTreeMap<u64, PqClassResult>,
}

impl PanopticResults {
    /// Serialize to a pretty-printed JSON string.
    pub fn to_json(&self) -> crate::error::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Write as pretty-printed JSON to a file.
    pub fn save(&self, path: &Path) -> crate::error::Result<()> {
        crate::report::save_json(self, path)
    }
}

/// The panoptic evaluator.
///
/// It compares two whole datasets ([`new`](Self::new)), or the images a loop
/// gives it ([`with_categories`](Self::with_categories)).
#[derive(Clone)]
pub struct PanopticEval {
    /// For an evaluator given images, the categories and nothing else.
    gt: PanopticDataset,
    pred: PanopticDataset,
    /// `Some` for an evaluator given images, before the first one too.
    images: Option<images::Images>,
    result: Option<PanopticResult>,
    /// The texts of the ids that are text, of an evaluator given images.
    names: IdNames,
    /// Beside `result` rather than in it: the result is the summary, and
    /// these grow with the dataset.
    eval_imgs: Vec<ImageMatches>,
}

/// One side of one image: its label map and each `segments_info` entry
/// beside the label painted for it. A label listed twice is left for
/// [`match_image`] to resolve, as panopticapi's dict does.
struct Side<'a> {
    pixels: Pixels,
    segments: Vec<(u32, &'a SegmentInfo)>,
}

/// One side's pixels, in whichever form it arrived.
enum Pixels {
    Png(raster::Png),
    Map(LabelMap),
}

impl Pixels {
    fn dims(&self) -> (u32, u32) {
        match self {
            Pixels::Png(png) => (png.h, png.w),
            Pixels::Map(map) => (map.h, map.w),
        }
    }

    /// Column-major ids, the order a painted map has.
    fn into_label_map(self) -> LabelMap {
        match self {
            Pixels::Png(png) => png.into_label_map(),
            Pixels::Map(map) => map,
        }
    }
}

/// The overlap histogram of two sides in one pixel order: two PNG files are
/// scanned row-major straight off their bytes; any other pairing goes
/// through column-major maps, one transpose at most.
fn overlaps(gt: Pixels, pred: Pixels) -> Overlaps {
    match (gt, pred) {
        (Pixels::Png(g), Pixels::Png(p)) => g.overlaps(&p),
        (g, p) => Overlaps::compute(&g.into_label_map().labels, &p.into_label_map().labels),
    }
}

/// Read-only state shared by every image's evaluation.
struct Context<'a> {
    gt_folder: Option<&'a Path>,
    pred_folder: Option<&'a Path>,
    /// `image_id -> (height, width)` from the ground truth's images: the
    /// canvas a mask-backed ground truth is painted on. A prediction is
    /// painted on whatever canvas the ground truth turned out to have.
    gt_dims: FxHashMap<u64, (u32, u32)>,
    /// Category id → its row and column in [`PanopticResult::pixels`]: the
    /// rank of the id among the ground truth's categories, whose set this
    /// also is.
    cat_index: FxHashMap<u64, usize>,
}

/// What one image contributes: PQ counts by category id, pixel counts by
/// `(gt category index, pred category index)` — the predicted void in the
/// unlabeled column — and the matches both were counted from. Sparse, since
/// an image touches a few dozen category pairs and the dense matrix is summed
/// once in `run()`. Both lists are sorted.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImageCounts {
    pq: Vec<(u64, PqCounts)>,
    pixels: Vec<(usize, usize, u64)>,
    matches: ImageMatches,
}

impl PanopticEval {
    /// An evaluator over two datasets. The ground truth's `categories` are
    /// the ones scored; the prediction's are ignored, as in panopticapi.
    pub fn new(gt: PanopticDataset, pred: PanopticDataset) -> Self {
        PanopticEval {
            gt,
            pred,
            images: None,
            result: None,
            names: IdNames::default(),
            eval_imgs: Vec::new(),
        }
    }

    /// The result of the last [`run`](Self::run), if any.
    pub fn result(&self) -> Option<&PanopticResult> {
        self.result.as_ref()
    }

    /// Evaluate every ground-truth image against its prediction.
    ///
    /// Images run in parallel; counts are summed in annotation order, so the
    /// numbers do not depend on the thread count. An evaluator given its
    /// images by [`update_images`](Self::update_images) has counted them
    /// already, and sums them by image id.
    ///
    /// # Errors
    ///
    /// The conditions panopticapi raises on, each naming the image: a
    /// ground-truth image with no prediction, a predicted segment in the
    /// JSON but not in the mask or the other way around, a prediction with
    /// a category the ground truth does not define, label maps of different
    /// sizes, a PNG that cannot be read, or a mask that cannot be
    /// rasterized. Nothing is recorded then; `result()` keeps its previous
    /// value. [`Error::InvalidState`] for an evaluator that is given its images
    /// and has none yet.
    pub fn run(&mut self) -> crate::error::Result<()> {
        if let Some(images) = &self.images {
            if images.counts().len() == 0 {
                return Err(Error::InvalidState(
                    "there is nothing to evaluate before the first update".into(),
                ));
            }
            let images = images.in_order(&self.names);
            self.result = Some(summed(&self.gt.categories, images.iter().copied()));
            self.eval_imgs = images.iter().map(|c| c.matches.clone()).collect();
            return Ok(());
        }
        let pred_by_image: FxHashMap<u64, &PanopticAnnotation> = self
            .pred
            .annotations
            .iter()
            .map(|a| (a.image_id, a))
            .collect();
        let mut pairs = Vec::with_capacity(self.gt.annotations.len());
        for gt_ann in &self.gt.annotations {
            let pred_ann = pred_by_image.get(&gt_ann.image_id).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "no prediction for the image with id {}",
                    gt_ann.image_id
                ))
            })?;
            pairs.push((gt_ann, *pred_ann));
        }

        let ctx = Context {
            gt_folder: self.gt.folder.as_deref(),
            pred_folder: self.pred.folder.as_deref(),
            gt_dims: self
                .gt
                .images
                .iter()
                .map(|img| (img.id, (img.height, img.width)))
                .collect(),
            cat_index: category_index(&self.gt.categories),
        };

        // `collect` into a `Result` stops at the first failing image instead
        // of finishing the corpus to report it.
        let per_image: Vec<ImageCounts> = pairs
            .par_iter()
            .fork_safe()
            .map(|(gt_ann, pred_ann)| eval_image(gt_ann, pred_ann, &ctx))
            .collect::<crate::error::Result<_>>()?;

        self.result = Some(summed(&self.gt.categories, per_image.iter()));
        self.eval_imgs = per_image.into_iter().map(|c| c.matches).collect();
        Ok(())
    }

    /// Per-image match records from the last [`run`](Self::run), one per
    /// ground-truth annotation in the order it was evaluated; empty before
    /// the first run. The counterpart of detection's `eval_imgs`.
    pub fn eval_imgs(&self) -> &[ImageMatches] {
        &self.eval_imgs
    }

    /// Ways this run departs from what panopticapi would compute.
    ///
    /// Empty means the numbers are comparable to the reference. The one
    /// condition today: a category without `isthing`, which the reference
    /// requires. Such a category is scored in `All` but belongs to neither
    /// split, so the things and stuff numbers no longer mean what the
    /// reference's do. Drives both the [`summarize`](Self::summarize)
    /// warnings and [`provenance`](Self::provenance).
    pub fn reference_deviations(&self) -> Vec<String> {
        let mut out = Vec::new();
        let (total, missing) = unique_categories(&self.gt.categories).fold((0, 0), |(t, m), c| {
            (t + 1, m + usize::from(c.isthing.is_none()))
        });
        if missing > 0 {
            out.push(format!(
                "{missing} of {total} categories have no `isthing`; panopticapi requires it, so \
                 the things and stuff splits (PQ_th, PQ_st, …) cover only the categories that \
                 state it and are not comparable to the reference."
            ));
        }
        out
    }

    /// [`Provenance::ParityVerified`] when [`reference_deviations`](Self::reference_deviations)
    /// is empty, [`Provenance::Extension`] otherwise.
    pub fn provenance(&self) -> Provenance {
        if self.reference_deviations().is_empty() {
            Provenance::ParityVerified
        } else {
            Provenance::Extension
        }
    }

    /// The summary table as lines, without printing — panopticapi's layout,
    /// values in percent. A split with nothing to average shows `-`.
    pub fn summarize_lines(&self) -> Vec<String> {
        let Some(result) = &self.result else {
            return Vec::new();
        };
        let row = |name: &str, cells: [String; 3], n: &str| {
            format!(
                "{name:<10}| {:>5}  {:>5}  {:>5} {n:>5}",
                cells[0], cells[1], cells[2]
            )
        };
        let mut lines = vec![
            row("", ["PQ".into(), "SQ".into(), "RQ".into()], "N"),
            "-".repeat(10 + 7 * 4),
        ];
        for (name, split) in [
            ("All", &result.all),
            ("Things", &result.things),
            ("Stuff", &result.stuff),
        ] {
            let s = split.scores;
            let cells = if s.is_computed() {
                [s.pq, s.sq, s.rq].map(|v| format!("{:.1}", 100.0 * v))
            } else {
                ["-".into(), "-".into(), "-".into()]
            };
            lines.push(row(name, cells, &split.n.to_string()));
        }
        lines
    }

    /// Print the summary table to stdout, after any comparability warnings
    /// on stderr.
    pub fn summarize(&self) {
        if self.result.is_none() {
            eprintln!("Please run run() first.");
            return;
        }
        for w in &self.reference_deviations() {
            eprintln!("Warning: {w}");
        }
        for line in self.summarize_lines() {
            println!("{line}");
        }
    }

    /// The run in panopticapi's shape — see [`PanopticResults`].
    ///
    /// # Errors
    ///
    /// If [`run`](Self::run) has not completed.
    pub fn results(&self) -> crate::error::Result<PanopticResults> {
        let result = self
            .result
            .as_ref()
            .ok_or_else(|| Error::InvalidState("run() must be called before results()".into()))?;
        Ok(PanopticResults {
            hotcoco_version: env!("CARGO_PKG_VERSION").to_string(),
            provenance: self.provenance(),
            reference_deviations: self.reference_deviations(),
            all: result.all,
            things: result.things,
            stuff: result.stuff,
            per_class: result
                .per_category
                .iter()
                .map(|(&id, counts)| {
                    (
                        id,
                        PqClassResult {
                            scores: counts.scores_or_missing(),
                            counts: *counts,
                        },
                    )
                })
                .collect(),
        })
    }

    /// The run as an [`EvalReport`]: the nine headline metrics, PQ/SQ/RQ per
    /// category name, the three splits as groups with their `n`, no curves.
    /// Categories and splits nothing was computed for are left out rather
    /// than recorded with the sentinel.
    ///
    /// # Errors
    ///
    /// If [`run`](Self::run) has not completed.
    pub fn report(&self) -> crate::error::Result<EvalReport> {
        let result = self
            .result
            .as_ref()
            .ok_or_else(|| Error::InvalidState("run() must be called before report()".into()))?;
        let names: BTreeMap<u64, String> = unique_categories(&self.gt.categories)
            .map(|cat| {
                let name = if cat.name.is_empty() {
                    placeholder_cat_name(cat.id)
                } else {
                    cat.name.clone()
                };
                (cat.id, name)
            })
            .collect();
        let mut report = EvalReport::new("panoptic", self.provenance())
            .with_metrics(
                METRIC_NAMES
                    .iter()
                    .copied()
                    .zip(result.stats().into_iter().map(crate::metrics::computed)),
            )
            .with_deviations(self.reference_deviations())
            .with_summary(self.summarize_lines())
            .with_params(serde_json::json!({
                "n_images": result.n_images,
                "n_categories": result.per_category.len(),
                "gt_folder": self.gt.folder.as_ref().map(|p| p.display().to_string()),
                "pred_folder": self.pred.folder.as_ref().map(|p| p.display().to_string()),
            }));
        for (id, counts) in &result.per_category {
            if let Some(scores) = counts.scores() {
                let name = &names[id];
                report = report
                    .with_class_metric(name.clone(), "PQ", scores.pq)
                    .with_class_metric(name.clone(), "SQ", scores.sq)
                    .with_class_metric(name.clone(), "RQ", scores.rq);
            }
        }
        // `pixels` rows follow `per_category`'s key order, and so do `names`'.
        report = result
            .semantic()
            .add_to_report(report, names.values().cloned());
        for (group, split) in [
            ("all", &result.all),
            ("things", &result.things),
            ("stuff", &result.stuff),
        ] {
            if split.n == 0 {
                continue;
            }
            report = report
                .with_group_metric(group, "PQ", split.scores.pq)
                .with_group_metric(group, "SQ", split.scores.sq)
                .with_group_metric(group, "RQ", split.scores.rq)
                .with_group_metric(group, "n", split.n as f64);
        }
        Ok(report)
    }
}

/// Each segment beside its label in a map painted with segment ids, as the
/// COCO panoptic format paints them: the id itself. An id past 32 bits is in
/// no such map, but stays its own segment, as it is in panopticapi's dict: it
/// takes a spare label that no listed id uses and `in_map` says the map does
/// not hold. Provisional, like [`match_image`], which takes what this returns.
pub fn labels_from_ids(
    segments: &[SegmentInfo],
    in_map: impl Fn(u32) -> bool,
) -> Vec<(u32, &SegmentInfo)> {
    let fits = |s: &SegmentInfo| u32::try_from(s.id).ok();
    let used: FxHashSet<u32> = segments.iter().filter_map(fits).collect();
    let mut spare = (0..=u32::MAX)
        .rev()
        .filter(|&l| !used.contains(&l) && !in_map(l));
    let mut wide: FxHashMap<u64, u32> = FxHashMap::default();
    segments
        .iter()
        .map(|s| {
            let label = fits(s).unwrap_or_else(|| {
                *wide
                    .entry(s.id)
                    .or_insert_with(|| spare.next().expect("fewer segments than labels"))
            });
            (label, s)
        })
        .collect()
}

/// One image's segments matched the way [`PanopticEval`] matches them: the
/// per-image step of [`run`](PanopticEval::run), and what Python's
/// `primitives.match_segments` calls. Provisional, like the kernel it wraps.
///
/// `gt` and `pred` hold each `segments_info` entry beside the label it is
/// painted with in the two label maps `overlaps` was counted from — its id,
/// in the COCO panoptic format. Around [`match_segments`] this applies
/// panopticapi's checks and areas: a prediction's area is its pixel count in
/// `overlaps`, and a ground truth's is the `area` it states, or its pixel
/// count when it states none. A label listed twice is resolved by the kernel,
/// as panopticapi's dict resolves it, and the indices returned point into
/// `gt` and `pred`.
///
/// # Errors
///
/// [`Error::InvalidInput`] for the two checks panopticapi makes on a
/// prediction — a label with pixels in `overlaps` but no entry, and an
/// entry with no pixels — and for a matched pair with no union, whose IoU is
/// not a number where panopticapi would divide by zero. A stated
/// ground-truth `area` smaller than its pixels does that, as can a segment
/// listed with the void id `0`, which panopticapi scores as a segment and so
/// does this. Messages name the segment, not the image.
pub fn match_image(
    gt: &[(u32, &SegmentInfo)],
    pred: &[(u32, &SegmentInfo)],
    overlaps: &Overlaps,
) -> crate::error::Result<SegmentMatches> {
    let area_of = |areas: &[(u32, u64)], label: u32| {
        areas
            .binary_search_by_key(&label, |&(l, _)| l)
            .ok()
            .map(|i| areas[i].1)
    };

    let pred_areas = overlaps.pred_areas();
    let listed: FxHashSet<u32> = pred.iter().map(|&(label, _)| label).collect();
    if let Some(&(label, _)) = pred_areas
        .iter()
        .find(|(l, _)| *l != VOID && !listed.contains(l))
    {
        return Err(Error::InvalidInput(format!(
            "predicted segment {label} is in the label map but not in segments_info"
        )));
    }
    let mut pred_segments = Vec::with_capacity(pred.len());
    for &(label, seg) in pred {
        let area = area_of(&pred_areas, label).ok_or_else(|| {
            Error::InvalidInput(format!(
                "predicted segment {} is in segments_info but not in the label map",
                seg.id
            ))
        })?;
        pred_segments.push(Segment {
            label,
            category_id: seg.category_id,
            area,
            iscrowd: false,
        });
    }

    let gt_areas = overlaps.gt_areas();
    let gt_segments: Vec<Segment> = gt
        .iter()
        .map(|&(label, seg)| Segment {
            label,
            category_id: seg.category_id,
            area: seg.area.or_else(|| area_of(&gt_areas, label)).unwrap_or(0),
            iscrowd: seg.iscrowd,
        })
        .collect();

    let m = match_segments(&gt_segments, &pred_segments, overlaps);
    if let Some(&(gi, pi, _)) = m.matched.iter().find(|(_, _, iou)| !iou.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "ground-truth segment {} and predicted segment {} have no union, so their IoU is \
             not a number; a stated area smaller than the segment's pixels does this, as can \
             the void id 0",
            gt[gi].1.id, pred[pi].1.id
        )));
    }
    Ok(m)
}

/// The result of the images whose counts `per_image` gives, summed in that
/// order.
fn summed<'a>(
    categories: &[Category],
    per_image: impl ExactSizeIterator<Item = &'a ImageCounts>,
) -> PanopticResult {
    let cats: Vec<&Category> = unique_categories(categories).collect();
    let mut per_category: BTreeMap<u64, PqCounts> =
        cats.iter().map(|c| (c.id, PqCounts::default())).collect();
    let mut pixels = PixelConfusion::with_unlabeled_pred(per_category.len());
    let n_images = per_image.len();
    for counts in per_image {
        for (category_id, c) in &counts.pq {
            // A ground-truth category the file does not define is counted
            // by panopticapi and never reported; the same here.
            if let Some(total) = per_category.get_mut(category_id) {
                total.add(c);
            }
        }
        for &(g, p, count) in &counts.pixels {
            pixels.add_count(g, p, count);
        }
    }

    let split = |want: Option<bool>| {
        let (scores, n) = pq_average(
            cats.iter()
                .filter(|c| want.is_none() || c.isthing == want)
                .map(|c| &per_category[&c.id]),
        );
        PqSplit { scores, n }
    };
    PanopticResult {
        all: split(None),
        things: split(Some(true)),
        stuff: split(Some(false)),
        per_category,
        n_images,
        pixels,
    }
}

/// Category id → its row and column in [`PanopticResult::pixels`]: the rank
/// of the id among `categories`.
fn category_index(categories: &[Category]) -> FxHashMap<u64, usize> {
    let ids: BTreeSet<u64> = categories.iter().map(|c| c.id).collect();
    ids.into_iter().enumerate().map(|(i, id)| (id, i)).collect()
}

/// Categories as the reference's `{id: category}` dict holds them.
fn unique_categories(categories: &[Category]) -> impl Iterator<Item = &Category> {
    dict_order(categories, |c| c.id)
        .into_iter()
        .map(|i| &categories[i])
}

/// One side of one image as a label map plus the label of each segment.
///
/// A dataset with a PNG folder reads `folder / file_name`; otherwise the
/// segments' own masks are painted on `canvas`, which is the image's size
/// for the ground truth and the ground truth's map size for the prediction.
fn load_side<'a>(
    ann: &'a PanopticAnnotation,
    folder: Option<&Path>,
    canvas: Option<(u32, u32)>,
    side: &str,
) -> crate::error::Result<Side<'a>> {
    if let (Some(folder), Some(file_name)) = (folder, &ann.file_name) {
        let png = raster::read_png(&folder.join(file_name))?;
        // The id is the PNG color, and no PNG color reaches a spare label.
        return Ok(Side {
            pixels: Pixels::Png(png),
            segments: labels_from_ids(&ann.segments_info, |_| false),
        });
    }

    let (h, w) = match canvas {
        Some((h, w)) if h > 0 && w > 0 => (h, w),
        _ => {
            return Err(Error::InvalidInput(format!(
                "image {} has no height and width, so its masks cannot be rasterized",
                ann.image_id
            )));
        }
    };
    // Masks carry their own labels, so a repeated id — common in detection
    // files, where converters emit `id: 0` — paints and scores every segment.
    let segments = &ann.segments_info;
    let mut masks: Vec<(u32, &Segmentation)> = Vec::with_capacity(segments.len());
    let mut labeled = Vec::with_capacity(segments.len());
    for (i, seg) in segments.iter().enumerate() {
        let mask = seg.segmentation.as_ref().ok_or_else(|| {
            Error::InvalidInput(format!(
                "{side} segment {} in image {} has no segmentation, and no PNG folder is set \
                 to read it from",
                seg.id, ann.image_id
            ))
        })?;
        let label = i as u32 + 1;
        masks.push((label, mask));
        labeled.push((label, seg));
    }
    let map = raster::paint(&masks, h, w)
        .map_err(|e| Error::InvalidInput(format!("image {}: {e}", ann.image_id)))?;
    Ok(Side {
        pixels: Pixels::Map(map),
        segments: labeled,
    })
}

/// Evaluate one image: per-category counts, in no particular order.
fn eval_image(
    gt_ann: &PanopticAnnotation,
    pred_ann: &PanopticAnnotation,
    ctx: &Context<'_>,
) -> crate::error::Result<ImageCounts> {
    let image_id = gt_ann.image_id;
    let gt = load_side(
        gt_ann,
        ctx.gt_folder,
        ctx.gt_dims.get(&image_id).copied(),
        "ground-truth",
    )?;
    let gt_dims = gt.pixels.dims();
    let pred = load_side(pred_ann, ctx.pred_folder, Some(gt_dims), "predicted")?;
    let pred_dims = pred.pixels.dims();
    if gt_dims != pred_dims {
        return Err(Error::InvalidInput(format!(
            "image {image_id}: ground truth is {}×{} but the prediction is {}×{}",
            gt_dims.0, gt_dims.1, pred_dims.0, pred_dims.1
        )));
    }

    let overlaps = overlaps(gt.pixels, pred.pixels);
    count_image(
        image_id,
        &gt.segments,
        &pred.segments,
        &overlaps,
        &ctx.cat_index,
    )
    .map_err(|e| match e {
        Error::InvalidInput(m) => Error::InvalidInput(format!("image {image_id}: {m}")),
        other => other,
    })
}

/// Match one image's segments and count the outcome by category. An error
/// names the segment, not the image.
fn count_image(
    image_id: u64,
    gt: &[(u32, &SegmentInfo)],
    pred: &[(u32, &SegmentInfo)],
    overlaps: &Overlaps,
    cat_index: &FxHashMap<u64, usize>,
) -> crate::error::Result<ImageCounts> {
    // The entry panopticapi's dict over `segments_info` keeps for each
    // label, as the matcher resolves it: the last one.
    let gt_kept: FxHashMap<u32, &SegmentInfo> = gt.iter().copied().collect();
    let pred_kept: FxHashMap<u32, &SegmentInfo> = pred.iter().copied().collect();
    // panopticapi checks a prediction's category in its loop over the PNG's
    // ids, in id order, where an id the JSON does not list stops it; the
    // checks `match_image` makes come after. The scan order and the `break`
    // exist only to raise the same error panopticapi raises when an image has
    // both faults; `test_parity_panoptic` pins that precedence.
    for (label, _) in overlaps.pred_areas() {
        match pred_kept.get(&label) {
            None if label == VOID => {}
            None => break,
            Some(seg) if !cat_index.contains_key(&seg.category_id) => {
                return Err(Error::InvalidInput(format!(
                    "predicted segment {} has unknown category_id {}",
                    seg.id, seg.category_id
                )));
            }
            Some(_) => {}
        }
    }
    let matches = match_image(gt, pred, overlaps)?;

    // The same overlaps read by category: a ground-truth void or unlisted id
    // is ignored; a predicted void lands in the last column. Both lookups of
    // a prediction hit, since `match_image` refused an unlisted label and the
    // check above an unknown category.
    let n_cats = cat_index.len();
    let mut pixels: FxHashMap<(usize, usize), u64> = FxHashMap::default();
    for (g, p, count) in overlaps.iter() {
        let Some(&gi) = gt_kept.get(&g).and_then(|s| cat_index.get(&s.category_id)) else {
            continue;
        };
        let pi = if p == VOID {
            n_cats
        } else {
            cat_index[&pred_kept[&p].category_id]
        };
        *pixels.entry((gi, pi)).or_default() += count;
    }

    let gt_cat = |gi: usize| gt[gi].1.category_id;
    let pred_cat = |pi: usize| pred[pi].1.category_id;
    let mut counts: FxHashMap<u64, PqCounts> = FxHashMap::default();
    for &(gi, _, iou) in &matches.matched {
        let c = counts.entry(gt_cat(gi)).or_default();
        c.tp += 1;
        c.iou += iou;
    }
    for &gi in &matches.missed {
        counts.entry(gt_cat(gi)).or_default().fn_ += 1;
    }
    for &pi in &matches.false_positives {
        counts.entry(pred_cat(pi)).or_default().fp += 1;
    }

    let mut pq: Vec<(u64, PqCounts)> = counts.into_iter().collect();
    pq.sort_unstable_by_key(|&(id, _)| id);
    let mut pixels: Vec<(usize, usize, u64)> =
        pixels.into_iter().map(|((g, p), n)| (g, p, n)).collect();
    pixels.sort_unstable();
    Ok(ImageCounts {
        pq,
        pixels,
        matches: ImageMatches {
            image_id,
            matches: MatchIds::from_indices(&matches, gt, pred),
        },
    })
}
