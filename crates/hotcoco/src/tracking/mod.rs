//! The tracking metric family: HOTA, CLEAR, and Identity on MOTChallenge
//! 2D boxes and MOTS pixel masks.
//!
//! [`TrackingEval`] is the driver — a port of TrackEval's `MotChallenge2DBox`
//! and `MOTSChallenge` datasets and their `HOTA`, `CLEAR`, `Identity`, and
//! `Count` metrics, checked against TrackEval run on synthetic sequences
//! (`tests/test_parity_tracking.py`, `tests/test_parity_mots.py`). It owns the
//! control flow only: reading rows/masks, applying a benchmark's clean-up, and
//! matching each sequence frame by frame. The formulas are
//! [`crate::metrics::tracking`]'s, the assignment
//! [`crate::primitives::assign::lsap`].
//!
//! ```no_run
//! use std::path::Path;
//! use hotcoco::tracking::{Benchmark, TrackingEval};
//! # fn main() -> hotcoco::error::Result<()> {
//! let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5)?;
//! ev.update_folders(
//!     Path::new("data/gt/mot_challenge/MOT17-train"),
//!     Path::new("data/trackers/mot_challenge/MOT17-train/MyTracker/data"),
//!     None,
//! )?;
//! ev.summarize();
//! let hota = ev.results()?.stats()[0];
//! # Ok(())
//! # }
//! ```
//!
//! # Four ways in
//!
//! - [`TrackingEval::update`] takes one sequence as MOTChallenge rows —
//!   `frame, id, x, y, w, h, conf, class, visibility`, row-major — for each
//!   side, with the sequence's frame count.
//! - [`TrackingEval::update_folders`] reads a MOT15–20 or MOTS benchmark laid
//!   out as TrackEval expects it, evaluating sequences in parallel.
//! - [`TrackingEval::update_sequence`] evaluates one `(Sequence, Predictions)`
//!   pair (box or mask geometry, single- or multi-class).
//! - [`TrackingEval::update_dataset`] evaluates a sequence-backed `(Dataset,
//!   Predictions)` pair from [`crate::io`] in parallel across sequences.
//!
//! Each sequence is evaluated when added and only its result is kept, so two
//! evaluators over different sequences [`merge`](TrackingEval::merge).
//!
//! # Benchmarks
//!
//! A [`Benchmark`] picks TrackEval's clean-up (`Mot15`–`Mot20`, or `Mots`
//! with [`TrackingGeometry::Mask`]). `None` evaluates every row as given,
//! which is what a dataset of your own wants. The rules are in
//! `tracking/preprocess.rs`.
//!
//! # Where this differs from TrackEval on bad input
//!
//! TrackEval truncates a fractional frame or id, aliases a negative id
//! through numpy indexing, and accepts an unknown benchmark name as MOT17.
//! Each of those is an error here. It also needs 7 columns of predictions
//! and 8 of ground truth in every mode; here predictions need 6, and ground
//! truth 6 without a benchmark. Without a benchmark the class column is not
//! read at all, so a prediction class above 1 is not the error it is in
//! TrackEval.

mod evaluate;
mod folders;
mod preprocess;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::data::sequence::validate_frame_count;
use crate::data::{
    Annotations, Classes, Column, ColumnData, Dataset, Masks, Predictions, Sequence, cols,
};
use crate::error::{Error, Result};
use crate::metrics::sum::pairwise_sum;
use crate::metrics::track_map::{self, TrackMapResult, TrackMapSeqInput};
use crate::metrics::tracking::{
    ClearResult, CountResult, HotaResult, IdentityResult, NUM_ALPHAS, hota_alphas, mean_over_alphas,
};
use crate::primitives::sim::{
    ForkSafe, box_track_iou_3d_matrix, corner_area, mask_track_iou_3d_matrix,
};
use crate::report::{EvalReport, Provenance};
use crate::table::{TrackColumns, TrackTable};
use crate::types::{Rle, placeholder_cat_name};

use self::preprocess::{MOTS_PEDESTRIAN, Side};

/// The single numbers a run reports, in the order [`TrackingResult::stats`]
/// gives them, under TrackEval's names: HOTA's per-threshold fields as their
/// mean over the 19 thresholds, as TrackEval's summary takes them, then
/// CLEAR, Identity, and Count.
pub const METRIC_NAMES: [&str; 44] = [
    "HOTA",
    "DetA",
    "AssA",
    "DetRe",
    "DetPr",
    "AssRe",
    "AssPr",
    "LocA",
    "OWTA",
    "HOTA(0)",
    "LocA(0)",
    "HOTALocA(0)",
    "MOTA",
    "MOTP",
    "MODA",
    "CLR_Re",
    "CLR_Pr",
    "MTR",
    "PTR",
    "MLR",
    "sMOTA",
    "CLR_F1",
    "FP_per_frame",
    "MOTAL",
    "MOTP_sum",
    "CLR_TP",
    "CLR_FN",
    "CLR_FP",
    "IDSW",
    "MT",
    "PT",
    "ML",
    "Frag",
    "CLR_Frames",
    "IDF1",
    "IDR",
    "IDP",
    "IDTP",
    "IDFN",
    "IDFP",
    "Dets",
    "GT_Dets",
    "IDs",
    "GT_IDs",
];

/// Which geometry representation a tracking evaluation matches on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TrackingGeometry {
    /// Axis-aligned bounding boxes (`[x, y, w, h]`).
    #[serde(rename = "box")]
    Box,
    /// Pixel segmentation masks (COCO RLE).
    #[serde(rename = "mask")]
    Mask,
}

impl TrackingGeometry {
    /// Canonical lowercase name (`"box"` or `"mask"`).
    pub fn as_str(self) -> &'static str {
        match self {
            TrackingGeometry::Box => "box",
            TrackingGeometry::Mask => "mask",
        }
    }
}

impl fmt::Display for TrackingGeometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TrackingGeometry {
    type Err = Error;

    /// Parse a tracking geometry name (`"box"`, `"bbox"`, `"mask"`, or `"segm"`),
    /// case-insensitively.
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "box" | "bbox" => Ok(TrackingGeometry::Box),
            "mask" | "segm" => Ok(TrackingGeometry::Mask),
            _ => Err(Error::InvalidInput(format!(
                "unknown geometry {s:?}; expected 'box', 'bbox', 'mask', or 'segm'"
            ))),
        }
    }
}

fn default_box_geometry() -> TrackingGeometry {
    TrackingGeometry::Box
}

/// Which MOTChallenge / MOTS clean-up a run applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Benchmark {
    /// Ground truth marked "do not evaluate" is dropped; no class rule.
    #[serde(rename = "MOT15")]
    Mot15,
    /// Pedestrians only; predictions on distractors removed.
    #[serde(rename = "MOT16")]
    Mot16,
    /// The same rules as MOT16.
    #[serde(rename = "MOT17")]
    Mot17,
    /// MOT17's rules, with non-motorized vehicles as distractors too.
    #[serde(rename = "MOT20")]
    Mot20,
    /// MOTSChallenge: space-delimited RLE masks, class 2 pedestrian, class 10 ignore.
    #[serde(rename = "MOTS")]
    Mots,
    /// TAO / BURST federated multi-class video tracking (box or mask geometry).
    #[serde(rename = "TAO")]
    Tao,
    /// YouTube-VIS video instance segmentation / tracking (mask or box geometry).
    #[serde(rename = "YouTubeVIS")]
    YouTubeVis,
}

impl Benchmark {
    /// The name TrackEval's `BENCHMARK` option takes, such as `"MOT17"`, `"MOTS"`,
    /// `"TAO"`, or `"YouTubeVIS"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Benchmark::Mot15 => "MOT15",
            Benchmark::Mot16 => "MOT16",
            Benchmark::Mot17 => "MOT17",
            Benchmark::Mot20 => "MOT20",
            Benchmark::Mots => "MOTS",
            Benchmark::Tao => "TAO",
            Benchmark::YouTubeVis => "YouTubeVIS",
        }
    }

    /// Default geometry for this benchmark (`Mask` for `MOTS` and `YouTubeVIS`,
    /// `Box` otherwise).
    pub fn default_geometry(self) -> TrackingGeometry {
        match self {
            Benchmark::Mots | Benchmark::YouTubeVis => TrackingGeometry::Mask,
            Benchmark::Mot15
            | Benchmark::Mot16
            | Benchmark::Mot17
            | Benchmark::Mot20
            | Benchmark::Tao => TrackingGeometry::Box,
        }
    }
}

impl fmt::Display for Benchmark {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Benchmark {
    type Err = Error;

    /// Parse a benchmark name, in any case: `"MOT15"`, `"MOT16"`, `"MOT17"`,
    /// `"MOT20"`, `"MOTS"`, `"TAO"`, or `"YouTubeVIS"` (`"youtube_vis"`,
    /// `"youtube-vis"`, `"ytvis"`).
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_uppercase().as_str() {
            "MOT15" => Ok(Benchmark::Mot15),
            "MOT16" => Ok(Benchmark::Mot16),
            "MOT17" => Ok(Benchmark::Mot17),
            "MOT20" => Ok(Benchmark::Mot20),
            "MOTS" => Ok(Benchmark::Mots),
            "TAO" => Ok(Benchmark::Tao),
            "YOUTUBEVIS" | "YOUTUBE_VIS" | "YOUTUBE-VIS" | "YTVIS" => Ok(Benchmark::YouTubeVis),
            _ => Err(Error::InvalidInput(format!(
                "unknown benchmark {s:?}; expected MOT15, MOT16, MOT17, MOT20, MOTS, TAO, or YouTubeVIS"
            ))),
        }
    }
}

/// Every metric of one sequence, or of a combination of sequences, under
/// TrackEval's field names when serialized, flat as TrackEval reports them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrackingResult {
    #[serde(flatten)]
    pub hota: HotaResult,
    #[serde(flatten)]
    pub clear: ClearResult,
    #[serde(flatten)]
    pub identity: IdentityResult,
    #[serde(flatten)]
    pub count: CountResult,
}

impl TrackingResult {
    /// Combine sequences as TrackEval's `COMBINED_SEQ`: counts summed and
    /// scores recomputed, in the order given. TrackEval combines in order of
    /// sequence name, as [`TrackingEval`] holds its sequences.
    pub fn combine<'a>(results: impl IntoIterator<Item = &'a TrackingResult> + Clone) -> Self {
        TrackingResult {
            hota: HotaResult::combine(results.clone().into_iter().map(|r| &r.hota)),
            clear: ClearResult::combine(results.clone().into_iter().map(|r| &r.clear)),
            identity: IdentityResult::combine(results.clone().into_iter().map(|r| &r.identity)),
            count: CountResult::combine(results.into_iter().map(|r| &r.count)),
        }
    }

    /// The values of [`METRIC_NAMES`], in its order.
    pub fn stats(&self) -> [f64; 44] {
        let h = &self.hota;
        let c = &self.clear;
        let n = &c.counts;
        let i = &self.identity;
        let k = &self.count;
        [
            mean_over_alphas(&h.hota),
            mean_over_alphas(&h.det_a),
            mean_over_alphas(&h.ass_a),
            mean_over_alphas(&h.det_re),
            mean_over_alphas(&h.det_pr),
            mean_over_alphas(&h.ass_re),
            mean_over_alphas(&h.ass_pr),
            mean_over_alphas(&h.loc_a),
            mean_over_alphas(&h.owta),
            h.hota_0,
            h.loc_a_0,
            h.hota_loc_a_0,
            c.mota,
            c.motp,
            c.moda,
            c.clr_re,
            c.clr_pr,
            c.mtr,
            c.ptr,
            c.mlr,
            c.smota,
            c.clr_f1,
            c.fp_per_frame,
            c.motal,
            n.motp_sum,
            n.tp as f64,
            n.fn_ as f64,
            n.fp as f64,
            n.idsw as f64,
            n.mt as f64,
            n.pt as f64,
            n.ml as f64,
            n.frag as f64,
            n.frames as f64,
            i.idf1,
            i.idr,
            i.idp,
            i.counts.idtp as f64,
            i.counts.idfn as f64,
            i.counts.idfp as f64,
            k.dets as f64,
            k.gt_dets as f64,
            k.ids as f64,
            k.gt_ids as f64,
        ]
    }

    /// The per-threshold fields as curves, beside their x-axis `"alphas"`:
    /// `HOTA`, `DetA`, `AssA`, `DetRe`, `DetPr`, `AssRe`, `AssPr`, `LocA`,
    /// `OWTA`, and the counts `HOTA_TP`, `HOTA_FN`, `HOTA_FP` as floats.
    pub fn curves(&self) -> BTreeMap<String, Vec<f64>> {
        let mut curves: BTreeMap<String, Vec<f64>> = self
            .hota
            .curves()
            .into_iter()
            .map(|(name, values)| (name.to_owned(), values.to_vec()))
            .collect();
        curves.insert("alphas".to_owned(), hota_alphas().to_vec());
        curves
    }
}

/// What a run is configured with; two evaluators merge only when theirs
/// agree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Config {
    benchmark: Option<Benchmark>,
    #[serde(default = "default_box_geometry")]
    geometry: TrackingGeometry,
    clear_threshold: f64,
    identity_threshold: f64,
}

/// One sequence's MOTChallenge rows, both sides, row-major.
struct SequenceRows<'a> {
    name: &'a str,
    gt: &'a [f64],
    gt_ncols: usize,
    pred: &'a [f64],
    pred_ncols: usize,
    num_frames: usize,
}

/// One thing a sequence can say about a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Fact {
    /// The sequence asks for the class: its class list has it, or it has no
    /// list and has ordinary ground truth of it.
    AskedFor,
    /// It has an ordinary ground-truth row of the class.
    GroundTruth,
    /// It has an ignore (`crowd`) row of the class.
    IgnoreRow,
    /// It has a prediction of the class.
    Predicted,
    /// Its rows carry no class and were filed under this one: `update()`'s,
    /// and a MOT15-20 folder's.
    Unlabeled,
}

/// What the sequences evaluated so far say about one class.
///
/// A fact holds as soon as one sequence says it, so the facts of a set of
/// sequences are the same whatever order they arrive in. The classes a run
/// counts come from these alone ([`counted_classes`]), which is what makes
/// [`TrackingEval::merge`] and any order of updates give one answer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct ClassFacts {
    /// The name a class list gives it.
    name: Option<String>,
    /// Optional LVIS/TAO frequency bucket (`"r"`, `"c"`, or `"f"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frequency: Option<String>,
    facts: BTreeSet<Fact>,
}

impl ClassFacts {
    fn has(&self, fact: Fact) -> bool {
        self.facts.contains(&fact)
    }

    /// The facts of the class that rows without one are filed under.
    fn unlabeled() -> Self {
        ClassFacts {
            name: None,
            frequency: None,
            facts: BTreeSet::from([Fact::Unlabeled]),
        }
    }
}

/// Geometry payload for one TAO/BURST or YouTube-VIS track, keyed by ascending `image_id`.
enum TaoTrackGeom {
    Box(Vec<(u64, [f64; 4])>),
    Mask(Vec<(u64, Rle)>),
}

fn tao_seq_key(name: &str) -> String {
    name.replace('/', "-")
}

/// Temporary per-track record used to compute 3D IoU overlaps at update time.
struct TaoTrack {
    id: u64,
    area: f64,
    length: usize,
    score: f64,
    /// A YouTube-VIS crowd track, which TrackMAP ignores.
    crowd: bool,
    geom: TaoTrackGeom,
}

/// Precomputed per-class TrackMAP inputs retained for cross-sequence aggregation.
///
/// Storing the `[n_dt × n_gt]` 3D IoU matrix instead of raw frame masks drops
/// mask memory immediately after each sequence is updated and lets
/// `update_dataset` parallelize overlap computation across sequences.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct TaoClassSeqData {
    sims: Vec<f64>,
    gt_ids: Vec<u64>,
    gt_areas: Vec<f64>,
    gt_lengths: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    gt_crowd: Vec<bool>,
    dt_ids: Vec<u64>,
    dt_areas: Vec<f64>,
    dt_lengths: Vec<usize>,
    dt_scores: Vec<f64>,
    not_exhaustively_labeled: bool,
}

impl TaoClassSeqData {
    fn from_tracks(
        geometry: TrackingGeometry,
        gt: &[TaoTrack],
        dt: &[TaoTrack],
        not_exhaustively_labeled: bool,
        record_crowd: bool,
    ) -> Result<Self> {
        Ok(Self {
            sims: compute_tao_iou_matrix(geometry, dt, gt)?,
            gt_ids: gt.iter().map(|t| t.id).collect(),
            gt_areas: gt.iter().map(|t| t.area).collect(),
            gt_lengths: gt.iter().map(|t| t.length).collect(),
            gt_crowd: if record_crowd {
                gt.iter().map(|t| t.crowd).collect()
            } else {
                Vec::new()
            },
            dt_ids: dt.iter().map(|t| t.id).collect(),
            dt_areas: dt.iter().map(|t| t.area).collect(),
            dt_lengths: dt.iter().map(|t| t.length).collect(),
            dt_scores: dt.iter().map(|t| t.score).collect(),
            not_exhaustively_labeled,
        })
    }

    fn input(&self) -> TrackMapSeqInput<'_> {
        TrackMapSeqInput {
            sims: &self.sims,
            gt_ids: &self.gt_ids,
            gt_areas: &self.gt_areas,
            gt_lengths: &self.gt_lengths,
            dt_ids: &self.dt_ids,
            dt_areas: &self.dt_areas,
            dt_lengths: &self.dt_lengths,
            dt_scores: &self.dt_scores,
            not_exhaustively_labeled: self.not_exhaustively_labeled,
        }
    }
}

/// Retained per-sequence state for cross-sequence `TrackMAP` aggregation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct TaoSeqData {
    classes: BTreeMap<u64, TaoClassSeqData>,
}

/// One sequence's result for one class, or the message of the error it has if
/// the class counts: a repeated track id is no error in a class the run does
/// not score.
type ClassOutcome = std::result::Result<TrackingResult, String>;

/// Result of evaluating one sequence. `per_class` has every class the sequence
/// has a ground-truth row or a prediction of, whether or not the run counts it.
struct SequenceOutcome {
    name: String,
    num_frames: usize,
    per_class: BTreeMap<u64, ClassOutcome>,
    kept_zero_marked: bool,
    derived_boxes_from_masks: bool,
    tao_data: Option<TaoSeqData>,
}

/// Inputs for MOTS sequence preprocessing and evaluation.
struct MotsSeqData<'a> {
    name: &'a str,
    num_frames: usize,
    gt_raw: TrackTable,
    gt_rles: Option<Vec<Rle>>,
    gt_ignore_rles: Vec<Vec<Rle>>,
    gt_ignore_boxes: Vec<Vec<[f64; 4]>>,
    pred_raw: TrackTable,
    pred_rles: Option<Vec<Rle>>,
}

impl Config {
    /// Read, check, clean, and evaluate one sequence from MOTChallenge rows.
    fn evaluate(&self, rows: &SequenceRows<'_>) -> Result<(TrackingResult, bool)> {
        let name = rows.name;
        let kept_zero_marked = self.benchmark.is_none()
            && rows.gt_ncols > 6
            && rows
                .gt
                .chunks_exact(rows.gt_ncols)
                .any(|row| row[6].trunc() == 0.0);
        let gt = preprocess::read_rows(
            name,
            Side::GroundTruth,
            rows.gt,
            rows.gt_ncols,
            rows.num_frames,
            self.benchmark,
        )?;
        let pred = preprocess::read_rows(
            name,
            Side::Prediction,
            rows.pred,
            rows.pred_ncols,
            rows.num_frames,
            self.benchmark,
        )?;
        preprocess::check_unique_ids(name, &gt, &pred)?;
        let (gt, pred) = preprocess::clean(name, self.benchmark, gt, pred)?;
        let result = evaluate::evaluate(&gt, &pred, self.clear_threshold, self.identity_threshold);
        Ok((result, kept_zero_marked))
    }

    fn evaluate_mots(&self, data: MotsSeqData<'_>) -> Result<TrackingResult> {
        let gt_ignore_merged = if let (Some(gt_rles), Some(pred_rles)) =
            (data.gt_rles.as_deref(), data.pred_rles.as_deref())
        {
            preprocess::validate_same_frame_mask_dims(
                data.name,
                data.num_frames,
                &data.gt_raw,
                gt_rles,
                &data.gt_ignore_rles,
                &data.pred_raw,
                pred_rles,
            )?;
            let merged = preprocess::merge_ignore_masks_per_frame(&data.gt_ignore_rles)?;
            preprocess::check_disjoint_masks(
                data.name,
                data.num_frames,
                &data.gt_raw,
                gt_rles,
                &merged,
                &data.pred_raw,
                pred_rles,
            )?;
            merged
        } else {
            vec![None; data.num_frames]
        };

        preprocess::check_unique_ids(data.name, &data.gt_raw, &data.pred_raw)?;

        let keep_gt: Vec<bool> = (0..data.gt_raw.len())
            .map(|i| data.gt_raw.class(i) == MOTS_PEDESTRIAN)
            .collect();
        let keep_pred: Vec<bool> = (0..data.pred_raw.len())
            .map(|i| data.pred_raw.class(i) == MOTS_PEDESTRIAN)
            .collect();

        let gt_rles_ped = data
            .gt_rles
            .as_deref()
            .map(|r| preprocess::filter_rles(&data.gt_raw, r, &keep_gt));
        let pred_rles_ped = data
            .pred_rles
            .as_deref()
            .map(|r| preprocess::filter_rles(&data.pred_raw, r, &keep_pred));

        let gt_ped = data.gt_raw.filter(&keep_gt);
        let pred_ped = data.pred_raw.filter(&keep_pred);

        let (pred_final, pred_rles_final) = preprocess::suppress_ignore_unmatched(
            &gt_ped,
            gt_rles_ped.as_deref(),
            &gt_ignore_merged,
            &data.gt_ignore_boxes,
            pred_ped,
            pred_rles_ped,
            self.geometry,
        );

        Ok(evaluate::evaluate_with_geometry(
            &gt_ped,
            gt_rles_ped.as_deref(),
            &pred_final,
            pred_rles_final.as_deref(),
            self.geometry,
            self.clear_threshold,
            self.identity_threshold,
        ))
    }

    fn evaluate_mots_folder_seq(
        &self,
        s: &folders::SequenceFiles,
    ) -> Result<(String, usize, TrackingResult, bool)> {
        let num_frames = folders::seq_length(&s.seqinfo)?;
        validate_frame_count(&format!("sequence {}", s.name), num_frames)?;
        let gt_parsed = folders::read_mots_file(&s.gt, &s.name, "ground-truth", num_frames, true)?;
        let pred_parsed =
            folders::read_mots_file(&s.pred, &s.name, "prediction", num_frames, false)?;

        let mut gt_all_rles = gt_parsed.masks.to_rles()?;
        let mut pred_all_rles = pred_parsed.masks.to_rles()?;
        let want_boxes = self.geometry == TrackingGeometry::Box;
        let gt_all_boxes = want_boxes.then(|| {
            gt_all_rles
                .iter()
                .map(crate::data::masks::rle_to_bbox)
                .collect::<Vec<_>>()
        });
        let pred_all_boxes = want_boxes.then(|| {
            pred_all_rles
                .iter()
                .map(crate::data::masks::rle_to_bbox)
                .collect::<Vec<_>>()
        });

        let mut gt_frame_ids = Vec::new();
        let mut gt_track_ids = Vec::new();
        let mut gt_classes = Vec::new();
        let mut gt_confs = Vec::new();
        let mut gt_rle_rows = Vec::new();
        let mut gt_box_rows = gt_all_boxes.as_ref().map(|_| Vec::new());
        let mut gt_ignore_rles = vec![Vec::new(); num_frames];
        let mut gt_ignore_boxes = vec![Vec::new(); num_frames];

        for (i, rle) in gt_all_rles.drain(..).enumerate() {
            let f = gt_parsed.frame_ids[i];
            if gt_parsed.crowd[i] {
                gt_ignore_rles[f].push(rle);
                if let Some(boxes) = &gt_all_boxes {
                    gt_ignore_boxes[f].push(boxes[i]);
                }
            } else {
                gt_frame_ids.push(f);
                gt_track_ids.push(gt_parsed.track_ids[i]);
                gt_classes.push(gt_parsed.classes[i]);
                gt_confs.push(1.0);
                gt_rle_rows.push(rle);
                if let (Some(dst), Some(src)) = (gt_box_rows.as_mut(), &gt_all_boxes) {
                    dst.push(src[i]);
                }
            }
        }

        let (gt_raw, gt_order) = build_track_table(
            &s.name,
            num_frames,
            TrackColumns {
                frame_ids: gt_frame_ids,
                track_ids: gt_track_ids,
                classes: gt_classes,
                confs: gt_confs,
                boxes: gt_box_rows,
            },
        )?;
        let gt_rles = permute_rles(gt_rle_rows, &gt_order);

        let pred_confs = vec![1.0; pred_parsed.frame_ids.len()];
        let (pred_raw, pred_order) = build_track_table(
            &s.name,
            num_frames,
            TrackColumns {
                frame_ids: pred_parsed.frame_ids,
                track_ids: pred_parsed.track_ids,
                classes: pred_parsed.classes,
                confs: pred_confs,
                boxes: pred_all_boxes,
            },
        )?;
        let pred_rles = permute_rles(std::mem::take(&mut pred_all_rles), &pred_order);

        let result = self.evaluate_mots(MotsSeqData {
            name: &s.name,
            num_frames,
            gt_raw,
            gt_rles: Some(gt_rles),
            gt_ignore_rles,
            gt_ignore_boxes,
            pred_raw,
            pred_rles: Some(pred_rles),
        })?;
        Ok((
            s.name.clone(),
            num_frames,
            result,
            self.geometry == TrackingGeometry::Box,
        ))
    }
}

/// The tracking evaluator: the configuration, and every sequence's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingEval {
    #[serde(flatten)]
    config: Config,
    sequences: BTreeMap<String, TrackingResult>,
    /// The classes the run counts, each with a result for every sequence.
    /// Empty for box-array and MOT15-20 folder runs until a typed input arrives.
    #[serde(default)]
    classes: BTreeMap<u64, BTreeMap<String, TrackingResult>>,
    /// Outcomes for classes the run does not count, kept because a later
    /// sequence, or a shard merged in, may make them count.
    #[serde(default)]
    uncounted: BTreeMap<u64, BTreeMap<String, ClassOutcome>>,
    /// What the sequences say about each class.
    #[serde(default)]
    class_facts: BTreeMap<u64, ClassFacts>,
    /// Frame count (`num_frames`) for every evaluated sequence.
    #[serde(default)]
    sequence_frames: BTreeMap<String, usize>,
    /// Whether `EvalReport::per_class` should emit class entries.
    #[serde(default)]
    named_classes: bool,
    /// Whether any sequence kept a ground-truth row whose confidence is 0 —
    /// see [`reference_deviations`](Self::reference_deviations).
    #[serde(default)]
    kept_zero_marked: bool,
    /// Whether MOTS masks were converted to boxes via `Masks::to_bboxes()`.
    #[serde(default)]
    derived_boxes_from_masks: bool,
    /// Per-sequence track records retained for `Benchmark::Tao` /
    /// `Benchmark::YouTubeVis` cross-sequence `TrackMAP` aggregation
    /// (preserved across `merge()` and pickling).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    tao_sequences: BTreeMap<String, TaoSeqData>,
}

impl TrackingEval {
    /// An evaluator applying `benchmark`'s clean-up — `None` for none — with
    /// CLEAR's and Identity's IoU thresholds, TrackEval's `THRESHOLD`
    /// options; 0.5 for both is TrackEval's default.
    ///
    /// Defaults `geometry` via [`Benchmark::default_geometry`] (`Mask` for
    /// [`Benchmark::Mots`], `Box` otherwise).
    ///
    /// # Errors
    ///
    /// If a threshold is not a number from 0 to 1.
    pub fn new(
        benchmark: Option<Benchmark>,
        clear_threshold: f64,
        identity_threshold: f64,
    ) -> Result<Self> {
        let geometry = benchmark.map_or(TrackingGeometry::Box, Benchmark::default_geometry);
        Self::with_geometry(benchmark, geometry, clear_threshold, identity_threshold)
    }

    /// Like [`new`](Self::new), with an explicit [`TrackingGeometry`] (`Box` or `Mask`).
    ///
    /// # Errors
    ///
    /// If either threshold is not a number from 0 to 1.
    pub fn with_geometry(
        benchmark: Option<Benchmark>,
        geometry: TrackingGeometry,
        clear_threshold: f64,
        identity_threshold: f64,
    ) -> Result<Self> {
        for (name, t) in [
            ("clear_threshold", clear_threshold),
            ("identity_threshold", identity_threshold),
        ] {
            if !(0.0..=1.0).contains(&t) {
                return Err(Error::InvalidInput(format!(
                    "{name} is an IoU from 0 to 1, not {t}"
                )));
            }
        }
        Ok(TrackingEval {
            config: Config {
                benchmark,
                geometry,
                clear_threshold,
                identity_threshold,
            },
            sequences: BTreeMap::new(),
            classes: BTreeMap::new(),
            uncounted: BTreeMap::new(),
            class_facts: BTreeMap::new(),
            sequence_frames: BTreeMap::new(),
            named_classes: false,
            kept_zero_marked: false,
            derived_boxes_from_masks: false,
            tao_sequences: BTreeMap::new(),
        })
    }

    /// The benchmark whose clean-up this run applies, if any.
    pub fn benchmark(&self) -> Option<Benchmark> {
        self.config.benchmark
    }

    /// The geometry representation (`box` or `mask`) used for matching.
    pub fn geometry(&self) -> TrackingGeometry {
        self.config.geometry
    }

    /// CLEAR's IoU threshold.
    pub fn clear_threshold(&self) -> f64 {
        self.config.clear_threshold
    }

    /// Identity's IoU threshold.
    pub fn identity_threshold(&self) -> f64 {
        self.config.identity_threshold
    }

    /// Evaluate one sequence and keep its result.
    ///
    /// `gt` and `pred` are MOTChallenge rows, row-major, `gt_ncols` and
    /// `pred_ncols` values to a row: `frame, id, x, y, w, h, conf, class,
    /// visibility`. Ground truth needs the first 8 with a benchmark and 6
    /// without; predictions need 6. A prediction row without a class column
    /// is a pedestrian. Frames count from 1 to `num_frames`. Empty rows are
    /// a side with no boxes, whatever the column count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `geometry` is [`TrackingGeometry::Mask`]
    /// or `benchmark` is [`Benchmark::Mots`], if `name` is already evaluated, if
    /// rows are malformed, or if benchmark validation fails. Nothing is kept on
    /// an error.
    pub fn update(
        &mut self,
        name: &str,
        gt: &[f64],
        gt_ncols: usize,
        pred: &[f64],
        pred_ncols: usize,
        num_frames: usize,
    ) -> Result<()> {
        if self.config.benchmark == Some(Benchmark::Tao) {
            return Err(Error::InvalidInput(
                "update() takes MOTChallenge box rows and cannot run with benchmark='TAO'; \
                 call update_sequence() or update_dataset()"
                    .into(),
            ));
        }
        if self.config.benchmark == Some(Benchmark::YouTubeVis) {
            return Err(Error::InvalidInput(
                "update() takes MOTChallenge box rows and cannot run with benchmark='YouTubeVIS'; \
                 load JSON with io.load_ytvis() and call update_sequence() or update_dataset()"
                    .into(),
            ));
        }
        if self.config.benchmark == Some(Benchmark::Mots) {
            return Err(Error::InvalidInput(
                "update() takes MOTChallenge box rows and cannot run with benchmark='MOTS'; \
                 call update_folders(), update_sequence(), or update_dataset()"
                    .into(),
            ));
        }
        if self.config.geometry == TrackingGeometry::Mask {
            return Err(Error::InvalidInput(
                "update() takes 2D box arrays and cannot run with geometry='mask'; \
                 call update_sequence(), update_dataset(), or update_folders('MOTS', ...)"
                    .into(),
            ));
        }
        self.check_new(name)?;
        let (result, kept_zero_marked) = self.config.evaluate(&SequenceRows {
            name,
            gt,
            gt_ncols,
            pred,
            pred_ncols,
            num_frames,
        })?;
        self.commit_unlabeled(vec![(
            name.to_owned(),
            num_frames,
            result,
            kept_zero_marked,
        )])
    }

    /// Evaluate every sequence of a benchmark laid out as TrackEval expects
    /// it, in parallel, and return how many there were.
    ///
    /// For `MOT15`..`MOT20` and `None`, sequence `s` is
    /// `{gt_folder}/{s}/gt/gt.txt`, its frame count the `seqLength` of
    /// `{gt_folder}/{s}/seqinfo.ini`, and its predictions `{pred_folder}/{s}.txt`.
    /// For `MOTS`, reads space-delimited 6-column RLE mask files.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `geometry == TrackingGeometry::Mask`
    /// with a benchmark other than [`Benchmark::Mots`], [`Error::Io`] on missing
    /// files, and [`Error::InvalidInput`] on malformed files or tracking data.
    /// Nothing is kept on an error.
    pub fn update_folders(
        &mut self,
        gt_folder: &Path,
        pred_folder: &Path,
        seqmap: Option<&Path>,
    ) -> Result<usize> {
        if self.config.benchmark == Some(Benchmark::Tao) {
            return Err(Error::InvalidInput(
                "update_folders() does not support benchmark='TAO'; \
                 load JSON with io.load_tao() and call update_dataset() or update_sequence()"
                    .into(),
            ));
        }
        if self.config.benchmark == Some(Benchmark::YouTubeVis) {
            return Err(Error::InvalidInput(
                "update_folders() does not support benchmark='YouTubeVIS'; \
                 load JSON with io.load_ytvis() and call update_dataset() or update_sequence()"
                    .into(),
            ));
        }
        if self.config.benchmark != Some(Benchmark::Mots)
            && self.config.geometry == TrackingGeometry::Mask
        {
            return Err(Error::InvalidInput(
                "update_folders() with geometry='mask' requires benchmark='MOTS'; \
                 MOT15-20 folders hold bounding boxes only"
                    .into(),
            ));
        }

        let sequences = folders::sequences(gt_folder, pred_folder, seqmap)?;
        for s in &sequences {
            self.check_new(&s.name)?;
        }
        let config = self.config;
        let n = sequences.len();

        if config.benchmark == Some(Benchmark::Mots) {
            let results: Vec<Result<(String, usize, TrackingResult, bool)>> = sequences
                .par_iter()
                .fork_safe()
                .map(|s| config.evaluate_mots_folder_seq(s))
                .collect();
            let results = results.into_iter().collect::<Result<Vec<_>>>()?;
            let batch = results
                .into_iter()
                .map(|(name, num_frames, result, derived)| SequenceOutcome {
                    name,
                    num_frames,
                    per_class: BTreeMap::from([(MOTS_PEDESTRIAN as u64, Ok(result))]),
                    kept_zero_marked: false,
                    derived_boxes_from_masks: derived,
                    tao_data: None,
                })
                .collect();
            let facts = class_facts(config.benchmark, &Classes::default(), None);
            self.commit(facts, batch)?;
            self.named_classes = true;
            return Ok(n);
        }

        let one = |s: &folders::SequenceFiles| {
            let gt = folders::read_rows_file(&s.gt, "ground-truth")?;
            let pred = folders::read_rows_file(&s.pred, "prediction")?;
            let num_frames = folders::seq_length(&s.seqinfo)?;
            let (res, kept_zm) = config.evaluate(&SequenceRows {
                name: &s.name,
                gt: &gt.values,
                gt_ncols: gt.ncols,
                pred: &pred.values,
                pred_ncols: pred.ncols,
                num_frames,
            })?;
            Ok((s.name.clone(), num_frames, res, kept_zm))
        };
        // Each sequence's result kept in order, so the error raised is the
        // first failing sequence's: collected straight into a `Result`, rayon
        // returns whichever worker fails first, and the kind varied from run
        // to run.
        let results: Vec<Result<(String, usize, TrackingResult, bool)>> =
            sequences.par_iter().fork_safe().map(one).collect();
        let results = results.into_iter().collect::<Result<Vec<_>>>()?;
        self.commit_unlabeled(results)?;
        Ok(n)
    }

    /// Evaluate a single [`Sequence`] against [`Predictions`].
    ///
    /// Predictions are matched to `gt` by `frame_ids` (1-based `1..=gt.num_frames`)
    /// or `image_ids` mapped through `gt.frames()`. If `pred` carries
    /// `sequence_names`, every entry must equal `gt.name()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `gt.name()` was already evaluated, if
    /// required geometry/tracking columns are missing or invalid, or if frame/track
    /// validation fails. Nothing is kept on an error.
    pub fn update_sequence(&mut self, gt: &Sequence, pred: &Predictions) -> Result<()> {
        self.check_new(gt.name())?;
        let pred_indices: Vec<usize> = (0..pred.len()).collect();
        let pred_frames = resolve_sequence_pred_frames(gt, pred)?;
        let (outcome, facts) = evaluate_typed_sequence(
            self.config,
            gt,
            pred,
            &pred_indices,
            &pred_frames,
            gt.classes(),
        )?;

        self.commit(facts, vec![outcome])?;
        self.named_classes = true;
        Ok(())
    }

    /// Evaluate all sequences in a sequence-backed [`Dataset`] in parallel against
    /// [`Predictions`].
    ///
    /// Predictions are routed to sequences by `(sequence_names, frame_ids)` when
    /// both columns are present (rows whose `sequence_name` is absent from `gt` are
    /// ignored), or by `image_ids` mapped through each sequence's frame images.
    /// Evaluation is atomic: if any sequence fails, nothing is committed and the
    /// error from the first failing sequence in sorted sequence-name order is
    /// returned.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `gt.sequences()` is empty, if any
    /// sequence name was already evaluated, if prediction routing columns are
    /// missing/inconsistent/unknown, or if any sequence fails validation.
    pub fn update_dataset(&mut self, gt: &Dataset, pred: &Predictions) -> Result<()> {
        let sequences = gt.sequences();
        if sequences.is_empty() {
            return Err(Error::InvalidInput(
                "dataset has no sequences; build one with Dataset.from_sequences() or hotcoco.io.load_mot/load_mots()".into(),
            ));
        }
        for seq in sequences {
            self.check_new(seq.name())?;
        }
        if self.config.benchmark == Some(Benchmark::Tao) {
            let mut seen_keys = FxHashSet::default();
            for seq in sequences {
                let key = tao_seq_key(seq.name());
                if !seen_keys.insert(key.clone()) {
                    return Err(Error::InvalidInput(format!(
                        "sequence {:?} collides with another sequence under normalized TAO key {key:?}",
                        seq.name()
                    )));
                }
            }
        }

        let RoutedPredictions {
            per_seq_indices,
            per_seq_frames,
        } = route_dataset_predictions(sequences, pred)?;

        // Evaluate in deterministic sorted sequence-name order so the first
        // failing sequence in name order deterministically wins on error.
        let mut order: Vec<usize> = (0..sequences.len()).collect();
        order.sort_by(|&a, &b| sequences[a].name().cmp(sequences[b].name()));

        let config = self.config;
        let results: Vec<Result<(SequenceOutcome, _)>> = order
            .par_iter()
            .fork_safe()
            .map(|&idx| {
                evaluate_typed_sequence(
                    config,
                    &sequences[idx],
                    pred,
                    &per_seq_indices[idx],
                    &per_seq_frames[idx],
                    sequences[idx].classes(),
                )
            })
            .collect();
        let mut facts = BTreeMap::new();
        let mut batch = Vec::with_capacity(results.len());
        for result in results {
            let (outcome, said) = result?;
            absorb_facts(&mut facts, said)?;
            batch.push(outcome);
        }

        if config.benchmark == Some(Benchmark::Tao) {
            let has_any_gt = self
                .class_facts
                .values()
                .chain(facts.values())
                .any(|c| c.has(Fact::GroundTruth));
            if !has_any_gt {
                return Err(Error::InvalidInput(
                    "TAO dataset has no ground-truth annotations to evaluate".into(),
                ));
            }
        }

        self.commit(facts, batch)?;
        self.named_classes = true;
        Ok(())
    }

    /// Commits sequences whose rows carry no class: `(name, frame count,
    /// result, kept a zero-confidence row)`.
    fn commit_unlabeled(
        &mut self,
        batch: Vec<(String, usize, TrackingResult, bool)>,
    ) -> Result<()> {
        if self.classes.is_empty() {
            for (name, num_frames, result, kept_zero_marked) in batch {
                self.kept_zero_marked |= kept_zero_marked;
                self.sequence_frames.insert(name.clone(), num_frames);
                self.sequences.insert(name, result);
            }
            return Ok(());
        }
        let cid = self.default_class();
        let batch = batch
            .into_iter()
            .map(
                |(name, num_frames, result, kept_zero_marked)| SequenceOutcome {
                    name,
                    num_frames,
                    per_class: BTreeMap::from([(cid, Ok(result))]),
                    kept_zero_marked,
                    derived_boxes_from_masks: false,
                    tao_data: None,
                },
            )
            .collect();
        self.commit(BTreeMap::from([(cid, ClassFacts::unlabeled())]), batch)
    }

    /// Commits evaluated sequences, with what they say about their classes.
    ///
    /// The one place the counted classes change: a class that starts to count
    /// takes the outcomes kept for it, and one that stops gives its results
    /// back. Nothing is kept on an error.
    fn commit(
        &mut self,
        said: BTreeMap<u64, ClassFacts>,
        batch: Vec<SequenceOutcome>,
    ) -> Result<()> {
        let default = self.default_class();
        let mut facts = self.class_facts.clone();
        if self.is_unlabeled_run() {
            absorb_facts(
                &mut facts,
                BTreeMap::from([(default, ClassFacts::unlabeled())]),
            )?;
        }
        absorb_facts(&mut facts, said)?;
        let counted = counted_classes(self.config.benchmark, &facts, default);

        let refuse = |outcome: Option<&ClassOutcome>| match outcome {
            Some(Err(message)) => Err(Error::InvalidInput(message.clone())),
            _ => Ok(()),
        };
        for item in &batch {
            for cid in &counted {
                refuse(item.per_class.get(cid))?;
            }
        }
        for cid in &counted {
            for outcome in self
                .uncounted
                .get(cid)
                .into_iter()
                .flat_map(BTreeMap::values)
            {
                refuse(Some(outcome))?;
            }
        }

        if self.is_unlabeled_run() {
            self.sequence_frames = self.frame_counts();
            self.classes.insert(default, self.sequences.clone());
        }
        self.class_facts = facts;
        let stopped: Vec<u64> = self
            .classes
            .keys()
            .copied()
            .filter(|cid| !counted.contains(cid))
            .collect();
        for cid in stopped {
            let results = self.classes.remove(&cid).unwrap_or_default();
            self.uncounted
                .entry(cid)
                .or_default()
                .extend(results.into_iter().map(|(seq, r)| (seq, Ok(r))));
        }
        for &cid in &counted {
            if self.classes.contains_key(&cid) {
                continue;
            }
            let mut kept = self.uncounted.remove(&cid).unwrap_or_default();
            let results = self
                .sequence_frames
                .iter()
                .map(|(seq, &n)| (seq.clone(), result_or_empty(kept.remove(seq), n)))
                .collect();
            self.classes.insert(cid, results);
        }
        for mut item in batch {
            self.kept_zero_marked |= item.kept_zero_marked;
            self.derived_boxes_from_masks |= item.derived_boxes_from_masks;
            for (cid, results) in &mut self.classes {
                let outcome = item.per_class.remove(cid);
                results.insert(item.name.clone(), result_or_empty(outcome, item.num_frames));
            }
            for (cid, outcome) in item.per_class {
                self.uncounted
                    .entry(cid)
                    .or_default()
                    .insert(item.name.clone(), outcome);
            }
            if let Some(tao_data) = item.tao_data {
                self.tao_sequences.insert(item.name.clone(), tao_data);
            }
            self.sequence_frames.insert(item.name, item.num_frames);
        }
        self.sync_single_class_sequences();
        Ok(())
    }

    /// Whether every sequence so far came from rows that carry no class.
    fn is_unlabeled_run(&self) -> bool {
        self.classes.is_empty() && !self.sequences.is_empty()
    }

    /// Every sequence's frame count. A pickle from 1.8 or earlier has them
    /// only in its results.
    fn frame_counts(&self) -> BTreeMap<String, usize> {
        let mut frames = self.sequence_frames.clone();
        for (seq, result) in &self.sequences {
            frames
                .entry(seq.clone())
                .or_insert_with(|| result.count.frames.unwrap_or(0) as usize);
        }
        frames
    }

    /// This evaluator's sequences as [`commit`](Self::commit) takes them.
    fn outcomes(&self) -> (BTreeMap<u64, ClassFacts>, Vec<SequenceOutcome>) {
        let default = self.default_class();
        let mut facts = self.class_facts.clone();
        if self.is_unlabeled_run() {
            facts.insert(default, ClassFacts::unlabeled());
        }
        let batch = self
            .frame_counts()
            .into_iter()
            .map(|(name, num_frames)| {
                let mut per_class: BTreeMap<u64, ClassOutcome> = BTreeMap::new();
                if self.is_unlabeled_run() {
                    per_class.extend(self.sequences.get(&name).map(|r| (default, Ok(r.clone()))));
                }
                for (&cid, results) in &self.classes {
                    per_class.extend(results.get(&name).map(|r| (cid, Ok(r.clone()))));
                }
                for (&cid, outcomes) in &self.uncounted {
                    per_class.extend(outcomes.get(&name).map(|o| (cid, o.clone())));
                }
                let tao_data = self.tao_sequences.get(&name).cloned();
                SequenceOutcome {
                    name,
                    num_frames,
                    per_class,
                    kept_zero_marked: self.kept_zero_marked,
                    derived_boxes_from_masks: self.derived_boxes_from_masks,
                    tao_data,
                }
            })
            .collect();
        (facts, batch)
    }

    /// The class that rows without one are filed under.
    fn default_class(&self) -> u64 {
        fixed_class(self.config.benchmark).unwrap_or(1)
    }

    /// The name class `cid` is reported under, before
    /// [`class_display_names`](Self::class_display_names) tells two apart.
    fn class_name(&self, cid: u64) -> String {
        let facts = self.class_facts.get(&cid);
        if let Some(name) = facts.and_then(|c| c.name.as_ref()) {
            name.clone()
        } else if fixed_class(self.config.benchmark).is_some() {
            "pedestrian".to_owned()
        } else if facts.is_some_and(|c| c.facts.iter().any(|&f| f != Fact::Unlabeled)) {
            placeholder_cat_name(cid)
        } else {
            "object".to_owned()
        }
    }

    fn sync_single_class_sequences(&mut self) {
        if self.classes.len() == 1 {
            let only = self.classes.values().next().expect("one class");
            self.sequences.clone_from(only);
        } else {
            self.sequences.clear();
        }
    }

    /// An error if a sequence of this name is already evaluated.
    fn check_new(&self, name: &str) -> Result<()> {
        if self.sequence_frames.contains_key(name) || self.sequences.contains_key(name) {
            return Err(Error::InvalidInput(format!(
                "sequence {name} was already evaluated; each sequence is added once"
            )));
        }
        if self.config.benchmark == Some(Benchmark::Tao) {
            let key = tao_seq_key(name);
            if let Some(existing) = self
                .sequence_frames
                .keys()
                .chain(self.sequences.keys())
                .find(|n| tao_seq_key(n) == key)
            {
                return Err(Error::InvalidInput(format!(
                    "sequence {name:?} collides with already evaluated sequence {existing:?} \
                     under normalized TAO key {key:?}"
                )));
            }
        }
        Ok(())
    }

    /// Whether any sequence has been evaluated.
    fn is_empty_eval(&self) -> bool {
        self.sequence_frames.is_empty() && self.sequences.is_empty()
    }

    /// Add another evaluator's sequences to this one — shards of a
    /// distributed run.
    ///
    /// The result is what one evaluator over all of the sequences gives: a
    /// class either side counts is counted on both, and a sequence without it
    /// gets the empty-sequence result there.
    ///
    /// # Errors
    ///
    /// If the two differ in benchmark, geometry, or thresholds, share a
    /// sequence name, or name one class differently, or if a class that now
    /// counts repeats a track id in a frame. Nothing is added on an error.
    pub fn merge(&mut self, other: &TrackingEval) -> Result<()> {
        if self.config != other.config {
            return Err(Error::InvalidInput(
                "cannot merge evaluators with different benchmark, geometry, or threshold settings"
                    .into(),
            ));
        }
        if let Some(name) = other
            .sequence_frames
            .keys()
            .chain(other.sequences.keys())
            .find(|n| self.sequence_frames.contains_key(*n) || self.sequences.contains_key(*n))
        {
            return Err(Error::InvalidInput(format!(
                "cannot merge: both evaluators have sequence {name}"
            )));
        }
        if self.config.benchmark == Some(Benchmark::Tao) {
            let existing_keys: FxHashMap<String, &str> = self
                .sequence_frames
                .keys()
                .chain(self.sequences.keys())
                .map(|n| (tao_seq_key(n), n.as_str()))
                .collect();
            if let Some(name) = other
                .sequence_frames
                .keys()
                .chain(other.sequences.keys())
                .find_map(|n| {
                    let key = tao_seq_key(n);
                    existing_keys.get(&key).map(|&existing| (n, existing, key))
                })
            {
                return Err(Error::InvalidInput(format!(
                    "cannot merge: sequence {:?} collides with {:?} under normalized TAO key {:?}",
                    name.0, name.1, name.2
                )));
            }
        }

        if self.classes.is_empty() && other.classes.is_empty() {
            self.sequences
                .extend(other.sequences.iter().map(|(k, v)| (k.clone(), v.clone())));
            for (k, &v) in &other.sequence_frames {
                self.sequence_frames.insert(k.clone(), v);
            }
            for (k, v) in &other.sequences {
                self.sequence_frames
                    .entry(k.clone())
                    .or_insert_with(|| v.count.frames.unwrap_or(0) as usize);
            }
            self.tao_sequences.extend(
                other
                    .tao_sequences
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone())),
            );
            if !other.class_facts.is_empty() {
                let mut merged_facts = self.class_facts.clone();
                absorb_facts(&mut merged_facts, other.class_facts.clone())?;
                self.class_facts = merged_facts;
            }
        } else {
            let (facts, batch) = other.outcomes();
            self.commit(facts, batch)?;
        }

        self.named_classes |= other.named_classes;
        self.kept_zero_marked |= other.kept_zero_marked;
        self.derived_boxes_from_masks |= other.derived_boxes_from_masks;
        Ok(())
    }

    /// Every sequence's own result, by name (for single-class runs).
    ///
    /// A sequence with no ground truth or no predictions left after clean-up
    /// has TrackEval's early-return row: CLEAR scores 0 but `MLR` 1,
    /// `CLR_Frames` 0, and `LocA` 1.
    pub fn sequence_results(&self) -> &BTreeMap<String, TrackingResult> {
        &self.sequences
    }

    /// Whether a sequence named `name` has been evaluated.
    pub fn has_sequence(&self, name: &str) -> bool {
        self.sequence_frames.contains_key(name) || self.sequences.contains_key(name)
    }

    /// Per-threshold HOTA curves for sequence `name` (macro-averaged across
    /// classes on multi-class runs), or `Ok(None)` when `name` was not evaluated.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] before any sequence is added.
    pub fn sequence_curves(&self, name: &str) -> Result<Option<BTreeMap<String, Vec<f64>>>> {
        if self.is_empty_eval() {
            return Err(Error::InvalidState(
                "add a sequence with update(), update_folders(), update_sequence(), or update_dataset() before reading results".into(),
            ));
        }
        if self.config.benchmark == Some(Benchmark::Tao) && self.classes.is_empty() {
            return Err(Error::InvalidState(
                "TAO run has no ground-truth annotations to evaluate".into(),
            ));
        }
        if self.classes.len() <= 1 {
            return Ok(self.sequences.get(name).map(TrackingResult::curves));
        }
        if !self.sequence_frames.contains_key(name) {
            return Ok(None);
        }
        let per_class_seq: Vec<&TrackingResult> = self
            .classes
            .values()
            .filter_map(|results| results.get(name))
            .collect();
        Ok(Some(combine_curves_across_classes(&per_class_seq)))
    }

    /// The combined result, TrackEval's `COMBINED_SEQ` (single-class runs).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] before any sequence is added, or on multi-class
    /// runs (use [`per_class_results`](Self::per_class_results) or
    /// [`report`](Self::report)).
    pub fn results(&self) -> Result<TrackingResult> {
        if self.is_empty_eval() {
            return Err(Error::InvalidState(
                "add a sequence with update(), update_folders(), update_sequence(), or update_dataset() before reading results".into(),
            ));
        }
        if self.config.benchmark == Some(Benchmark::Tao) && self.classes.is_empty() {
            return Err(Error::InvalidState(
                "TAO run has no ground-truth annotations to evaluate".into(),
            ));
        }
        if self.classes.len() > 1 {
            return Err(Error::InvalidState(
                "multi-class run has no single TrackingResult; use per_class_results() or report()"
                    .into(),
            ));
        }
        Ok(TrackingResult::combine(self.sequences.values()))
    }

    /// Per-class combined [`TrackingResult`]s across all evaluated sequences,
    /// keyed by category id (`(class_name, TrackingResult)`).
    pub fn per_class_results(&self) -> BTreeMap<u64, (String, TrackingResult)> {
        if self.is_empty_eval()
            || (self.config.benchmark == Some(Benchmark::Tao) && self.classes.is_empty())
        {
            return BTreeMap::new();
        }
        if self.classes.is_empty() {
            let cid = self.default_class();
            let combined = TrackingResult::combine(self.sequences.values());
            return BTreeMap::from([(cid, (self.class_name(cid), combined))]);
        }
        self.classes
            .iter()
            .map(|(&id, results)| {
                let combined = TrackingResult::combine(results.values());
                (id, (self.class_name(id), combined))
            })
            .collect()
    }

    /// Whether two evaluated classes share the same display name.
    pub fn has_duplicate_class_names(&self) -> bool {
        let mut seen = FxHashSet::default();
        self.classes
            .keys()
            .any(|&id| !seen.insert(self.class_name(id)))
    }

    /// The combined result's [`METRIC_NAMES`] values (single-class runs).
    ///
    /// # Errors
    ///
    /// As [`results`](Self::results).
    pub fn stats(&self) -> Result<[f64; 44]> {
        Ok(self.results()?.stats())
    }

    /// The combined result's per-threshold curves (single-class runs); see
    /// [`TrackingResult::curves`].
    ///
    /// # Errors
    ///
    /// As [`results`](Self::results).
    pub fn curves(&self) -> Result<BTreeMap<String, Vec<f64>>> {
        Ok(self.results()?.curves())
    }

    /// Ways this run departs from what TrackEval would compute.
    pub fn reference_deviations(&self) -> Vec<String> {
        let mut devs = Vec::new();
        if self.kept_zero_marked {
            devs.push(
                "benchmark is None, so ground-truth rows whose confidence is 0 were evaluated; \
                 TrackEval drops them even with its clean-up off"
                    .into(),
            );
        }
        if self.derived_boxes_from_masks
            || (self.config.benchmark == Some(Benchmark::Mots)
                && self.config.geometry == TrackingGeometry::Box)
        {
            devs.push(
                "MOTS benchmark evaluated with bounding-box geometry derived from masks; \
                 TrackEval MOTSChallenge evaluates pixel masks"
                    .into(),
            );
        }
        if matches!(
            self.config.benchmark,
            Some(Benchmark::Mot15 | Benchmark::Mot16 | Benchmark::Mot17 | Benchmark::Mot20)
        ) && self.config.geometry == TrackingGeometry::Mask
        {
            devs.push(
                "MOT15-20 benchmark evaluated with mask geometry instead of 2D boxes; \
                 TrackEval evaluates MOTChallenge on 2D boxes only"
                    .into(),
            );
        }
        if self.classes.len() > 1 && !has_track_map(self.config.benchmark) {
            devs.push(
                "multi-class runs macro-average rates across classes in top-level metrics and \
                 curves; TrackEval evaluates each class independently \
                 (should_classes_combine=False)"
                    .into(),
            );
        }
        devs
    }

    /// `ParityVerified` unless [`reference_deviations`](Self::reference_deviations)
    /// has an entry.
    pub fn provenance(&self) -> Provenance {
        if self.reference_deviations().is_empty() {
            Provenance::ParityVerified
        } else {
            Provenance::Extension
        }
    }

    /// Disambiguated class display names (`"{name} (id={id})"` when duplicate names occur).
    fn class_display_names(&self) -> BTreeMap<u64, String> {
        let names: BTreeMap<u64, String> = self
            .classes
            .keys()
            .map(|&id| (id, self.class_name(id)))
            .collect();
        let mut counts: FxHashMap<&str, usize> = FxHashMap::default();
        for name in names.values() {
            *counts.entry(name.as_str()).or_default() += 1;
        }
        names
            .iter()
            .map(|(&id, name)| {
                let display = if counts[name.as_str()] > 1 {
                    format!("{name} (id={id})")
                } else {
                    name.clone()
                };
                (id, display)
            })
            .collect()
    }

    /// The summary as lines: TrackEval's HOTA, CLEAR, Identity, and Count
    /// tables, a row per sequence and a `COMBINED` row, scores in percent.
    /// Multi-class runs emit one `[class_name]` block per class.
    /// Empty before any sequence is added.
    pub fn summarize_lines(&self) -> Vec<String> {
        if self.is_empty_eval() {
            return Vec::new();
        }
        if self.classes.len() <= 1 {
            let combined = TrackingResult::combine(self.sequences.values());
            return format_summary_tables(&self.sequences, &combined);
        }
        let names = self.class_display_names();
        let mut out = Vec::new();
        for (cid, results) in &self.classes {
            let cname = &names[cid];
            out.push(format!("[{cname}]"));
            let combined = TrackingResult::combine(results.values());
            out.extend(format_summary_tables(results, &combined));
            out.push(String::new());
        }
        out.pop();
        out
    }

    /// Print [`summarize_lines`](Self::summarize_lines).
    pub fn summarize(&self) {
        for line in self.summarize_lines() {
            println!("{line}");
        }
    }

    /// `TrackMAP` of each counted class over `seqs`, once per cap on the
    /// prediction tracks a sequence keeps (`0` for no cap). The order of `seqs`
    /// decides ties between equal scores, so each benchmark gives its own.
    fn track_map_per_class<const N: usize>(
        &self,
        seqs: &[&TaoSeqData],
        use_time_ranges: bool,
        use_crowd: bool,
        caps: [usize; N],
    ) -> BTreeMap<u64, [TrackMapResult; N]> {
        let mut per_class = BTreeMap::new();
        for &cid in self.classes.keys() {
            let classes: Vec<&TaoClassSeqData> = seqs
                .iter()
                .filter_map(|seq| seq.classes.get(&cid))
                .collect();
            let inputs: Vec<TrackMapSeqInput<'_>> = classes.iter().map(|c| c.input()).collect();
            let crowd: Vec<&[bool]> = if use_crowd {
                classes.iter().map(|c| c.gt_crowd.as_slice()).collect()
            } else {
                Vec::new()
            };
            let gt_iscrowd = use_crowd.then_some(crowd.as_slice());
            let results =
                track_map::evaluate_class_with_caps(&inputs, gt_iscrowd, use_time_ranges, caps);
            per_class.insert(cid, results);
        }
        per_class
    }

    /// Adds the benchmark's `TrackMAP` metrics to `report`, if it has any.
    fn attach_track_map(&self, report: EvalReport, names: &BTreeMap<u64, String>) -> EvalReport {
        match self.config.benchmark {
            Some(Benchmark::Tao) => self.attach_tao_metrics(report, names),
            Some(Benchmark::YouTubeVis) => self.attach_ytvis_metrics(report, names),
            Some(
                Benchmark::Mot15
                | Benchmark::Mot16
                | Benchmark::Mot17
                | Benchmark::Mot20
                | Benchmark::Mots,
            )
            | None => report,
        }
    }

    /// Inserts YouTube-VIS `TrackAP`, `TrackAP50`, `TrackAP75`, `TrackAPs`,
    /// `TrackAPm`, `TrackAPl`, `TrackAR1`, and `TrackAR10` into `report`.
    /// Headline `Report.metrics` pass through [`crate::metrics::computed`] so
    /// `-1.0` sentinels serialize as `None` / `null`; uncomputed entries are
    /// omitted from `per_class`.
    fn attach_ytvis_metrics(
        &self,
        mut report: EvalReport,
        names: &BTreeMap<u64, String>,
    ) -> EvalReport {
        let values = |[ap, ar1, ar10]: &[TrackMapResult; 3]| {
            [
                ("TrackAP", ap.track_ap()),
                ("TrackAP50", ap.track_ap50()),
                ("TrackAP75", ap.track_ap75()),
                ("TrackAPs", ap.track_ap_small()),
                ("TrackAPm", ap.track_ap_medium()),
                ("TrackAPl", ap.track_ap_large()),
                ("TrackAR1", ar1.track_ar()),
                ("TrackAR10", ar10.track_ar()),
            ]
        };

        // The map is keyed by sequence name, so this is name order.
        let seqs: Vec<&TaoSeqData> = self.tao_sequences.values().collect();
        let per_class = self.track_map_per_class(&seqs, false, true, [0, 1, 10]);
        let combined =
            std::array::from_fn(|i| TrackMapResult::combine(per_class.values().map(|r| &r[i])));
        report = report
            .with_metrics(values(&combined).map(|(key, v)| (key, crate::metrics::computed(v))));
        for (cid, results) in &per_class {
            for (key, v) in values(results) {
                if crate::metrics::is_computed(v) {
                    report = report.with_class_metric(names[cid].clone(), key, v);
                }
            }
        }
        append_track_map_summary(&mut report);
        report
    }

    /// Inserts `TrackAP`, `TrackAP50`, `TrackAP75`, and (when present)
    /// `TrackAPr`/`TrackAPc`/`TrackAPf` into a report; uncomputed entries are
    /// omitted from `per_class`.
    fn attach_tao_metrics(
        &self,
        mut report: EvalReport,
        names: &BTreeMap<u64, String>,
    ) -> EvalReport {
        let values = |map: &TrackMapResult| {
            [
                ("TrackAP", map.track_ap()),
                ("TrackAP50", map.track_ap50()),
                ("TrackAP75", map.track_ap75()),
            ]
        };

        // TrackEval orders TAO sequences by their file names.
        let mut by_key: Vec<(String, &TaoSeqData)> = self
            .tao_sequences
            .iter()
            .map(|(name, data)| (tao_seq_key(name), data))
            .collect();
        by_key.sort_by(|(a, _), (b, _)| a.cmp(b));
        let seqs: Vec<&TaoSeqData> = by_key.into_iter().map(|(_, data)| data).collect();
        let per_class = self.track_map_per_class(&seqs, true, false, [0]);

        let combined = TrackMapResult::combine(per_class.values().map(|[map]| map));
        report = report.with_metrics(values(&combined));
        for (cid, [map]) in &per_class {
            for (key, v) in values(map) {
                if crate::metrics::is_computed(v) {
                    report = report.with_class_metric(names[cid].clone(), key, v);
                }
            }
        }
        for (bucket, key) in [("r", "TrackAPr"), ("c", "TrackAPc"), ("f", "TrackAPf")] {
            let vals: Vec<f64> = per_class
                .iter()
                .filter(|(cid, _)| {
                    self.class_facts
                        .get(cid)
                        .and_then(|f| f.frequency.as_deref())
                        == Some(bucket)
                })
                .map(|(_, [map])| map.track_ap())
                .collect();
            if !vals.is_empty() {
                let mean = pairwise_sum(&vals) / vals.len() as f64;
                report = report.with_metrics([(key, mean)]);
            }
        }
        append_track_map_summary(&mut report);
        report
    }

    /// The run as an [`EvalReport`]: the combined [`METRIC_NAMES`] values,
    /// per-class breakdowns, each sequence's under its name in `per_group`,
    /// and the per-threshold curves with their `"alphas"` axis.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] before any sequence is added.
    pub fn report(&self) -> Result<EvalReport> {
        if self.is_empty_eval() {
            return Err(Error::InvalidState(
                "add a sequence with update(), update_folders(), update_sequence(), or update_dataset() before reading results".into(),
            ));
        }

        let is_tao = self.config.benchmark == Some(Benchmark::Tao);
        let has_track_map = has_track_map(self.config.benchmark);
        if is_tao && self.classes.is_empty() {
            return Err(Error::InvalidState(
                "TAO run has no ground-truth annotations to evaluate".into(),
            ));
        }

        let named = |stats: [f64; 44]| METRIC_NAMES.into_iter().zip(stats);
        let group_key = |seq: &str| {
            if is_tao {
                tao_seq_key(seq)
            } else {
                seq.to_owned()
            }
        };

        if self.classes.len() <= 1 {
            let combined = TrackingResult::combine(self.sequences.values());
            let mut params = serde_json::json!({
                "benchmark": self.config.benchmark,
                "clear_threshold": self.config.clear_threshold,
                "identity_threshold": self.config.identity_threshold,
                "n_sequences": self.sequences.len(),
                "num_alphas": NUM_ALPHAS,
            });
            if self.config.geometry != TrackingGeometry::Box
                || matches!(
                    self.config.benchmark,
                    Some(Benchmark::Mots | Benchmark::Tao | Benchmark::YouTubeVis)
                )
            {
                params["geometry"] = serde_json::json!(self.config.geometry.as_str());
            }

            let mut report = EvalReport::new("tracking", self.provenance())
                .with_metrics(named(combined.stats()))
                .with_deviations(self.reference_deviations())
                .with_summary(self.summarize_lines())
                .with_params(params);

            if self.named_classes
                && let Some(&only) = self.classes.keys().next()
            {
                for (metric, v) in named(combined.stats()) {
                    report = report.with_class_metric(self.class_name(only), metric, v);
                }
            }

            for (name, values) in combined.curves() {
                report = report.with_curve(name, values);
            }
            for (seq, r) in &self.sequences {
                let group_key = group_key(seq);
                for (metric, v) in named(r.stats()) {
                    report = report.with_group_metric(group_key.clone(), metric, v);
                }
                if let Some(frames) = r.count.frames {
                    report = report.with_group_metric(group_key, "Frames", frames as f64);
                }
            }
            return Ok(self.attach_track_map(report, &self.class_display_names()));
        }

        // Multi-class aggregation: macro-average rates across classes, sum
        // object/ID counts, and record per-class combined metrics.
        let names = self.class_display_names();
        let per_class_combined: Vec<(String, TrackingResult)> = self
            .classes
            .iter()
            .map(|(cid, results)| {
                (
                    names[cid].clone(),
                    TrackingResult::combine(results.values()),
                )
            })
            .collect();

        let class_stats: Vec<[f64; 44]> =
            per_class_combined.iter().map(|(_, r)| r.stats()).collect();
        let seq_clr_frames: BTreeMap<&str, u64> = self
            .sequence_frames
            .keys()
            .map(|seq| {
                let iter = self
                    .classes
                    .values()
                    .filter_map(|results| results.get(seq))
                    .map(|r| r.clear.counts.frames);
                let f = if has_track_map {
                    iter.sum()
                } else {
                    iter.max().unwrap_or(0)
                };
                (seq.as_str(), f)
            })
            .collect();
        let total_clr_frames: u64 = seq_clr_frames.values().sum();
        let class_refs: Vec<&TrackingResult> = per_class_combined.iter().map(|(_, r)| r).collect();
        let combined_curves = combine_curves_across_classes(&class_refs);
        let mut top_stats =
            aggregate_multi_class_stats(&class_stats, total_clr_frames, has_track_map);
        if has_track_map {
            override_hota_curve_means(&mut top_stats, &combined_curves);
        }

        let params = serde_json::json!({
            "benchmark": self.config.benchmark,
            "geometry": self.config.geometry.as_str(),
            "clear_threshold": self.config.clear_threshold,
            "identity_threshold": self.config.identity_threshold,
            "n_sequences": self.sequence_frames.len(),
            "n_classes": self.classes.len(),
            "num_alphas": NUM_ALPHAS,
        });

        let mut report = EvalReport::new("tracking", self.provenance())
            .with_metrics(named(top_stats))
            .with_deviations(self.reference_deviations())
            .with_summary(self.summarize_lines())
            .with_params(params);

        for (cname, res) in &per_class_combined {
            for (metric, v) in named(res.stats()) {
                report = report.with_class_metric(cname.clone(), metric, v);
            }
        }

        for (name, values) in combined_curves {
            report = report.with_curve(name, values);
        }

        for (seq, &nf) in &self.sequence_frames {
            let per_class_seq: Vec<[f64; 44]> = self
                .classes
                .values()
                .filter_map(|results| results.get(seq).map(TrackingResult::stats))
                .collect();
            let seq_stats = aggregate_multi_class_stats(
                &per_class_seq,
                seq_clr_frames.get(seq.as_str()).copied().unwrap_or(0),
                has_track_map,
            );
            let group_key = group_key(seq);
            for (metric, v) in named(seq_stats) {
                report = report.with_group_metric(group_key.clone(), metric, v);
            }
            report = report.with_group_metric(group_key, "Frames", nf as f64);
        }

        Ok(self.attach_track_map(report, &names))
    }
}

const TRACK_MAP_SUMMARY_KEYS: [&str; 11] = [
    "TrackAP",
    "TrackAP50",
    "TrackAP75",
    "TrackAPr",
    "TrackAPc",
    "TrackAPf",
    "TrackAPs",
    "TrackAPm",
    "TrackAPl",
    "TrackAR1",
    "TrackAR10",
];

fn append_track_map_summary(report: &mut EvalReport) {
    let rows: Vec<String> = TRACK_MAP_SUMMARY_KEYS
        .iter()
        .filter_map(|&k| {
            let opt = report.metrics.get(k)?;
            let val = match opt {
                Some(v) if crate::metrics::is_computed(*v) => format!("{:>8.3}", 100.0 * v),
                _ => format!("{:>8}", "n/a"),
            };
            Some(format!("  {k:<11}{val}"))
        })
        .collect();
    if rows.is_empty() {
        return;
    }
    report.summary.push(String::new());
    report.summary.push("TrackMAP".to_owned());
    report.summary.extend(rows);
}

/// Formats TrackEval's 4 summary tables for one sequence map and its `COMBINED` row.
fn format_summary_tables(
    sequences: &BTreeMap<String, TrackingResult>,
    combined: &TrackingResult,
) -> Vec<String> {
    let width = sequences
        .keys()
        .map(|n| n.chars().count())
        .max()
        .unwrap_or(0)
        .max(10)
        + 2;
    let rows: Vec<(&str, [f64; 44])> = sequences
        .iter()
        .map(|(n, r)| (n.as_str(), r.stats()))
        .chain(std::iter::once(("COMBINED", combined.stats())))
        .collect();
    let mut out = Vec::new();
    for (table, fields) in SUMMARY_TABLES {
        let columns: Vec<(usize, usize)> = fields
            .iter()
            .map(|f| {
                let k = METRIC_NAMES
                    .iter()
                    .position(|m| m == f)
                    .expect("a metric name");
                (k, f.len().max(8) + 1)
            })
            .collect();
        let header: Vec<String> = fields
            .iter()
            .zip(&columns)
            .map(|(f, &(_, w))| format!("{f:>w$}"))
            .collect();
        out.push(format!("{table:<width$}{}", header.concat()));
        for (name, stats) in &rows {
            let cells: Vec<String> = fields
                .iter()
                .zip(&columns)
                .map(|(f, &(k, w))| {
                    if is_count(f) {
                        format!("{:>w$}", stats[k] as u64)
                    } else {
                        format!("{:>w$.3}", 100.0 * stats[k])
                    }
                })
                .collect();
            out.push(format!("{name:<width$}{}", cells.concat()));
        }
        out.push(String::new());
    }
    out.pop();
    out
}

/// Replaces the 9 HOTA scalar means with `mean_over_alphas` of the combined
/// curves so they match `np.mean(curve)` bit-for-bit.
fn override_hota_curve_means(stats: &mut [f64; 44], curves: &BTreeMap<String, Vec<f64>>) {
    for (k, name) in METRIC_NAMES.iter().enumerate() {
        if matches!(
            *name,
            "HOTA" | "DetA" | "AssA" | "DetRe" | "DetPr" | "AssRe" | "AssPr" | "LocA" | "OWTA"
        ) && let Some(vals) = curves.get(*name)
            && let Ok(arr) = <&[f64; NUM_ALPHAS]>::try_from(vals.as_slice())
        {
            stats[k] = mean_over_alphas(arr);
        }
    }
}

/// Macro-averages rates and sums additive counts across `class_stats`.
/// For non-TAO benchmarks `MOTP_sum` is summed; for `TAO` it is macro-averaged
/// to match TrackEval's `CLEAR.combine_classes_class_averaged`.
fn aggregate_multi_class_stats(
    class_stats: &[[f64; 44]],
    clr_frames: u64,
    is_tao: bool,
) -> [f64; 44] {
    let mut out = [0.0f64; 44];
    let n = class_stats.len() as f64;
    for (k, name) in METRIC_NAMES.iter().enumerate() {
        if *name == "CLR_Frames" {
            out[k] = clr_frames as f64;
        } else if is_summed_count(name) || (!is_tao && *name == "MOTP_sum") {
            out[k] = class_stats.iter().map(|s| s[k]).sum();
        } else if n > 0.0 {
            out[k] = class_stats.iter().map(|s| s[k]).sum::<f64>() / n;
        }
    }
    out
}

/// Combines per-threshold curves across classes: macro-average rates, sum
/// `HOTA_TP`/`HOTA_FN`/`HOTA_FP`.
fn combine_curves_across_classes(results: &[&TrackingResult]) -> BTreeMap<String, Vec<f64>> {
    let n = results.len() as f64;
    let mut out = BTreeMap::new();
    out.insert("alphas".to_owned(), hota_alphas().to_vec());
    if results.is_empty() {
        return out;
    }
    let mut hota = [0.0f64; NUM_ALPHAS];
    let mut det_a = [0.0f64; NUM_ALPHAS];
    let mut ass_a = [0.0f64; NUM_ALPHAS];
    let mut det_re = [0.0f64; NUM_ALPHAS];
    let mut det_pr = [0.0f64; NUM_ALPHAS];
    let mut ass_re = [0.0f64; NUM_ALPHAS];
    let mut ass_pr = [0.0f64; NUM_ALPHAS];
    let mut loc_a = [0.0f64; NUM_ALPHAS];
    let mut owta = [0.0f64; NUM_ALPHAS];
    let mut tp = [0.0f64; NUM_ALPHAS];
    let mut fn_ = [0.0f64; NUM_ALPHAS];
    let mut fp = [0.0f64; NUM_ALPHAS];
    for r in results {
        let h = &r.hota;
        for i in 0..NUM_ALPHAS {
            hota[i] += h.hota[i];
            det_a[i] += h.det_a[i];
            ass_a[i] += h.ass_a[i];
            det_re[i] += h.det_re[i];
            det_pr[i] += h.det_pr[i];
            ass_re[i] += h.ass_re[i];
            ass_pr[i] += h.ass_pr[i];
            loc_a[i] += h.loc_a[i];
            owta[i] += h.owta[i];
            tp[i] += h.tp[i] as f64;
            fn_[i] += h.fn_[i] as f64;
            fp[i] += h.fp[i] as f64;
        }
    }
    for (name, arr) in [
        ("HOTA", hota),
        ("DetA", det_a),
        ("AssA", ass_a),
        ("DetRe", det_re),
        ("DetPr", det_pr),
        ("AssRe", ass_re),
        ("AssPr", ass_pr),
        ("LocA", loc_a),
        ("OWTA", owta),
    ] {
        out.insert(name.to_owned(), arr.iter().map(|v| v / n).collect());
    }
    out.insert("HOTA_TP".to_owned(), tp.to_vec());
    out.insert("HOTA_FN".to_owned(), fn_.to_vec());
    out.insert("HOTA_FP".to_owned(), fp.to_vec());
    out
}

/// The predictions' `sequence_id` column, when there is one. Every row must
/// have a value.
fn pred_sequence_ids(pred: &Predictions) -> Result<Option<&[u64]>> {
    let Some(entry) = pred.column(cols::SEQUENCE_ID) else {
        return Ok(None);
    };
    let ColumnData::U64(ids) = &entry.data else {
        return Err(Error::InvalidInput(
            "predictions sequence_ids column must hold unsigned integers".into(),
        ));
    };
    if let Some(i) = (0..pred.len()).find(|&i| entry.is_missing(i)) {
        return Err(Error::InvalidInput(format!(
            "prediction row {i} is missing sequence_id"
        )));
    }
    Ok(Some(ids))
}

/// Resolves 0-based frame indices for `update_sequence(gt, pred)`.
fn resolve_sequence_pred_frames(gt: &Sequence, pred: &Predictions) -> Result<Vec<usize>> {
    if pred.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(seq_names) = pred.sequence_names()
        && let Some((i, bad)) = seq_names.iter().enumerate().find(|(_, s)| *s != gt.name())
    {
        return Err(Error::InvalidInput(format!(
            "prediction row {i}: sequence_name {bad:?} does not match sequence {:?}",
            gt.name()
        )));
    }
    if let Some(sids) = pred_sequence_ids(pred)?
        && let Some((i, sid)) = sids.iter().enumerate().find(|&(_, &sid)| sid != gt.id())
    {
        return Err(Error::InvalidInput(format!(
            "prediction row {i}: sequence_id {sid} does not match sequence id {} ({:?})",
            gt.id(),
            gt.name()
        )));
    }
    let frame_entry = pred.column(cols::FRAME_ID);
    let image_ids = pred.image_ids();
    let frame_by_image: FxHashMap<u64, u64> = if image_ids.is_some() {
        gt.frames()
            .iter()
            .enumerate()
            .map(|(idx, img)| (img.id(), idx as u64 + 1))
            .collect()
    } else {
        FxHashMap::default()
    };

    let frame_ids = match frame_entry {
        Some(entry) => {
            let ColumnData::U64(v) = &entry.data else {
                return Err(Error::InvalidInput(
                    "predictions frame_ids column must hold unsigned integers".into(),
                ));
            };
            if let Some(i) = (0..pred.len()).find(|&i| entry.is_missing(i)) {
                return Err(Error::InvalidInput(format!(
                    "prediction row {i} is missing frame_id"
                )));
            }
            Some(v.as_slice())
        }
        None => None,
    };

    if frame_ids.is_none() && image_ids.is_none() {
        return Err(Error::InvalidInput(format!(
            "sequence {}: predictions must carry frame_ids or image_ids",
            gt.name()
        )));
    }

    let num_frames = gt.num_frames() as u64;
    let mut out = Vec::with_capacity(pred.len());
    for i in 0..pred.len() {
        let f = match (frame_ids, image_ids) {
            (Some(fids), Some(iids)) => {
                let f = fids[i];
                if f < 1 || f > num_frames {
                    return Err(Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: frame_id {f} is out of range 1..={num_frames}",
                        gt.name()
                    )));
                }
                let mapped = frame_by_image.get(&iids[i]).copied().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: unknown image_id {}",
                        gt.name(),
                        iids[i]
                    ))
                })?;
                if mapped != f {
                    return Err(Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: frame_id {f} disagrees with image_id {} (frame {mapped})",
                        gt.name(),
                        iids[i]
                    )));
                }
                f
            }
            (Some(fids), None) => {
                let f = fids[i];
                if f < 1 || f > num_frames {
                    return Err(Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: frame_id {f} is out of range 1..={num_frames}",
                        gt.name()
                    )));
                }
                f
            }
            (None, Some(iids)) => frame_by_image.get(&iids[i]).copied().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "sequence {}: prediction row {i}: unknown image_id {}",
                    gt.name(),
                    iids[i]
                ))
            })?,
            (None, None) => unreachable!(),
        };
        out.push(f as usize - 1);
    }
    Ok(out)
}

struct RoutedPredictions {
    per_seq_indices: Vec<Vec<usize>>,
    per_seq_frames: Vec<Vec<usize>>,
}

/// Routes `pred` rows across `sequences`, returning per-sequence row indices and
/// 0-based frame indices.
fn route_dataset_predictions(
    sequences: &[Sequence],
    pred: &Predictions,
) -> Result<RoutedPredictions> {
    let mut per_seq_indices = vec![Vec::new(); sequences.len()];
    let mut per_seq_frames = vec![Vec::new(); sequences.len()];
    if pred.is_empty() {
        return Ok(RoutedPredictions {
            per_seq_indices,
            per_seq_frames,
        });
    }

    let image_ids = pred.image_ids();
    let mut seq_by_name: FxHashMap<&str, usize> = FxHashMap::default();
    let mut frame_by_image: FxHashMap<u64, (usize, u64)> = FxHashMap::default();
    for (seq_idx, seq) in sequences.iter().enumerate() {
        seq_by_name.insert(seq.name(), seq_idx);
        if image_ids.is_some() {
            for (f_idx, img) in seq.frames().iter().enumerate() {
                frame_by_image.insert(img.id(), (seq_idx, f_idx as u64 + 1));
            }
        }
    }

    let seq_names = pred.sequence_names();
    let seq_ids = pred_sequence_ids(pred)?;
    let frame_ids = match pred.column(cols::FRAME_ID) {
        Some(entry) => {
            let ColumnData::U64(v) = &entry.data else {
                return Err(Error::InvalidInput(
                    "predictions frame_ids column must hold unsigned integers".into(),
                ));
            };
            if let Some(i) = (0..pred.len()).find(|&i| entry.is_missing(i)) {
                return Err(Error::InvalidInput(format!(
                    "prediction row {i} is missing frame_id"
                )));
            }
            Some(v.as_slice())
        }
        None => None,
    };

    if let (Some(snames), Some(fids)) = (seq_names, frame_ids) {
        for i in 0..pred.len() {
            let sname = &snames[i];
            let Some(&seq_idx) = seq_by_name.get(sname.as_str()) else {
                // Consistent with update_folders ignoring extra tracker files.
                continue;
            };
            let seq = &sequences[seq_idx];
            if let Some(sids) = seq_ids
                && sids[i] != seq.id()
            {
                return Err(Error::InvalidInput(format!(
                    "prediction row {i}: sequence_id {} disagrees with sequence_name {:?} (id {})",
                    sids[i],
                    sname,
                    seq.id()
                )));
            }
            let f = fids[i];
            if f < 1 || f > seq.num_frames() as u64 {
                return Err(Error::InvalidInput(format!(
                    "sequence {}: prediction row {i}: frame_id {f} is out of range 1..={}",
                    seq.name(),
                    seq.num_frames()
                )));
            }
            if let Some(iids) = image_ids {
                let mapped = frame_by_image.get(&iids[i]).copied().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: unknown image_id {}",
                        seq.name(),
                        iids[i]
                    ))
                })?;
                if mapped != (seq_idx, f) {
                    return Err(Error::InvalidInput(format!(
                        "sequence {}: prediction row {i}: image_id {} does not match frame_id {f}",
                        seq.name(),
                        iids[i]
                    )));
                }
            }
            per_seq_indices[seq_idx].push(i);
            per_seq_frames[seq_idx].push(f as usize - 1);
        }
        return Ok(RoutedPredictions {
            per_seq_indices,
            per_seq_frames,
        });
    }

    if let Some(iids) = image_ids {
        for i in 0..pred.len() {
            let (seq_idx, mapped_frame) =
                frame_by_image.get(&iids[i]).copied().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "prediction row {i}: unknown image_id {} not in dataset",
                        iids[i]
                    ))
                })?;
            let seq = &sequences[seq_idx];
            if let Some(fids) = frame_ids
                && fids[i] != mapped_frame
            {
                return Err(Error::InvalidInput(format!(
                    "sequence {}: prediction row {i}: frame_id {} disagrees with image_id {} (frame {mapped_frame})",
                    seq.name(),
                    fids[i],
                    iids[i]
                )));
            }
            if let Some(snames) = seq_names
                && snames[i] != seq.name()
            {
                return Err(Error::InvalidInput(format!(
                    "prediction row {i}: sequence_name {:?} disagrees with image_id {} (sequence {:?})",
                    snames[i],
                    iids[i],
                    seq.name()
                )));
            }
            if let Some(sids) = seq_ids
                && sids[i] != seq.id()
            {
                return Err(Error::InvalidInput(format!(
                    "prediction row {i}: sequence_id {} disagrees with image_id {} (sequence {:?}, id {})",
                    sids[i],
                    iids[i],
                    seq.name(),
                    seq.id()
                )));
            }
            per_seq_indices[seq_idx].push(i);
            per_seq_frames[seq_idx].push(mapped_frame as usize - 1);
        }
        return Ok(RoutedPredictions {
            per_seq_indices,
            per_seq_frames,
        });
    }

    if let (Some(sids), Some(fids)) = (seq_ids, frame_ids) {
        let seq_by_id: FxHashMap<u64, usize> = sequences
            .iter()
            .enumerate()
            .map(|(idx, s)| (s.id(), idx))
            .collect();
        for i in 0..pred.len() {
            let Some(&seq_idx) = seq_by_id.get(&sids[i]) else {
                continue;
            };
            let seq = &sequences[seq_idx];
            let f = fids[i];
            if f < 1 || f > seq.num_frames() as u64 {
                return Err(Error::InvalidInput(format!(
                    "sequence {}: prediction row {i}: frame_id {f} is out of range 1..={}",
                    seq.name(),
                    seq.num_frames()
                )));
            }
            per_seq_indices[seq_idx].push(i);
            per_seq_frames[seq_idx].push(f as usize - 1);
        }
        return Ok(RoutedPredictions {
            per_seq_indices,
            per_seq_frames,
        });
    }

    Err(Error::InvalidInput(
        "predictions must carry sequence_names and frame_ids, image_ids, or sequence_ids and frame_ids matching gt".into(),
    ))
}

/// Whether the benchmark is a multi-class video one, which TrackEval scores
/// with `TrackMAP` too and averages over classes itself.
fn has_track_map(benchmark: Option<Benchmark>) -> bool {
    match benchmark {
        Some(Benchmark::Tao | Benchmark::YouTubeVis) => true,
        Some(
            Benchmark::Mot15
            | Benchmark::Mot16
            | Benchmark::Mot17
            | Benchmark::Mot20
            | Benchmark::Mots,
        )
        | None => false,
    }
}

/// The one class a benchmark evaluates.
fn fixed_class(benchmark: Option<Benchmark>) -> Option<u64> {
    match benchmark {
        Some(Benchmark::Mots) => Some(MOTS_PEDESTRIAN as u64),
        Some(Benchmark::Mot15 | Benchmark::Mot16 | Benchmark::Mot17 | Benchmark::Mot20) => Some(1),
        Some(Benchmark::Tao | Benchmark::YouTubeVis) | None => None,
    }
}

/// What one sequence says about its classes. `listed` is its class list, and
/// `rows` its ground truth and its predictions' labels; a benchmark evaluates
/// its own class whatever the rows hold.
fn class_facts(
    benchmark: Option<Benchmark>,
    listed: &Classes,
    rows: Option<(&Annotations, &mut dyn Iterator<Item = u64>)>,
) -> BTreeMap<u64, ClassFacts> {
    // An unnamed class of a loaded file carries the placeholder, which is not
    // a name another sequence can disagree with.
    let name_of = |id: u64| {
        let name = listed.get(id)?.name();
        (!name.is_empty() && name != placeholder_cat_name(id)).then(|| name.to_owned())
    };
    let freq_of = |id: u64| listed.get(id)?.frequency().map(str::to_owned);
    let asked = |id: u64| ClassFacts {
        name: name_of(id),
        frequency: freq_of(id),
        facts: BTreeSet::from([Fact::AskedFor]),
    };
    if let Some(id) = fixed_class(benchmark) {
        return BTreeMap::from([(id, asked(id))]);
    }
    let mut facts: BTreeMap<u64, ClassFacts> =
        listed.iter().map(|c| (c.id(), asked(c.id()))).collect();
    if let Some((gt, predicted)) = rows {
        for (&id, &is_crowd) in gt.labels().iter().zip(gt.crowd()) {
            let said = &mut facts.entry(id).or_default().facts;
            if is_crowd {
                said.insert(Fact::IgnoreRow);
            } else {
                said.insert(Fact::GroundTruth);
                if listed.is_empty() {
                    said.insert(Fact::AskedFor);
                }
            }
        }
        for id in predicted {
            facts.entry(id).or_default().facts.insert(Fact::Predicted);
        }
    }
    facts
}

/// Adds what other sequences say about each class to `facts`. An error if two
/// class lists name one class differently.
fn absorb_facts(
    facts: &mut BTreeMap<u64, ClassFacts>,
    said: BTreeMap<u64, ClassFacts>,
) -> Result<()> {
    for (id, other) in said {
        let class = facts.entry(id).or_default();
        if let (Some(a), Some(b)) = (&class.name, &other.name)
            && a != b
        {
            return Err(Error::InvalidInput(format!(
                "conflicting class names for category_id {id}: {a:?} vs {b:?}"
            )));
        }
        class.name = class.name.take().or(other.name);
        if let (Some(a), Some(b)) = (&class.frequency, &other.frequency)
            && a != b
        {
            return Err(Error::InvalidInput(format!(
                "conflicting class frequencies for category_id {id}: {a:?} vs {b:?}"
            )));
        }
        if class.frequency.is_none() {
            class.frequency = other.frequency;
        }
        class.facts.extend(other.facts);
    }
    Ok(())
}

/// The classes a run with these facts counts: for `TAO`, only categories with
/// at least one ground-truth annotation (`seen_cats`); otherwise the ones its
/// sequences ask for, less any with ignore rows and no ordinary ground truth.
/// If that leaves none, the classes with ground truth, then the predicted ones,
/// then `default`.
fn counted_classes(
    benchmark: Option<Benchmark>,
    facts: &BTreeMap<u64, ClassFacts>,
    default: u64,
) -> BTreeSet<u64> {
    if benchmark == Some(Benchmark::Tao) {
        return facts
            .iter()
            .filter(|(_, c)| c.has(Fact::GroundTruth))
            .map(|(&id, _)| id)
            .collect();
    }
    if benchmark == Some(Benchmark::YouTubeVis) {
        let ids: BTreeSet<u64> = facts
            .iter()
            .filter(|(_, c)| {
                c.has(Fact::AskedFor) || c.has(Fact::GroundTruth) || c.has(Fact::IgnoreRow)
            })
            .map(|(&id, _)| id)
            .collect();
        if !ids.is_empty() {
            return ids;
        }
        let pred_ids: BTreeSet<u64> = facts
            .iter()
            .filter(|(_, c)| c.has(Fact::Predicted))
            .map(|(&id, _)| id)
            .collect();
        return if pred_ids.is_empty() {
            BTreeSet::from([default])
        } else {
            pred_ids
        };
    }
    let rules: [fn(&ClassFacts) -> bool; 3] = [
        |c| {
            c.has(Fact::Unlabeled)
                || c.has(Fact::AskedFor) && (c.has(Fact::GroundTruth) || !c.has(Fact::IgnoreRow))
        },
        |c| c.has(Fact::GroundTruth),
        |c| c.has(Fact::Predicted),
    ];
    rules
        .iter()
        .map(|counts| {
            let ids = facts.iter().filter(|(_, c)| counts(c)).map(|(&id, _)| id);
            ids.collect::<BTreeSet<u64>>()
        })
        .find(|ids| !ids.is_empty())
        .unwrap_or_else(|| BTreeSet::from([default]))
}

/// A counted class's result for one sequence: the empty-sequence one if the
/// sequence has no rows of the class. [`TrackingEval::commit`] has refused an
/// error before this.
fn result_or_empty(outcome: Option<ClassOutcome>, num_frames: usize) -> TrackingResult {
    outcome
        .and_then(std::result::Result::ok)
        .unwrap_or_else(|| evaluate::evaluate_empty(num_frames))
}

/// Validates and extracts boxes or RLEs from `Annotations` or `Predictions`.
struct SideGeometry {
    boxes: Option<Vec<[f64; 4]>>,
    rles: Option<Vec<Rle>>,
    derived_boxes: bool,
}

fn label_to_i64(seq_name: &str, side: &str, row: usize, label: u64) -> Result<i64> {
    i64::try_from(label).map_err(|_| {
        Error::InvalidInput(format!(
            "sequence {seq_name}: {side} row {row}: class id {label} exceeds i64::MAX"
        ))
    })
}

/// Ground-truth row `i`'s track id, which a row being scored must have.
fn gt_track_id(seq_name: &str, anns: &Annotations, i: usize) -> Result<u64> {
    anns.track_id_at(i).ok_or_else(|| {
        if anns.column(cols::TRACK_ID).is_none() {
            Error::InvalidInput(format!(
                "sequence {seq_name}: annotations must carry a track_ids column"
            ))
        } else {
            Error::InvalidInput(format!(
                "sequence {seq_name}: ground-truth row {i} is missing track_id"
            ))
        }
    })
}

/// The rows of `table` of class `cid`, and their masks.
fn class_slice(
    seq_name: &str,
    table: &TrackTable,
    rles: Option<&[Rle]>,
    cid: u64,
) -> Result<(TrackTable, Option<Vec<Rle>>)> {
    let cid = i64::try_from(cid).map_err(|_| {
        Error::InvalidInput(format!(
            "sequence {seq_name}: class id {cid} exceeds i64::MAX"
        ))
    })?;
    let keep: Vec<bool> = (0..table.len()).map(|i| table.class(i) == cid).collect();
    let rles = rles.map(|r| preprocess::filter_rles(table, r, &keep));
    Ok((table.filter(&keep), rles))
}

/// A class's result as a [`ClassOutcome`]: bad input is the class's own error,
/// raised only if the run counts the class, and any other error stops the run.
fn class_outcome(result: Result<TrackingResult>) -> Result<ClassOutcome> {
    match result {
        Ok(r) => Ok(Ok(r)),
        Err(Error::InvalidInput(message)) => Ok(Err(message)),
        Err(e) => Err(e),
    }
}

/// Checks that the masks of a frame, given as `(frame, mask)`, share one size.
fn check_frame_mask_dims<'a>(
    seq_name: &str,
    num_frames: usize,
    masks: impl Iterator<Item = (usize, &'a Rle)>,
) -> Result<()> {
    let mut expected = vec![None; num_frames];
    for (f, rle) in masks {
        preprocess::check_mask_dims(seq_name, f, &mut expected[f], rle)?;
    }
    Ok(())
}

fn permute_rles(rles: Vec<Rle>, order: &[usize]) -> Vec<Rle> {
    let mut slots: Vec<Option<Rle>> = rles.into_iter().map(Some).collect();
    order
        .iter()
        .map(|&i| slots[i].take().expect("permutation visits each index once"))
        .collect()
}

fn extract_gt_geometry(
    seq_name: &str,
    anns: &Annotations,
    benchmark: Option<Benchmark>,
    geometry: TrackingGeometry,
) -> Result<SideGeometry> {
    if anns.is_empty() {
        return Ok(SideGeometry {
            boxes: (geometry == TrackingGeometry::Box).then(Vec::new),
            rles: (geometry == TrackingGeometry::Mask || benchmark == Some(Benchmark::Mots))
                .then(Vec::new),
            derived_boxes: false,
        });
    }
    if geometry == TrackingGeometry::Mask {
        if anns.mask_unreadable().is_some()
            || anns.mask_missing().is_some_and(|m| m.contains(&true))
        {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: ground-truth annotations have missing or unreadable masks"
            )));
        }
        let masks = anns.masks().ok_or_else(|| {
            Error::InvalidInput(format!(
                "sequence {seq_name}: ground-truth annotations have no masks"
            ))
        })?;
        let rles = masks.to_rles()?;
        return Ok(SideGeometry {
            boxes: None,
            rles: Some(rles),
            derived_boxes: false,
        });
    }

    let rles = if benchmark == Some(Benchmark::Mots)
        && anns.mask_unreadable().is_none()
        && !anns.mask_missing().is_some_and(|m| m.contains(&true))
        && let Some(m) = anns.masks()
    {
        Some(m.to_rles()?)
    } else {
        None
    };

    // Box geometry:
    let (boxes, derived_boxes) = if let Some(col) = anns.boxes_xywh() {
        if let Some(i) = (0..anns.len()).find(|&i| col.is_missing(i)) {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: ground-truth row {i} is missing bbox"
            )));
        }
        let mut out = Vec::with_capacity(anns.len());
        for (i, &b) in col.values().iter().enumerate() {
            validate_box(seq_name, "ground truth", i, b)?;
            out.push(b);
        }
        (out, false)
    } else if let Some(ref rs) = rles {
        (
            rs.iter().map(crate::data::masks::rle_to_bbox).collect(),
            true,
        )
    } else if benchmark == Some(Benchmark::Mots) && anns.masks().is_some() {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: ground-truth annotations have missing or unreadable masks"
        )));
    } else {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: ground-truth annotations have no boxes"
        )));
    };

    Ok(SideGeometry {
        boxes: Some(boxes),
        rles,
        derived_boxes,
    })
}

fn extract_pred_geometry(
    seq_name: &str,
    pred: &Predictions,
    indices: &[usize],
    benchmark: Option<Benchmark>,
    geometry: TrackingGeometry,
) -> Result<SideGeometry> {
    if indices.is_empty() {
        return Ok(SideGeometry {
            boxes: (geometry == TrackingGeometry::Box).then(Vec::new),
            rles: (geometry == TrackingGeometry::Mask || benchmark == Some(Benchmark::Mots))
                .then(Vec::new),
            derived_boxes: false,
        });
    }
    if geometry == TrackingGeometry::Mask {
        if let Some(unreadable) = pred.mask_unreadable()
            && indices.iter().any(|&i| unreadable[i])
        {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: predictions have unreadable masks"
            )));
        }
        if let Some(missing) = pred.mask_missing()
            && indices.iter().any(|&i| missing[i])
        {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: predictions have missing masks"
            )));
        }
        let masks = pred.masks().ok_or_else(|| {
            Error::InvalidInput(format!("sequence {seq_name}: predictions have no masks"))
        })?;
        let rles = masks.to_rles_at(indices)?;
        return Ok(SideGeometry {
            boxes: None,
            rles: Some(rles),
            derived_boxes: false,
        });
    }

    let rles = if benchmark == Some(Benchmark::Mots)
        && let Some(m) = pred.masks()
        && !pred
            .mask_unreadable()
            .is_some_and(|u| indices.iter().any(|&i| u[i]))
        && !pred
            .mask_missing()
            .is_some_and(|miss| indices.iter().any(|&i| miss[i]))
    {
        Some(m.to_rles_at(indices)?)
    } else {
        None
    };

    let (boxes, derived_boxes) = if let Some(col) = pred.boxes_xywh() {
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let b = col.get(idx).copied().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "sequence {seq_name}: prediction row {idx} is missing bbox"
                ))
            })?;
            validate_box(seq_name, "prediction", idx, b)?;
            out.push(b);
        }
        (out, false)
    } else if let Some(ref rs) = rles {
        (
            rs.iter().map(crate::data::masks::rle_to_bbox).collect(),
            true,
        )
    } else if benchmark == Some(Benchmark::Mots) && pred.masks().is_some() {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: predictions have missing or unreadable masks"
        )));
    } else {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: predictions have no boxes"
        )));
    };

    Ok(SideGeometry {
        boxes: Some(boxes),
        rles,
        derived_boxes,
    })
}

fn validate_box(seq: &str, side: &str, row: usize, xywh: [f64; 4]) -> Result<()> {
    if let Some(v) = xywh.iter().find(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "sequence {seq}: {side} row {row}: box value {v} is not a finite number"
        )));
    }
    if !corner_area(xywh).is_finite() {
        return Err(Error::InvalidInput(format!(
            "sequence {seq}: {side} row {row}: box {xywh:?} reaches past the largest float, \
             so its IoU is not a number"
        )));
    }
    Ok(())
}

/// Checks that `width * height`, the area TrackMAP reads, is finite.
fn validate_box_area(seq: &str, side: &str, row: usize, xywh: [f64; 4]) -> Result<()> {
    if (xywh[2] * xywh[3]).is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "sequence {seq}: {side} row {row}: box area for {xywh:?} is not finite"
        )))
    }
}

fn extract_pred_track_ids(
    seq_name: &str,
    pred: &Predictions,
    indices: &[usize],
) -> Result<Vec<u64>> {
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    let entry = pred.column(cols::TRACK_ID).ok_or_else(|| {
        Error::InvalidInput(format!(
            "sequence {seq_name}: predictions must carry a track_ids column"
        ))
    })?;
    let ColumnData::U64(ids) = &entry.data else {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: predictions track_ids column must hold unsigned integers"
        )));
    };
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        if entry.is_missing(idx) {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: prediction row {idx} is missing track_id"
            )));
        }
        out.push(ids[idx]);
    }
    Ok(out)
}

struct PredSlice<'a> {
    pred: &'a Predictions,
    indices: &'a [usize],
    frames: &'a [usize],
    track_ids: Vec<u64>,
    geom: SideGeometry,
}

fn build_pred_track_table(
    seq_name: &str,
    num_frames: usize,
    input: PredSlice<'_>,
    read_mot_cols: bool,
) -> Result<(TrackTable, Option<Vec<Rle>>)> {
    let PredSlice {
        pred,
        indices: pred_indices,
        frames: pred_frames,
        track_ids: pred_track_ids,
        geom: pred_geom,
    } = input;
    let pred_labels = pred.labels();
    let mut pred_classes = Vec::with_capacity(pred_indices.len());
    let pred_confs = if read_mot_cols {
        let pred_raw_cls = pred.table().i64_col(cols::RAW_CLASS_ID);
        let pred_scores = pred.scores();
        let mut confs = Vec::with_capacity(pred_indices.len());
        for &idx in pred_indices {
            let raw_c = match pred_raw_cls {
                Some(c) => c[idx],
                None => label_to_i64(seq_name, "prediction", idx, pred_labels[idx])?,
            };
            let conf = pred_scores.map_or(1.0, |s| s[idx]);
            if !conf.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "sequence {seq_name}: prediction row {idx}: confidence {conf} is not finite"
                )));
            }
            pred_classes.push(raw_c);
            confs.push(conf);
        }
        confs
    } else {
        for &idx in pred_indices {
            pred_classes.push(label_to_i64(seq_name, "prediction", idx, pred_labels[idx])?);
        }
        vec![1.0; pred_indices.len()]
    };
    let (pred_raw, pred_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: pred_frames.to_vec(),
            track_ids: pred_track_ids,
            classes: pred_classes,
            confs: pred_confs,
            boxes: pred_geom.boxes,
        },
    )?;
    let pred_rles = pred_geom.rles.map(|r| permute_rles(r, &pred_order));
    Ok((pred_raw, pred_rles))
}

fn build_track_table(
    seq_name: &str,
    num_frames: usize,
    cols_in: TrackColumns,
) -> Result<(TrackTable, Vec<usize>)> {
    TrackTable::from_columns_with_order(num_frames, cols_in).ok_or_else(|| {
        Error::InvalidInput(format!(
            "sequence {seq_name}: {num_frames} frames are more than memory can index"
        ))
    })
}

/// Evaluates one typed `Sequence` against routed rows of `Predictions`.
fn evaluate_typed_sequence(
    config: Config,
    gt: &Sequence,
    pred: &Predictions,
    pred_indices: &[usize],
    pred_frames: &[usize],
    listed: &Classes,
) -> Result<(SequenceOutcome, BTreeMap<u64, ClassFacts>)> {
    let seq_name = gt.name();
    let num_frames = gt.num_frames();
    validate_frame_count(&format!("sequence {seq_name}"), num_frames)?;
    let anns = gt.annotations();

    if config.benchmark == Some(Benchmark::Tao) {
        return evaluate_typed_tao(config, gt, pred, pred_indices, pred_frames, listed);
    }
    if config.benchmark == Some(Benchmark::YouTubeVis) {
        return evaluate_typed_ytvis(config, gt, pred, pred_indices, pred_frames, listed);
    }

    let mut predicted = pred_indices.iter().map(|&i| pred.labels()[i]);
    let facts = class_facts(config.benchmark, listed, Some((anns, &mut predicted)));

    let gt_geom = extract_gt_geometry(seq_name, anns, config.benchmark, config.geometry)?;
    let pred_geom = extract_pred_geometry(
        seq_name,
        pred,
        pred_indices,
        config.benchmark,
        config.geometry,
    )?;
    let pred_track_ids = extract_pred_track_ids(seq_name, pred, pred_indices)?;
    let derived_boxes_from_masks = gt_geom.derived_boxes || pred_geom.derived_boxes;
    let inputs = TypedInputs {
        config,
        gt,
        pred,
        pred_indices,
        pred_frames,
        pred_track_ids,
        gt_geom,
        pred_geom,
        derived_boxes_from_masks,
    };

    if config.benchmark == Some(Benchmark::Mots) {
        return Ok((evaluate_typed_mots(inputs)?, facts));
    }

    if let Some(b @ (Benchmark::Mot15 | Benchmark::Mot16 | Benchmark::Mot17 | Benchmark::Mot20)) =
        config.benchmark
    {
        return Ok((evaluate_typed_mot_challenge(b, inputs)?, facts));
    }

    let TypedInputs {
        config,
        gt: _,
        pred,
        pred_indices,
        pred_frames,
        pred_track_ids,
        gt_geom,
        pred_geom,
        derived_boxes_from_masks,
    } = inputs;

    // Benchmark == None: generic single-class or multi-class evaluation.
    let kept_zero_marked = anns
        .table()
        .f64_col(cols::CONF)
        .is_some_and(|c| c.iter().any(|v| v.trunc() == 0.0))
        || anns
            .table()
            .bool_col(cols::ZERO_MARKED)
            .is_some_and(|z| z.contains(&true));

    let gt_fids = anns.frame_ids().unwrap_or(&[]);
    let gt_tids = anns.track_ids();
    let gt_crowd = anns.crowd();
    let gt_labels = anns.labels();

    let mut fg_frame_ids = Vec::new();
    let mut fg_track_ids = Vec::new();
    let mut fg_classes = Vec::new();
    let mut fg_confs = Vec::new();
    let mut fg_boxes = gt_geom.boxes.as_ref().map(|_| Vec::new());
    let mut fg_rles_raw = gt_geom.rles.as_ref().map(|_| Vec::new());

    struct CrowdRow {
        frame: usize,
        category_id: u64,
        rle: Option<Rle>,
        bbox: Option<[f64; 4]>,
    }
    let mut crowd_rows = Vec::new();
    let mut gt_rles_iter = gt_geom.rles.map(IntoIterator::into_iter);

    for i in 0..anns.len() {
        let f = gt_fids[i] as usize - 1;
        let rle = gt_rles_iter.as_mut().and_then(Iterator::next);
        if gt_crowd[i] {
            crowd_rows.push(CrowdRow {
                frame: f,
                category_id: gt_labels[i],
                rle,
                bbox: gt_geom.boxes.as_ref().map(|b| b[i]),
            });
        } else {
            let tid = gt_tids
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {seq_name}: annotations must carry a track_ids column"
                    ))
                })?
                .get(i)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {seq_name}: ground-truth row {i} is missing track_id"
                    ))
                })?;
            fg_frame_ids.push(f);
            fg_track_ids.push(tid);
            fg_classes.push(label_to_i64(seq_name, "ground truth", i, gt_labels[i])?);
            fg_confs.push(1.0);
            if let (Some(dst), Some(src)) = (fg_boxes.as_mut(), &gt_geom.boxes) {
                dst.push(src[i]);
            }
            if let (Some(dst), Some(r)) = (fg_rles_raw.as_mut(), rle) {
                dst.push(r);
            }
        }
    }

    let (gt_fg, gt_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: fg_frame_ids,
            track_ids: fg_track_ids,
            classes: fg_classes,
            confs: fg_confs,
            boxes: fg_boxes,
        },
    )?;
    let gt_fg_rles = fg_rles_raw.map(|r| permute_rles(r, &gt_order));

    let (pred_raw, pred_all_rles) = build_pred_track_table(
        seq_name,
        num_frames,
        PredSlice {
            pred,
            indices: pred_indices,
            frames: pred_frames,
            track_ids: pred_track_ids,
            geom: pred_geom,
        },
        false,
    )?;

    if config.geometry == TrackingGeometry::Mask {
        let mut all_ignore_rles = vec![Vec::new(); num_frames];
        for c in &crowd_rows {
            if let Some(rle) = &c.rle {
                all_ignore_rles[c.frame].push(rle.clone());
            }
        }
        preprocess::validate_same_frame_mask_dims(
            seq_name,
            num_frames,
            &gt_fg,
            gt_fg_rles.as_deref().unwrap_or(&[]),
            &all_ignore_rles,
            &pred_raw,
            pred_all_rles.as_deref().unwrap_or(&[]),
        )?;
        let merged_all_ignore = preprocess::merge_ignore_masks_per_frame(&all_ignore_rles)?;
        preprocess::check_disjoint_masks(
            seq_name,
            num_frames,
            &gt_fg,
            gt_fg_rles.as_deref().unwrap_or(&[]),
            &merged_all_ignore,
            &pred_raw,
            pred_all_rles.as_deref().unwrap_or(&[]),
        )?;
    }

    let evaluate_class = |cid: u64| -> Result<TrackingResult> {
        let (gt_cls, gt_cls_rles) = class_slice(seq_name, &gt_fg, gt_fg_rles.as_deref(), cid)?;
        let (mut pred_cls, mut pred_cls_rles) =
            class_slice(seq_name, &pred_raw, pred_all_rles.as_deref(), cid)?;
        preprocess::check_unique_ids(seq_name, &gt_cls, &pred_cls)?;

        if !crowd_rows.is_empty() {
            let mut cls_ignore_rles_raw = vec![Vec::new(); num_frames];
            let mut cls_ignore_boxes = vec![Vec::new(); num_frames];
            for c in &crowd_rows {
                // An ignore row of a class the sequence asks for is that
                // class's own. Any other label, such as MOTS class 10, only
                // says "ignore", and covers every class.
                let class_agnostic = !facts[&c.category_id].has(Fact::AskedFor);
                if c.category_id == cid || class_agnostic {
                    if let Some(rle) = &c.rle {
                        cls_ignore_rles_raw[c.frame].push(rle.clone());
                    }
                    if let Some(b) = c.bbox {
                        cls_ignore_boxes[c.frame].push(b);
                    }
                }
            }
            let cls_ignore_merged = if config.geometry == TrackingGeometry::Mask {
                preprocess::merge_ignore_masks_per_frame(&cls_ignore_rles_raw)?
            } else {
                vec![None; num_frames]
            };

            (pred_cls, pred_cls_rles) = preprocess::suppress_ignore_unmatched(
                &gt_cls,
                gt_cls_rles.as_deref(),
                &cls_ignore_merged,
                &cls_ignore_boxes,
                pred_cls,
                pred_cls_rles,
                config.geometry,
            );
        }

        Ok(evaluate::evaluate_with_geometry(
            &gt_cls,
            gt_cls_rles.as_deref(),
            &pred_cls,
            pred_cls_rles.as_deref(),
            config.geometry,
            config.clear_threshold,
            config.identity_threshold,
        ))
    };

    let mut per_class = BTreeMap::new();
    for (&cid, class) in &facts {
        if class.has(Fact::GroundTruth) || class.has(Fact::Predicted) {
            per_class.insert(cid, class_outcome(evaluate_class(cid))?);
        }
    }

    let outcome = SequenceOutcome {
        name: seq_name.to_owned(),
        num_frames,
        per_class,
        kept_zero_marked,
        derived_boxes_from_masks,
        tao_data: None,
    };
    Ok((outcome, facts))
}

fn rle_pixel_area(rle: &Rle) -> f64 {
    rle.counts
        .iter()
        .skip(1)
        .step_by(2)
        .map(|&c| u64::from(c))
        .sum::<u64>() as f64
}

fn compute_tao_iou_matrix(
    geometry: TrackingGeometry,
    dt_tracks: &[TaoTrack],
    gt_tracks: &[TaoTrack],
) -> Result<Vec<f64>> {
    if dt_tracks.is_empty() || gt_tracks.is_empty() {
        return Ok(Vec::new());
    }
    match geometry {
        TrackingGeometry::Box => {
            let dt: Vec<&[(u64, [f64; 4])]> = dt_tracks
                .iter()
                .map(|t| match &t.geom {
                    TaoTrackGeom::Box(v) => v.as_slice(),
                    TaoTrackGeom::Mask(_) => unreachable!("box geometry expects box tracks"),
                })
                .collect();
            let gt: Vec<&[(u64, [f64; 4])]> = gt_tracks
                .iter()
                .map(|t| match &t.geom {
                    TaoTrackGeom::Box(v) => v.as_slice(),
                    TaoTrackGeom::Mask(_) => unreachable!("box geometry expects box tracks"),
                })
                .collect();
            box_track_iou_3d_matrix(&dt, &gt)
        }
        TrackingGeometry::Mask => {
            let dt: Vec<&[(u64, Rle)]> = dt_tracks
                .iter()
                .map(|t| match &t.geom {
                    TaoTrackGeom::Mask(v) => v.as_slice(),
                    TaoTrackGeom::Box(_) => unreachable!("mask geometry expects mask tracks"),
                })
                .collect();
            let gt: Vec<&[(u64, Rle)]> = gt_tracks
                .iter()
                .map(|t| match &t.geom {
                    TaoTrackGeom::Mask(v) => v.as_slice(),
                    TaoTrackGeom::Box(_) => unreachable!("mask geometry expects mask tracks"),
                })
                .collect();
            mask_track_iou_3d_matrix(&dt, &gt)
        }
    }
}

struct RawTrackObs {
    image_id: u64,
    /// The geometry's own area.
    area: f64,
    /// The area the annotation gave.
    given_area: Option<f64>,
    crowd: bool,
    score: f64,
    bbox: Option<[f64; 4]>,
    rle: Option<Rle>,
}

fn mean_positive(values: impl Iterator<Item = f64>) -> f64 {
    let pos: Vec<f64> = values.filter(|&a| a > 0.0).collect();
    if pos.is_empty() {
        0.0
    } else {
        pairwise_sum(&pos) / pos.len() as f64
    }
}

fn extract_pred_scores<'a>(
    seq_name: &str,
    pred: &'a Predictions,
    pred_indices: &[usize],
    benchmark_name: &str,
) -> Result<Option<&'a [f64]>> {
    if pred_indices.is_empty() {
        return Ok(None);
    }
    let entry = pred.column(cols::SCORE).ok_or_else(|| {
        Error::InvalidInput(format!(
            "sequence {seq_name}: predictions must carry a scores column for {benchmark_name} evaluation"
        ))
    })?;
    let ColumnData::F64(s) = &entry.data else {
        return Err(Error::InvalidInput(format!(
            "sequence {seq_name}: predictions scores column must hold floats"
        )));
    };
    for &idx in pred_indices {
        if entry.is_missing(idx) {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: prediction row {idx} is missing score"
            )));
        }
        if !s[idx].is_finite() {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: prediction row {idx}: score {} is not finite",
                s[idx]
            )));
        }
    }
    Ok(Some(s.as_slice()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackAggMode {
    Tao,
    YouTubeVis,
}

fn build_tao_tracks(
    geometry: TrackingGeometry,
    obs_by_track: Vec<(u64, Vec<RawTrackObs>)>,
    sort_by_score: bool,
    mode: TrackAggMode,
) -> Vec<TaoTrack> {
    let mut tracks: Vec<TaoTrack> = obs_by_track
        .into_iter()
        .map(|(tid, mut obs)| {
            obs.sort_by_key(|o| o.image_id);
            let length = obs.len();
            let area = match mode {
                TrackAggMode::Tao => {
                    let areas: Vec<f64> = obs.iter().map(|o| o.area).collect();
                    pairwise_sum(&areas) / length as f64
                }
                TrackAggMode::YouTubeVis if obs.iter().any(|o| o.given_area.is_some()) => {
                    mean_positive(obs.iter().filter_map(|o| o.given_area))
                }
                TrackAggMode::YouTubeVis => mean_positive(obs.iter().map(|o| o.area)),
            };
            let score = if sort_by_score {
                if mode == TrackAggMode::YouTubeVis
                    && let Some(first) = obs.first().map(|o| o.score)
                    && obs.iter().all(|o| o.score == first)
                {
                    first
                } else {
                    let scores: Vec<f64> = obs.iter().map(|o| o.score).collect();
                    pairwise_sum(&scores) / length as f64
                }
            } else {
                1.0
            };
            let crowd = obs.iter().any(|o| o.crowd);
            let geom = match geometry {
                TrackingGeometry::Box => TaoTrackGeom::Box(
                    obs.into_iter()
                        .map(|o| (o.image_id, o.bbox.expect("bbox")))
                        .collect(),
                ),
                TrackingGeometry::Mask => TaoTrackGeom::Mask(
                    obs.into_iter()
                        .map(|o| (o.image_id, o.rle.expect("rle")))
                        .collect(),
                ),
            };
            TaoTrack {
                id: tid,
                area,
                length,
                score,
                crowd,
                geom,
            }
        })
        .collect();
    if sort_by_score {
        // Descending score, stable (matches TrackEval `argsort(-dt_scores, kind="mergesort")`).
        tracks.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    tracks
}

struct TaoTrackSource<'a> {
    geometry: TrackingGeometry,
    frame_image_ids: &'a [u64],
    frames: &'a [usize],
    track_ids: &'a [u64],
    scores: Option<&'a [f64]>,
    given_areas: Option<&'a [Option<f64>]>,
    crowd: Option<&'a [bool]>,
    boxes: Option<&'a [[f64; 4]]>,
    rles: Option<&'a [Rle]>,
    class_ids: &'a [u64],
}

fn collect_tao_class_tracks(
    src: &TaoTrackSource<'_>,
    target_cid: u64,
    sort_by_score: bool,
    mode: TrackAggMode,
) -> Vec<TaoTrack> {
    let mut order: Vec<u64> = Vec::new();
    let mut grouped: FxHashMap<u64, Vec<RawTrackObs>> = FxHashMap::default();
    for i in 0..src.class_ids.len() {
        if src.class_ids[i] != target_cid {
            continue;
        }
        let tid = src.track_ids[i];
        let image_id = src.frame_image_ids[src.frames[i]];
        let (area, bbox, rle) = match src.geometry {
            TrackingGeometry::Box => {
                let b = src.boxes.expect("boxes")[i];
                (b[2] * b[3], Some(b), None)
            }
            TrackingGeometry::Mask => {
                let r = src.rles.expect("rles")[i].clone();
                (rle_pixel_area(&r), None, Some(r))
            }
        };
        let score = src.scores.map_or(1.0, |s| s[i]);
        let entry = grouped.entry(tid).or_insert_with(|| {
            order.push(tid);
            Vec::new()
        });
        entry.push(RawTrackObs {
            image_id,
            area,
            given_area: src.given_areas.and_then(|a| a[i]),
            crowd: src.crowd.is_some_and(|c| c[i]),
            score,
            bbox,
            rle,
        });
    }
    let obs_by_track = order
        .into_iter()
        .map(|tid| (tid, grouped.remove(&tid).expect("track present")))
        .collect();
    build_tao_tracks(src.geometry, obs_by_track, sort_by_score, mode)
}

/// Evaluates one `Benchmark::Tao` (or BURST mask) sequence.
fn evaluate_typed_tao(
    config: Config,
    gt: &Sequence,
    pred: &Predictions,
    pred_indices: &[usize],
    pred_frames: &[usize],
    listed: &Classes,
) -> Result<(SequenceOutcome, BTreeMap<u64, ClassFacts>)> {
    let seq_name = gt.name();
    let num_frames = gt.num_frames();
    let anns = gt.annotations();
    let frame_image_ids: Vec<u64> = gt.frames().iter().map(crate::data::Image::id).collect();

    // Validate prediction scores upfront (required by TAO), honoring sparse missing flags.
    let pred_scores_all = extract_pred_scores(seq_name, pred, pred_indices, "TAO")?;

    // Apply TAO's default per-image MAX_DETECTIONS = 300 cap BEFORE building
    // tracks and mean track scores.
    let (limited_indices, limited_frames) = if let Some(s) = pred_scores_all {
        preprocess::limit_dets_per_image(
            pred_indices,
            pred_frames,
            s,
            preprocess::TAO_MAX_DETECTIONS,
        )
    } else {
        (pred_indices.to_vec(), pred_frames.to_vec())
    };

    let mut predicted = limited_indices.iter().map(|&i| pred.labels()[i]);
    let facts = class_facts(config.benchmark, listed, Some((anns, &mut predicted)));

    let gt_geom = extract_gt_geometry(seq_name, anns, config.benchmark, config.geometry)?;
    let pred_geom = extract_pred_geometry(
        seq_name,
        pred,
        &limited_indices,
        config.benchmark,
        config.geometry,
    )?;
    if config.geometry == TrackingGeometry::Box {
        for (i, &b) in gt_geom.boxes.iter().flatten().enumerate() {
            validate_box_area(seq_name, "ground truth", i, b)?;
        }
        for (&idx, &b) in limited_indices.iter().zip(pred_geom.boxes.iter().flatten()) {
            validate_box_area(seq_name, "prediction", idx, b)?;
        }
    }
    let pred_track_ids = extract_pred_track_ids(seq_name, pred, &limited_indices)?;

    let gt_fids = anns.frame_ids().unwrap_or(&[]);
    let gt_labels = anns.labels();
    let mut gt_frames_0 = Vec::with_capacity(anns.len());
    let mut gt_track_ids = Vec::with_capacity(anns.len());
    let mut gt_classes_i64 = Vec::with_capacity(anns.len());
    let mut gt_annotated_frames = vec![false; num_frames];
    for i in 0..anns.len() {
        let tid = gt_track_id(seq_name, anns, i)?;
        let f = gt_fids[i] as usize - 1;
        gt_annotated_frames[f] = true;
        gt_frames_0.push(f);
        gt_track_ids.push(tid);
        gt_classes_i64.push(label_to_i64(seq_name, "ground truth", i, gt_labels[i])?);
    }

    if config.geometry == TrackingGeometry::Mask {
        let gt_masks = gt_frames_0
            .iter()
            .copied()
            .zip(gt_geom.rles.iter().flatten());
        let pred_masks = limited_frames
            .iter()
            .copied()
            .zip(pred_geom.rles.iter().flatten());
        check_frame_mask_dims(seq_name, num_frames, gt_masks.chain(pred_masks))?;
    }

    let pred_scores_slice: Vec<f64> = limited_indices
        .iter()
        .map(|&idx| pred_scores_all.expect("non-empty has scores")[idx])
        .collect();
    let pred_labels_slice: Vec<u64> = limited_indices
        .iter()
        .map(|&idx| pred.labels()[idx])
        .collect();
    let pred_classes_i64: Vec<i64> = limited_indices
        .iter()
        .enumerate()
        .map(|(k, &idx)| label_to_i64(seq_name, "prediction", idx, pred_labels_slice[k]))
        .collect::<Result<Vec<_>>>()?;

    // TrackTables for HOTA/CLEAR/Identity: drop predictions on GT-empty images
    // (TAO's `seq_to_images_to_timestep` quirk), while keeping all limited
    // predictions in `dt_tracks` for TrackMAP.
    let (gt_table, gt_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: gt_frames_0.clone(),
            track_ids: gt_track_ids.clone(),
            classes: gt_classes_i64,
            confs: vec![1.0; anns.len()],
            boxes: gt_geom.boxes.clone(),
        },
    )?;
    let gt_table_rles = gt_geom
        .rles
        .as_ref()
        .map(|r| permute_rles(r.clone(), &gt_order));

    let mut h_pred_frames = Vec::new();
    let mut h_pred_tids = Vec::new();
    let mut h_pred_classes = Vec::new();
    let mut h_pred_confs = Vec::new();
    let mut h_pred_boxes = pred_geom.boxes.as_ref().map(|_| Vec::new());
    let mut h_pred_rles_raw = pred_geom.rles.as_ref().map(|_| Vec::new());
    for i in 0..limited_indices.len() {
        let f = limited_frames[i];
        if !gt_annotated_frames[f] {
            continue;
        }
        h_pred_frames.push(f);
        h_pred_tids.push(pred_track_ids[i]);
        h_pred_classes.push(pred_classes_i64[i]);
        h_pred_confs.push(pred_scores_slice[i]);
        if let (Some(dst), Some(src)) = (h_pred_boxes.as_mut(), &pred_geom.boxes) {
            dst.push(src[i]);
        }
        if let (Some(dst), Some(src)) = (h_pred_rles_raw.as_mut(), &pred_geom.rles) {
            dst.push(src[i].clone());
        }
    }
    let (pred_table, pred_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: h_pred_frames,
            track_ids: h_pred_tids,
            classes: h_pred_classes,
            confs: h_pred_confs,
            boxes: h_pred_boxes,
        },
    )?;
    let pred_table_rles = h_pred_rles_raw.map(|r| permute_rles(r, &pred_order));

    let neg_set: FxHashSet<u64> = gt.neg_category_ids().iter().copied().collect();
    let nel_set: FxHashSet<u64> = gt.not_exhaustive_category_ids().iter().copied().collect();

    let gt_src = TaoTrackSource {
        geometry: config.geometry,
        frame_image_ids: &frame_image_ids,
        frames: &gt_frames_0,
        track_ids: &gt_track_ids,
        scores: None,
        given_areas: None,
        crowd: None,
        boxes: gt_geom.boxes.as_deref(),
        rles: gt_geom.rles.as_deref(),
        class_ids: gt_labels,
    };
    let dt_src = TaoTrackSource {
        geometry: config.geometry,
        frame_image_ids: &frame_image_ids,
        frames: &limited_frames,
        track_ids: &pred_track_ids,
        scores: Some(&pred_scores_slice),
        given_areas: None,
        crowd: None,
        boxes: pred_geom.boxes.as_deref(),
        rles: pred_geom.rles.as_deref(),
        class_ids: &pred_labels_slice,
    };
    let mut per_class = BTreeMap::new();
    let mut tao_classes = BTreeMap::new();
    for (&cid, class) in &facts {
        let has_gt = class.has(Fact::GroundTruth);
        let has_pred = class.has(Fact::Predicted);
        let is_neg = neg_set.contains(&cid);
        let is_nel = nel_set.contains(&cid);
        if !(has_gt || (is_neg && has_pred)) {
            continue;
        }

        let (gt_cls, gt_cls_rles) =
            class_slice(seq_name, &gt_table, gt_table_rles.as_deref(), cid)?;
        let (pred_cls, pred_cls_rles) =
            class_slice(seq_name, &pred_table, pred_table_rles.as_deref(), cid)?;

        let result = (|| -> Result<TrackingResult> {
            preprocess::check_unique_ids(seq_name, &gt_cls, &pred_cls)?;
            // Also catch duplicate (track_id, image_id) on GT-empty frames that
            // were dropped from `pred_table` but are retained for TrackMAP.
            let mut seen_dt_pairs: FxHashSet<(u64, usize)> = FxHashSet::default();
            for i in 0..dt_src.class_ids.len() {
                if dt_src.class_ids[i] != cid {
                    continue;
                }
                let tid = dt_src.track_ids[i];
                let f = dt_src.frames[i];
                if !seen_dt_pairs.insert((tid, f)) {
                    return Err(Error::InvalidInput(format!(
                        "sequence {seq_name}, frame {}: prediction track id(s) {tid} appear more than once",
                        f + 1
                    )));
                }
            }
            let (pred_final, pred_rles_final) = preprocess::suppress_tao_unmatched(
                &gt_cls,
                gt_cls_rles.as_deref(),
                pred_cls,
                pred_cls_rles,
                config.geometry,
                is_neg,
                is_nel,
            );
            Ok(evaluate::evaluate_with_geometry(
                &gt_cls,
                gt_cls_rles.as_deref(),
                &pred_final,
                pred_rles_final.as_deref(),
                config.geometry,
                config.clear_threshold,
                config.identity_threshold,
            ))
        })();
        per_class.insert(cid, class_outcome(result)?);

        let gt_tracks = collect_tao_class_tracks(&gt_src, cid, false, TrackAggMode::Tao);
        let dt_tracks = collect_tao_class_tracks(&dt_src, cid, true, TrackAggMode::Tao);
        tao_classes.insert(
            cid,
            TaoClassSeqData::from_tracks(config.geometry, &gt_tracks, &dt_tracks, is_nel, false)?,
        );
    }

    Ok((
        SequenceOutcome {
            name: seq_name.to_owned(),
            num_frames,
            per_class,
            kept_zero_marked: false,
            derived_boxes_from_masks: false,
            tao_data: Some(TaoSeqData {
                classes: tao_classes,
            }),
        },
        facts,
    ))
}

/// One side of a YouTube-VIS sequence as loaded: a row has a box, a mask, or
/// both, and a run reads only its own geometry.
struct YtvisRows<'a> {
    side: Side,
    /// Each row's index in the columns below; `frames` and `track_ids` are in
    /// step with this list, not with the columns.
    rows: &'a [usize],
    frames: &'a [usize],
    track_ids: &'a [u64],
    labels: &'a [u64],
    boxes: Option<Column<'a, [f64; 4]>>,
    masks: Option<&'a Masks>,
    mask_missing: Option<&'a [bool]>,
    mask_unreadable: Option<&'a [bool]>,
}

impl YtvisRows<'_> {
    fn has_box(&self, row: usize) -> bool {
        self.boxes.is_some_and(|b| !b.is_missing(row))
    }

    fn has_mask(&self, row: usize) -> bool {
        self.masks.is_some()
            && !self.mask_missing.is_some_and(|m| m[row])
            && !self.mask_unreadable.is_some_and(|u| u[row])
    }

    /// The rows that carry `geometry`. A row with only the other geometry is
    /// skipped, never converted; a row with neither is an error, and so is a
    /// track left with no row at all.
    fn active(&self, seq_name: &str, geometry: TrackingGeometry) -> Result<YtvisSide> {
        let invalid = |msg: String| Error::InvalidInput(format!("sequence {seq_name}: {msg}"));
        let (side, subject, all_rows) = match self.side {
            Side::GroundTruth => ("ground truth", "ground-truth", "ground-truth annotations"),
            Side::Prediction => ("prediction", "prediction", "predictions"),
        };
        let mut active: Vec<usize> = Vec::with_capacity(self.rows.len());
        let boxes = match geometry {
            TrackingGeometry::Mask => {
                if self.masks.is_none() && !self.rows.is_empty() {
                    return Err(invalid(format!("{all_rows} have no masks")));
                }
                if let Some(unreadable) = self.mask_unreadable
                    && let Some(bad) = self.rows.iter().find(|&&row| unreadable[row])
                {
                    return Err(invalid(match self.side {
                        Side::GroundTruth => format!("{subject} row {bad} has unreadable mask"),
                        Side::Prediction => format!("{all_rows} have unreadable masks"),
                    }));
                }
                for (pos, &row) in self.rows.iter().enumerate() {
                    if self.has_mask(row) {
                        active.push(pos);
                    } else if !self.has_box(row) {
                        return Err(invalid(format!("{subject} row {row} is missing mask")));
                    }
                }
                None
            }
            TrackingGeometry::Box => {
                if self.boxes.is_none() && !self.rows.is_empty() {
                    return Err(invalid(format!("{all_rows} have no boxes")));
                }
                let mut boxes = Vec::with_capacity(self.rows.len());
                for (pos, &row) in self.rows.iter().enumerate() {
                    if let Some(&b) = self.boxes.as_ref().and_then(|col| col.get(row)) {
                        validate_box(seq_name, side, row, b)?;
                        validate_box_area(seq_name, side, row, b)?;
                        active.push(pos);
                        boxes.push(b);
                    } else if !self.has_mask(row) {
                        return Err(invalid(format!("{subject} row {row} is missing bbox")));
                    }
                }
                Some(boxes)
            }
        };

        let rows: Vec<usize> = active.iter().map(|&pos| self.rows[pos]).collect();
        let rles = match (geometry, self.masks) {
            (TrackingGeometry::Mask, Some(masks)) => Some(masks.to_rles_at(&rows)?),
            (TrackingGeometry::Mask, None) => Some(Vec::new()),
            (TrackingGeometry::Box, _) => None,
        };

        let track = |pos: usize| (self.labels[self.rows[pos]], self.track_ids[pos]);
        let active_tracks: FxHashSet<(u64, u64)> = active.iter().map(|&pos| track(pos)).collect();
        if let Some((label, id)) = (0..self.rows.len())
            .map(track)
            .find(|key| !active_tracks.contains(key))
        {
            return Err(invalid(format!(
                "{subject} track {id} (category {label}) has zero active {} rows",
                geometry.as_str()
            )));
        }

        Ok(YtvisSide {
            frames: active.iter().map(|&pos| self.frames[pos]).collect(),
            track_ids: active.iter().map(|&pos| self.track_ids[pos]).collect(),
            labels: rows.iter().map(|&row| self.labels[row]).collect(),
            classes: rows
                .iter()
                .map(|&row| label_to_i64(seq_name, side, row, self.labels[row]))
                .collect::<Result<_>>()?,
            rows,
            boxes,
            rles,
        })
    }
}

/// The rows of one side that a YouTube-VIS run reads, every list in step.
struct YtvisSide {
    rows: Vec<usize>,
    frames: Vec<usize>,
    track_ids: Vec<u64>,
    labels: Vec<u64>,
    classes: Vec<i64>,
    boxes: Option<Vec<[f64; 4]>>,
    rles: Option<Vec<Rle>>,
}

impl YtvisSide {
    fn frame_rles(&self) -> impl Iterator<Item = (usize, &Rle)> {
        self.frames.iter().copied().zip(self.rles.iter().flatten())
    }

    /// The table HOTA, CLEAR, and Identity read, and its rows' masks.
    fn table(
        &self,
        seq_name: &str,
        num_frames: usize,
        confs: Vec<f64>,
    ) -> Result<(TrackTable, Option<Vec<Rle>>)> {
        let (table, order) = build_track_table(
            seq_name,
            num_frames,
            TrackColumns {
                frame_ids: self.frames.clone(),
                track_ids: self.track_ids.clone(),
                classes: self.classes.clone(),
                confs,
                boxes: self.boxes.clone(),
            },
        )?;
        let rles = self.rles.clone().map(|r| permute_rles(r, &order));
        Ok((table, rles))
    }

    /// The rows TrackMAP's tracks are built from.
    fn track_source<'a>(
        &'a self,
        geometry: TrackingGeometry,
        frame_image_ids: &'a [u64],
    ) -> TaoTrackSource<'a> {
        TaoTrackSource {
            geometry,
            frame_image_ids,
            frames: &self.frames,
            track_ids: &self.track_ids,
            scores: None,
            given_areas: None,
            crowd: None,
            boxes: self.boxes.as_deref(),
            rles: self.rles.as_deref(),
            class_ids: &self.labels,
        }
    }
}

/// Evaluates one `Benchmark::YouTubeVis` sequence (mask or box geometry).
fn evaluate_typed_ytvis(
    config: Config,
    gt: &Sequence,
    pred: &Predictions,
    pred_indices: &[usize],
    pred_frames: &[usize],
    listed: &Classes,
) -> Result<(SequenceOutcome, BTreeMap<u64, ClassFacts>)> {
    let seq_name = gt.name();
    let num_frames = gt.num_frames();
    let anns = gt.annotations();
    let frame_image_ids: Vec<u64> = gt.frames().iter().map(crate::data::Image::id).collect();

    let mut predicted = pred_indices.iter().map(|&i| pred.labels()[i]);
    let facts = class_facts(config.benchmark, listed, Some((anns, &mut predicted)));

    let pred_scores_all = extract_pred_scores(seq_name, pred, pred_indices, "YouTubeVIS")?;
    let pred_track_ids_all = extract_pred_track_ids(seq_name, pred, pred_indices)?;

    // Every ground-truth row needs a track id, a crowd row included.
    let gt_labels = anns.labels();
    let gt_areas_col = anns.areas();
    let mut gt_track_ids_all = Vec::with_capacity(anns.len());
    for (i, &label) in gt_labels.iter().enumerate() {
        let tid = gt_track_id(seq_name, anns, i)?;
        label_to_i64(seq_name, "ground truth", i, label)?;
        if let Some(a) = gt_areas_col.and_then(|c| c.get(i).copied())
            && !a.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: ground-truth row {i}: area {a} is not finite"
            )));
        }
        gt_track_ids_all.push(tid);
    }
    let gt_rows_all: Vec<usize> = (0..anns.len()).collect();
    let gt_frames_all: Vec<usize> = anns
        .frame_ids()
        .unwrap_or(&[])
        .iter()
        .map(|&f| f as usize - 1)
        .collect();

    let gt_side = YtvisRows {
        side: Side::GroundTruth,
        rows: &gt_rows_all,
        frames: &gt_frames_all,
        track_ids: &gt_track_ids_all,
        labels: gt_labels,
        boxes: anns.boxes_xywh(),
        masks: anns.masks(),
        mask_missing: anns.mask_missing(),
        mask_unreadable: anns.mask_unreadable(),
    }
    .active(seq_name, config.geometry)?;
    let pred_side = YtvisRows {
        side: Side::Prediction,
        rows: pred_indices,
        frames: pred_frames,
        track_ids: &pred_track_ids_all,
        labels: pred.labels(),
        boxes: pred.boxes_xywh(),
        masks: pred.masks(),
        mask_missing: pred.mask_missing(),
        mask_unreadable: pred.mask_unreadable(),
    }
    .active(seq_name, config.geometry)?;
    check_frame_mask_dims(
        seq_name,
        num_frames,
        gt_side.frame_rles().chain(pred_side.frame_rles()),
    )?;

    let gt_areas: Vec<Option<f64>> = gt_side
        .rows
        .iter()
        .map(|&row| gt_areas_col.and_then(|c| c.get(row).copied()))
        .collect();
    let gt_crowd: Vec<bool> = gt_side.rows.iter().map(|&row| anns.crowd()[row]).collect();
    let pred_scores: Vec<f64> = pred_side
        .rows
        .iter()
        .map(|&row| pred_scores_all.expect("non-empty has scores")[row])
        .collect();

    let gt_confs = vec![1.0; gt_side.rows.len()];
    let (gt_table, gt_table_rles) = gt_side.table(seq_name, num_frames, gt_confs)?;
    let (pred_table, pred_table_rles) =
        pred_side.table(seq_name, num_frames, pred_scores.clone())?;
    let gt_src = TaoTrackSource {
        given_areas: Some(&gt_areas),
        crowd: Some(&gt_crowd),
        ..gt_side.track_source(config.geometry, &frame_image_ids)
    };
    let dt_src = TaoTrackSource {
        scores: Some(&pred_scores),
        ..pred_side.track_source(config.geometry, &frame_image_ids)
    };

    let mut per_class = BTreeMap::new();
    let mut ytvis_classes = BTreeMap::new();
    for (&cid, class) in &facts {
        if !(class.has(Fact::AskedFor)
            || class.has(Fact::GroundTruth)
            || class.has(Fact::IgnoreRow)
            || class.has(Fact::Predicted))
        {
            continue;
        }

        let (gt_cls, gt_cls_rles) =
            class_slice(seq_name, &gt_table, gt_table_rles.as_deref(), cid)?;
        let (pred_cls, pred_cls_rles) =
            class_slice(seq_name, &pred_table, pred_table_rles.as_deref(), cid)?;
        let result = preprocess::check_unique_ids(seq_name, &gt_cls, &pred_cls).map(|()| {
            evaluate::evaluate_with_geometry(
                &gt_cls,
                gt_cls_rles.as_deref(),
                &pred_cls,
                pred_cls_rles.as_deref(),
                config.geometry,
                config.clear_threshold,
                config.identity_threshold,
            )
        });
        per_class.insert(cid, class_outcome(result)?);

        let mode = TrackAggMode::YouTubeVis;
        let gt_tracks = collect_tao_class_tracks(&gt_src, cid, false, mode);
        let dt_tracks = collect_tao_class_tracks(&dt_src, cid, true, mode);
        ytvis_classes.insert(
            cid,
            TaoClassSeqData::from_tracks(config.geometry, &gt_tracks, &dt_tracks, false, true)?,
        );
    }

    Ok((
        SequenceOutcome {
            name: seq_name.to_owned(),
            num_frames,
            per_class,
            kept_zero_marked: false,
            derived_boxes_from_masks: false,
            tao_data: Some(TaoSeqData {
                classes: ytvis_classes,
            }),
        },
        facts,
    ))
}

struct TypedInputs<'a> {
    config: Config,
    gt: &'a Sequence,
    pred: &'a Predictions,
    pred_indices: &'a [usize],
    pred_frames: &'a [usize],
    pred_track_ids: Vec<u64>,
    gt_geom: SideGeometry,
    pred_geom: SideGeometry,
    derived_boxes_from_masks: bool,
}

fn evaluate_typed_mots(inputs: TypedInputs<'_>) -> Result<SequenceOutcome> {
    let TypedInputs {
        config,
        gt,
        pred,
        pred_indices,
        pred_frames,
        pred_track_ids,
        gt_geom,
        pred_geom,
        derived_boxes_from_masks,
    } = inputs;
    let seq_name = gt.name();
    let num_frames = gt.num_frames();
    let anns = gt.annotations();
    let gt_fids = anns.frame_ids().unwrap_or(&[]);
    let gt_tids = anns.track_ids();
    let gt_crowd = anns.crowd();
    let gt_labels = anns.labels();

    let mut fg_frame_ids = Vec::new();
    let mut fg_track_ids = Vec::new();
    let mut fg_classes = Vec::new();
    let mut fg_confs = Vec::new();
    let mut fg_boxes = gt_geom.boxes.as_ref().map(|_| Vec::new());
    let mut fg_rles_raw = gt_geom.rles.as_ref().map(|_| Vec::new());
    let mut gt_ignore_rles = vec![Vec::new(); num_frames];
    let mut gt_ignore_boxes = vec![Vec::new(); num_frames];
    let mut gt_rles_iter = gt_geom.rles.map(IntoIterator::into_iter);

    for i in 0..anns.len() {
        let f = gt_fids[i] as usize - 1;
        let rle = gt_rles_iter.as_mut().and_then(Iterator::next);
        let is_ignore = gt_crowd[i] || gt_labels[i] == preprocess::MOTS_IGNORE as u64;
        if is_ignore {
            if let Some(r) = rle {
                gt_ignore_rles[f].push(r);
            }
            if let Some(boxes) = &gt_geom.boxes {
                gt_ignore_boxes[f].push(boxes[i]);
            }
        } else {
            let tid = gt_tids
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {seq_name}: annotations must carry a track_ids column"
                    ))
                })?
                .get(i)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "sequence {seq_name}: non-ignore row {i} is missing track_id"
                    ))
                })?;
            fg_frame_ids.push(f);
            fg_track_ids.push(tid);
            fg_classes.push(label_to_i64(seq_name, "ground truth", i, gt_labels[i])?);
            fg_confs.push(1.0);
            if let (Some(dst), Some(src)) = (fg_boxes.as_mut(), &gt_geom.boxes) {
                dst.push(src[i]);
            }
            if let (Some(dst), Some(r)) = (fg_rles_raw.as_mut(), rle) {
                dst.push(r);
            }
        }
    }

    let (gt_raw, gt_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: fg_frame_ids,
            track_ids: fg_track_ids,
            classes: fg_classes,
            confs: fg_confs,
            boxes: fg_boxes,
        },
    )?;
    let gt_rles = fg_rles_raw.map(|r| permute_rles(r, &gt_order));

    let (pred_raw, pred_rles) = build_pred_track_table(
        seq_name,
        num_frames,
        PredSlice {
            pred,
            indices: pred_indices,
            frames: pred_frames,
            track_ids: pred_track_ids,
            geom: pred_geom,
        },
        false,
    )?;

    let result = config.evaluate_mots(MotsSeqData {
        name: seq_name,
        num_frames,
        gt_raw,
        gt_rles,
        gt_ignore_rles,
        gt_ignore_boxes,
        pred_raw,
        pred_rles,
    })?;

    Ok(SequenceOutcome {
        name: seq_name.to_owned(),
        num_frames,
        per_class: BTreeMap::from([(MOTS_PEDESTRIAN as u64, Ok(result))]),
        kept_zero_marked: false,
        derived_boxes_from_masks,
        tao_data: None,
    })
}

fn evaluate_typed_mot_challenge(
    benchmark: Benchmark,
    inputs: TypedInputs<'_>,
) -> Result<SequenceOutcome> {
    let TypedInputs {
        config,
        gt,
        pred,
        pred_indices,
        pred_frames,
        pred_track_ids,
        gt_geom,
        pred_geom,
        derived_boxes_from_masks: _,
    } = inputs;
    let seq_name = gt.name();
    let num_frames = gt.num_frames();
    let anns = gt.annotations();
    let gt_fids = anns.frame_ids().unwrap_or(&[]);
    let gt_labels = anns.labels();
    let gt_raw_cls = anns.table().i64_col(cols::RAW_CLASS_ID);
    let gt_conf_col = anns.table().f64_col(cols::CONF);
    let gt_zm_col = anns.table().bool_col(cols::ZERO_MARKED);
    let gt_crowd = anns.crowd();

    let mut gt_frame_ids = Vec::with_capacity(anns.len());
    let mut gt_track_ids = Vec::with_capacity(anns.len());
    let mut gt_classes = Vec::with_capacity(anns.len());
    let mut gt_confs = Vec::with_capacity(anns.len());

    for i in 0..anns.len() {
        let tid = gt_track_id(seq_name, anns, i)?;
        let raw_c = match gt_raw_cls {
            Some(c) => c[i],
            None => label_to_i64(seq_name, "ground truth", i, gt_labels[i])?,
        };
        let conf = match (gt_conf_col, gt_zm_col) {
            (Some(c), _) => {
                if !c[i].is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "sequence {seq_name}: ground-truth row {i}: confidence {} is not finite",
                        c[i]
                    )));
                }
                c[i]
            }
            (None, Some(z)) => {
                if z[i] {
                    0.0
                } else {
                    1.0
                }
            }
            (None, None) => 1.0,
        };
        // MOTChallenge marks a row "do not evaluate" with `conf` 0. `crowd`
        // is how a `Sequence` built from arrays says the same.
        let conf = if gt_crowd[i] { 0.0 } else { conf };
        gt_frame_ids.push(gt_fids[i] as usize - 1);
        gt_track_ids.push(tid);
        gt_classes.push(raw_c);
        gt_confs.push(conf);
    }

    let (gt_raw, gt_order) = build_track_table(
        seq_name,
        num_frames,
        TrackColumns {
            frame_ids: gt_frame_ids,
            track_ids: gt_track_ids,
            classes: gt_classes,
            confs: gt_confs,
            boxes: gt_geom.boxes,
        },
    )?;
    let gt_rles = gt_geom.rles.map(|r| permute_rles(r, &gt_order));

    let (pred_raw, pred_rles) = build_pred_track_table(
        seq_name,
        num_frames,
        PredSlice {
            pred,
            indices: pred_indices,
            frames: pred_frames,
            track_ids: pred_track_ids,
            geom: pred_geom,
        },
        true,
    )?;

    if config.geometry == TrackingGeometry::Mask {
        let empty_ignore = vec![Vec::new(); num_frames];
        preprocess::validate_same_frame_mask_dims(
            seq_name,
            num_frames,
            &gt_raw,
            gt_rles.as_deref().unwrap_or(&[]),
            &empty_ignore,
            &pred_raw,
            pred_rles.as_deref().unwrap_or(&[]),
        )?;
    }

    preprocess::check_unique_ids(seq_name, &gt_raw, &pred_raw)?;
    let preprocess::CleanedTables {
        gt: gt_clean,
        gt_rles: gt_rles_clean,
        pred: pred_clean,
        pred_rles: pred_rles_clean,
    } = preprocess::clean_with_geometry(
        seq_name,
        Some(benchmark),
        gt_raw,
        gt_rles,
        pred_raw,
        pred_rles,
        config.geometry,
    )?;

    let res = evaluate::evaluate_with_geometry(
        &gt_clean,
        gt_rles_clean.as_deref(),
        &pred_clean,
        pred_rles_clean.as_deref(),
        config.geometry,
        config.clear_threshold,
        config.identity_threshold,
    );

    Ok(SequenceOutcome {
        name: seq_name.to_owned(),
        num_frames,
        per_class: BTreeMap::from([(1, Ok(res))]),
        kept_zero_marked: false,
        derived_boxes_from_masks: false,
        tao_data: None,
    })
}

/// TrackEval's summary tables: each metric's `summary_fields`.
const SUMMARY_TABLES: [(&str, &[&str]); 4] = [
    (
        "HOTA",
        &[
            "HOTA",
            "DetA",
            "AssA",
            "DetRe",
            "DetPr",
            "AssRe",
            "AssPr",
            "LocA",
            "OWTA",
            "HOTA(0)",
            "LocA(0)",
            "HOTALocA(0)",
        ],
    ),
    (
        "CLEAR",
        &[
            "MOTA", "MOTP", "MODA", "CLR_Re", "CLR_Pr", "MTR", "PTR", "MLR", "sMOTA", "CLR_TP",
            "CLR_FN", "CLR_FP", "IDSW", "MT", "PT", "ML", "Frag",
        ],
    ),
    ("Identity", &["IDF1", "IDR", "IDP", "IDTP", "IDFN", "IDFP"]),
    ("Count", &["Dets", "GT_Dets", "IDs", "GT_IDs"]),
];

/// Whether a [`METRIC_NAMES`] entry is an object/ID count summed across classes.
fn is_summed_count(name: &str) -> bool {
    matches!(
        name,
        "CLR_TP"
            | "CLR_FN"
            | "CLR_FP"
            | "IDSW"
            | "MT"
            | "PT"
            | "ML"
            | "Frag"
            | "HOTA_TP"
            | "HOTA_FN"
            | "HOTA_FP"
            | "IDTP"
            | "IDFN"
            | "IDFP"
            | "Dets"
            | "GT_Dets"
            | "IDs"
            | "GT_IDs"
    )
}

/// Whether a [`METRIC_NAMES`] entry is a count, printed whole, rather than a
/// score, printed in percent.
fn is_count(name: &str) -> bool {
    is_summed_count(name) || name == "CLR_Frames"
}
