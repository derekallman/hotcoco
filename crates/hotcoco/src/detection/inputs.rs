//! What [`DetectionEval`](super::DetectionEval)'s updates were given, kept for
//! the analyses that read boxes and masks rather than matches: TIDE, the
//! confusion matrix, and per-image diagnostics.
//!
//! An update's inputs are shared, not copied: a dataset and predictions the
//! caller holds cost nothing more here. [`Kept::joined`] makes them the inputs
//! of one batch evaluation, whatever updates they came in.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::coco::{COCO, DetectionColumns, GtSource};
use crate::error::Result;
use crate::predictions::BoxDetections;
use crate::types::{Category, Dataset, Segmentation};

use super::dets::DtSource;

/// The ground truth and detections of one update.
#[derive(Clone)]
pub(super) struct Inputs {
    gt: GtSource,
    dt: DtSource,
    /// The images matched, as the sources number them.
    ids: Vec<u64>,
    /// What to add to a source's image id for the evaluator's: 0 unless a
    /// merge numbered the images again.
    offset: u64,
    /// Whether the annotation ids are row numbers, counted from 1 because the
    /// caller gave none, rather than a dataset's own.
    numbered: bool,
}

impl Inputs {
    pub(super) fn new(gt: GtSource, dt: DtSource, ids: Vec<u64>, numbered: bool) -> Self {
        Inputs {
            gt,
            dt,
            ids,
            offset: 0,
            numbered,
        }
    }
}

/// The inputs of the updates so far, or that some are gone.
///
/// Those of a run fed whole files, one update of a dataset, are kept
/// unasked: the caller has loaded them anyway. A loop's are kept only when
/// asked for (`always`), since every batch would otherwise stay in memory.
#[derive(Clone, Default)]
pub(super) struct Kept {
    always: bool,
    updates: Vec<Inputs>,
    /// An update's inputs were not kept, so an analysis would read part of
    /// the run.
    incomplete: bool,
}

/// One update's [`Inputs`] as a saved state holds them.
#[derive(Serialize, Deserialize)]
pub(super) struct InputsState {
    gt: Dataset,
    dt: DtState,
    ids: Vec<u64>,
    offset: u64,
    numbered: bool,
}

/// One update's detections as a saved state holds them.
#[derive(Serialize, Deserialize)]
enum DtState {
    /// Image, class, box, and score: a fifth of the text of the record a box
    /// has once loaded, and a box run has millions.
    Boxes(Vec<(u64, u64, [f64; 4], f64)>),
    Records(Dataset),
}

impl Kept {
    pub(super) fn new(always: bool) -> Self {
        Kept {
            always,
            ..Default::default()
        }
    }

    /// Whether every update's inputs are kept, a loop's included.
    pub(super) fn always(&self) -> bool {
        self.always
    }

    /// Whether to keep the next update's inputs. `whole` says it is a dataset
    /// and its predictions rather than a batch of images.
    pub(super) fn wants(&self, whole: bool) -> bool {
        self.always || (whole && self.updates.is_empty() && !self.incomplete)
    }

    /// Record an update: its inputs, or `None` for one whose inputs were not
    /// [wanted](Self::wants), which lets go of the earlier ones too.
    pub(super) fn push(&mut self, inputs: Option<Inputs>) {
        match inputs {
            Some(inputs) => self.updates.push(inputs),
            None => {
                self.updates.clear();
                self.incomplete = true;
            }
        }
    }

    /// Append `other`'s updates, their image ids moved up by `offset`.
    pub(super) fn merge(&mut self, other: Kept, offset: u64) {
        self.incomplete |= other.incomplete;
        self.updates
            .extend(other.updates.into_iter().map(|inputs| Inputs {
                offset: inputs.offset + offset,
                ..inputs
            }));
        if self.incomplete || (!self.always && self.updates.len() > 1) {
            self.push(None);
        }
    }

    /// The updates as one: the ground truth of the images matched, and the
    /// detections. `None` when an update's inputs were not kept.
    ///
    /// One update is handed over as it came. Several become one set of
    /// records, an image given twice read from the later update, as its
    /// matches are. A detection's id is then its row number over every update,
    /// from 1. An annotation keeps its dataset's id, unless some update gave
    /// none or two share one: then it is the row number too.
    pub(super) fn joined(&self, categories: &[Category]) -> Option<(GtSource, DtSource)> {
        if self.incomplete {
            return None;
        }
        // Its offset is 0: a merge moves an update up by the images of the
        // updates before it.
        if let [only] = self.updates.as_slice() {
            return Some((only.gt.clone(), only.dt.clone()));
        }
        // The update each image is read from: the last to give it.
        let mut from: FxHashMap<u64, usize> = FxHashMap::default();
        for (at, inputs) in self.updates.iter().enumerate() {
            from.extend(inputs.ids.iter().map(|&id| (id + inputs.offset, at)));
        }
        let (mut gt, mut dt) = (Dataset::default(), Dataset::default());
        // Each annotation's row number, beside `gt.annotations`.
        let mut gt_rows: Vec<u64> = Vec::new();
        // How many annotations and detections the earlier updates were given.
        let mut before = (0, 0);
        for (at, inputs) in self.updates.iter().enumerate() {
            let read = |id: u64| {
                let id = id + inputs.offset;
                (from.get(&id) == Some(&at)).then_some(id)
            };
            let records = inputs.gt.records();
            gt.images
                .extend(records.dataset.images.iter().filter_map(|image| {
                    let id = read(image.id)?;
                    let mut image = image.clone();
                    image.id = id;
                    Some(image)
                }));
            for (row, ann) in (1u64..).zip(&records.dataset.annotations) {
                if let Some(image_id) = read(ann.image_id) {
                    gt_rows.push(before.0 + row);
                    let mut ann = ann.clone();
                    ann.image_id = image_id;
                    gt.annotations.push(ann);
                }
            }
            let records = inputs.dt.records();
            dt.annotations
                .extend(records.dataset.annotations.iter().filter_map(|ann| {
                    let image_id = read(ann.image_id)?;
                    let mut ann = ann.clone();
                    ann.image_id = image_id;
                    ann.id += before.1;
                    Some(ann)
                }));
            before.0 += inputs.gt.len() as u64;
            before.1 += inputs.dt.len() as u64;
        }
        if self.updates.iter().any(|inputs| inputs.numbered) || shares_an_id(&gt) {
            for (ann, row) in gt.annotations.iter_mut().zip(gt_rows) {
                ann.id = row;
            }
        }
        gt.categories = categories.to_vec();
        dt.images.clone_from(&gt.images);
        dt.categories.clone_from(&gt.categories);
        Some((
            GtSource::Records(Arc::new(COCO::from_dataset(gt))),
            DtSource::Records(Arc::new(COCO::from_dataset(dt))),
        ))
    }

    /// The ids of the annotations a saved state holds, for one that holds
    /// them as their dataset gave them.
    pub(super) fn saved_annotation_ids(&self) -> Vec<u64> {
        if self.incomplete || !self.always {
            return Vec::new();
        }
        let given = self.updates.iter().filter(|inputs| !inputs.numbered);
        given
            .flat_map(|inputs| {
                let records = inputs.gt.records();
                let ids: Vec<u64> = (records.dataset.annotations.iter())
                    .map(|ann| ann.id)
                    .collect();
                ids
            })
            .collect()
    }

    /// What a saved state holds, or `None` where the restored evaluator will
    /// have no inputs: a whole-file run's, kept unasked, so that a state is
    /// only as large as asked for, and a number the state cannot hold, which
    /// JSON would read back as missing.
    pub(super) fn state(&self) -> Option<Vec<InputsState>> {
        if self.incomplete || (!self.always && !self.updates.is_empty()) {
            return None;
        }
        (self.updates.iter())
            .map(|inputs| {
                let gt = inputs.gt.records();
                Some(InputsState {
                    gt: is_finite(&gt.dataset).then(|| gt.dataset.clone())?,
                    dt: DtState::of(&inputs.dt)?,
                    ids: inputs.ids.clone(),
                    offset: inputs.offset,
                    numbered: inputs.numbered,
                })
            })
            .collect()
    }

    /// The inputs a saved state held.
    ///
    /// # Errors
    ///
    /// Detections no evaluator could have held, from bytes that were changed.
    pub(super) fn restored(always: bool, state: Option<Vec<InputsState>>) -> Result<Self> {
        Ok(Kept {
            always,
            incomplete: state.is_none(),
            updates: (state.into_iter().flatten())
                .map(|state| {
                    let gt = GtSource::Records(Arc::new(COCO::from_dataset(state.gt)));
                    Ok(Inputs {
                        dt: state.dt.source(&gt)?,
                        gt,
                        ids: state.ids,
                        offset: state.offset,
                        numbered: state.numbered,
                    })
                })
                .collect::<Result<_>>()?,
        })
    }
}

impl DtState {
    /// `None` for detections with a number JSON cannot hold.
    fn of(dt: &DtSource) -> Option<Self> {
        if let DtSource::Columns(columns) = dt
            && let Some(dets) = columns.to_box_detections()
        {
            let keys = dets.image_ids.into_iter().zip(dets.category_ids);
            return (keys.zip(dets.boxes).zip(dets.scores))
                .map(|(((image, class), b), score)| {
                    let finite = score.is_finite() && b.iter().all(|v| v.is_finite());
                    finite.then_some((image, class, b, score))
                })
                .collect::<Option<_>>()
                .map(DtState::Boxes);
        }
        let dt = dt.records();
        is_finite(&dt.dataset).then(|| DtState::Records(dt.dataset.clone()))
    }

    fn source(self, gt: &GtSource) -> Result<DtSource> {
        Ok(match self {
            DtState::Records(dataset) => DtSource::Records(Arc::new(COCO::from_dataset(dataset))),
            DtState::Boxes(rows) => {
                let mut dets = BoxDetections::default();
                for (image, class, b, score) in rows {
                    dets.image_ids.push(image);
                    dets.category_ids.push(class);
                    dets.boxes.push(b);
                    dets.scores.push(score);
                }
                let columns = DetectionColumns::from_box_detections(gt.clone(), &dets, None)?;
                DtSource::Columns(Arc::new(columns))
            }
        })
    }
}

/// Whether every score and coordinate of `dataset` is a finite number.
fn is_finite(dataset: &Dataset) -> bool {
    let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
    dataset.annotations.iter().all(|ann| {
        finite(ann.score.as_slice())
            && finite(ann.area.as_slice())
            && ann.bbox.is_none_or(|b| finite(&b))
            && ann.obb.as_deref().is_none_or(|b| finite(b))
            && ann.keypoints.as_deref().is_none_or(finite)
            && match &ann.segmentation {
                Some(Segmentation::Polygon(polygons)) => polygons.iter().all(|p| finite(p)),
                Some(Segmentation::Rect(b)) => finite(b),
                _ => true,
            }
    })
}

/// Whether two annotations of `dataset` have one id.
fn shares_an_id(dataset: &Dataset) -> bool {
    let mut seen = FxHashSet::default();
    !dataset.annotations.iter().all(|ann| seen.insert(ann.id))
}
