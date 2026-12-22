//! Where an evaluation reads its detections: always a
//! [`DetectionTable`], with the grouping index and the id lookup of the
//! results set it was filled from, and its ground truth the same way: a
//! [`GroundTruthTable`] with the index and id lookup of the dataset.
//!
//! The table comes from a results [`COCO`]'s records, or is the one a
//! [`DetectionColumns`] kept for an array of boxes. Both are the same results
//! set — [`DetectionColumns::coco`] is the `COCO` — with the same ids and the
//! same index, so the matcher cannot tell which it was handed.

use std::sync::Arc;

use crate::ann_index::{AnnIndex, IdIndex};
use crate::coco::{COCO, DetectionColumns, GroundTruthColumns};
use crate::error::{Error, Result};
use crate::mask::MaskView;
use crate::params::IouType;
use crate::primitives::sim::{GtPose, SimKind};
use crate::table::{DetectionTable, GroundTruthTable, GtFlags};

use super::EvalMode;

/// The fields of a detection the matcher reads.
#[derive(Debug, Clone, Copy)]
pub(super) struct DtRef {
    pub(super) id: u64,
    pub(super) score: f64,
    pub(super) area: f64,
}

/// The fields of a ground truth the matcher reads.
#[derive(Debug, Clone, Copy)]
pub(super) struct GtRef {
    pub(super) id: u64,
    pub(super) area: f64,
    pub(super) flags: GtFlags,
}

/// The ground truth of one evaluation, borrowed: its table, with the grouping
/// index and id lookup of the dataset it was filled from.
#[derive(Clone, Copy)]
pub(super) struct Gts<'a> {
    index: &'a AnnIndex,
    ids: &'a IdIndex,
    table: &'a GroundTruthTable,
    source: &'a GtHandle,
}

impl<'a> Gts<'a> {
    /// The ids by image and by (image, category), in array order.
    pub(super) fn index(self) -> &'a AnnIndex {
        self.index
    }

    /// How many annotations.
    pub(super) fn len(self) -> usize {
        self.table.len()
    }

    /// The records, which every geometry but a box is still read from. For a
    /// ground truth that came as columns, this call is what builds them.
    pub(super) fn records(self) -> &'a COCO {
        self.source.coco()
    }

    /// The ground truth with `id`.
    pub(super) fn get(self, id: u64) -> Option<GtRef> {
        let i = self.ids.position(id)?;
        Some(GtRef {
            id,
            area: self.table.area(i),
            flags: self.table.flags(i),
        })
    }

    /// The box of the ground truth with `id`, and its flags.
    pub(super) fn bbox(self, id: u64) -> Option<([f64; 4], GtFlags)> {
        let i = self.ids.position(id)?;
        Some((self.table.bbox(i)?, self.table.flags(i)))
    }

    /// The mask of the ground truth with `id`, as [`COCO::ann_mask`]
    /// gives it for its record: read off the record, or for a ground truth
    /// held as columns off the columns, an RLE they hold lent.
    pub(super) fn mask(self, id: u64) -> Option<MaskView<'a>> {
        match self.source {
            GtHandle::Records { coco, .. } => coco.ann_mask(coco.get_ann(id)?),
            GtHandle::Columns(columns) => columns.mask_view(self.ids.position(id)?),
        }
    }

    /// What OKS reads of the ground truth with `id`: its keypoints, empty
    /// for one without, its area, and its box, zeros for one without. Read
    /// off its record, or for a ground truth held as columns off the table,
    /// with the keypoints borrowed from the columns.
    pub(super) fn pose(self, id: u64) -> Option<GtPose<'a>> {
        match self.source {
            GtHandle::Records { coco, .. } => {
                let ann = coco.get_ann(id)?;
                Some(GtPose {
                    keypoints: ann.keypoints.as_deref().unwrap_or(&[]),
                    area: ann.area.unwrap_or(0.0),
                    bbox: ann.bbox.unwrap_or([0.0; 4]),
                })
            }
            GtHandle::Columns(columns) => {
                let i = self.ids.position(id)?;
                Some(GtPose {
                    keypoints: columns.keypoints(i),
                    area: self.table.area(i),
                    bbox: self.table.bbox(i).unwrap_or([0.0; 4]),
                })
            }
        }
    }
}

/// Whether a run of `iou_type` under `eval_mode` reads a ground truth held as
/// columns without its records: a box, keypoint, or mask run under the COCO
/// or LVIS protocol, which reads the table, the index, the keypoints and
/// masks the columns lend, and the two lists LVIS keeps on an image. An
/// oriented-box run reads its geometry off a record, and Open Images expands
/// the records.
pub(super) fn reads_columns(iou_type: IouType, eval_mode: EvalMode) -> bool {
    matches!(
        SimKind::from(iou_type),
        SimKind::Bbox | SimKind::Oks | SimKind::Mask
    ) && matches!(eval_mode, EvalMode::Coco | EvalMode::Lvis)
}

/// An evaluator's ground truth, owned: a `COCO` and the table filled from it,
/// or the columns of a [`data::Dataset`](crate::data::Dataset), for a run
/// that [`reads_columns`]. Their `COCO` is built the first time something
/// reads the records, which a box, keypoint, or mask evaluation does not. The
/// mirror of [`DtHandle`].
pub(super) enum GtHandle {
    Records {
        coco: Arc<COCO>,
        table: GroundTruthTable,
    },
    Columns(Arc<GroundTruthColumns>),
}

impl GtHandle {
    /// The handle of a ground-truth `COCO`: its table is filled here, so the
    /// records must be the ones the evaluation is to read, with their areas
    /// filled.
    pub(super) fn records(coco: Arc<COCO>) -> Self {
        let table = GroundTruthTable::from_records(&coco.dataset.annotations);
        GtHandle::Records { coco, table }
    }

    /// Make ready what the IoU kernel of `kind` reads, before the fan-out
    /// that reads it: the table's box column for a box run over records, and
    /// the records for a geometry the columns do not hold. Columns hold their
    /// boxes from the start and lend their keypoints.
    pub(super) fn prepare(&mut self, kind: SimKind) {
        match self {
            GtHandle::Records { coco, table } => {
                if kind == SimKind::Bbox {
                    table.fill_boxes(&coco.dataset.annotations);
                }
            }
            GtHandle::Columns(columns) => {
                if kind == SimKind::Obb {
                    let _ = columns.coco();
                }
            }
        }
    }

    /// What [`COCO::check_mask_dims`] says of the ground truth, without
    /// building records for one held as columns.
    pub(super) fn check_mask_dims(
        &self,
        img_ids: &[u64],
        cat_ids: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        match self {
            GtHandle::Records { coco, .. } => coco.check_mask_dims(img_ids, cat_ids),
            GtHandle::Columns(columns) => columns.check_mask_dims(img_ids, cat_ids),
        }
    }

    /// `(image id, neg_category_ids, not_exhaustive_category_ids)` for every
    /// image with an entry in either list, in list order: what the LVIS
    /// protocol reads of an image.
    pub(super) fn image_lists(&self) -> Box<dyn Iterator<Item = (u64, &[u64], &[u64])> + '_> {
        match self {
            GtHandle::Records { coco, .. } => Box::new(
                (coco.dataset.images.iter())
                    .filter(|img| {
                        !img.neg_category_ids.is_empty()
                            || !img.not_exhaustive_category_ids.is_empty()
                    })
                    .map(|img| {
                        (
                            img.id,
                            img.neg_category_ids.as_slice(),
                            img.not_exhaustive_category_ids.as_slice(),
                        )
                    }),
            ),
            GtHandle::Columns(columns) => Box::new(
                (columns.view().lists.iter())
                    .map(|(id, neg, not_ex)| (*id, neg.as_slice(), not_ex.as_slice())),
            ),
        }
    }

    /// What the matcher reads.
    pub(super) fn gts(&self) -> Gts<'_> {
        match self {
            GtHandle::Records { coco, table } => Gts {
                index: coco.ann_index(),
                ids: coco.id_index(),
                table,
                source: self,
            },
            GtHandle::Columns(columns) => {
                let view = columns.view();
                Gts {
                    index: &view.index,
                    ids: &view.ids,
                    table: &view.table,
                    source: self,
                }
            }
        }
    }

    /// Every image's id, ascending: what [`COCO::get_img_ids`] answers with
    /// no filter, the images an evaluation given none covers.
    pub(super) fn img_ids(&self) -> Vec<u64> {
        match self {
            GtHandle::Records { coco, .. } => coco.get_img_ids(&[], &[]),
            GtHandle::Columns(columns) => {
                let mut ids = columns.view().image_ids.clone();
                ids.sort_unstable();
                ids
            }
        }
    }

    /// Every category's id, ascending: what [`COCO::get_cat_ids`] answers
    /// with no filter.
    pub(super) fn cat_ids(&self) -> Vec<u64> {
        match self {
            GtHandle::Records { coco, .. } => coco.get_cat_ids(&[], &[], &[]),
            GtHandle::Columns(columns) => {
                let mut ids: Vec<u64> = (columns.view().categories.iter())
                    .map(|category| category.id)
                    .collect();
                ids.sort_unstable();
                ids
            }
        }
    }

    /// The ground-truth `COCO`, built from the columns on first call.
    pub(super) fn coco(&self) -> &Arc<COCO> {
        match self {
            GtHandle::Records { coco, .. } => coco,
            GtHandle::Columns(columns) => columns.coco(),
        }
    }

    /// Whether something beside this handle holds the ground truth.
    pub(super) fn is_shared(&self) -> bool {
        match self {
            GtHandle::Records { coco, .. } => Arc::strong_count(coco) > 1,
            GtHandle::Columns(columns) => Arc::strong_count(columns) > 1,
        }
    }
}

/// The detections of one evaluation, borrowed.
#[derive(Clone, Copy)]
pub(super) struct Dets<'a> {
    index: &'a AnnIndex,
    ids: &'a IdIndex,
    table: &'a DetectionTable,
    source: &'a DtHandle,
}

impl<'a> Dets<'a> {
    /// The ids by image and by (image, category), in array order.
    pub(super) fn index(self) -> &'a AnnIndex {
        self.index
    }

    /// How many detections.
    pub(super) fn len(self) -> usize {
        self.table.len()
    }

    /// The detection with `id`.
    pub(super) fn get(self, id: u64) -> Option<DtRef> {
        let i = self.ids.position(id)?;
        Some(DtRef {
            id,
            score: self.table.score(i),
            area: self.table.area(i),
        })
    }

    /// The box of the detection with `id`.
    pub(super) fn bbox(self, id: u64) -> Option<[f64; 4]> {
        self.table.bbox(self.ids.position(id)?)
    }

    /// The records, which every geometry but a box is still read from. For
    /// detections that came as an array, this call is what builds them.
    pub(super) fn records(self) -> &'a COCO {
        self.source.coco()
    }

    /// The mask of the detection with `id`, as [`COCO::ann_mask`] gives it
    /// for its record: read off the record, or for detections held as
    /// columns that lend their masks, off the columns, an RLE they hold
    /// lent.
    pub(super) fn mask(self, id: u64) -> Option<MaskView<'a>> {
        if let DtHandle::Columns(columns) = self.source
            && columns.lends_masks()
        {
            return columns.mask_view(self.ids.position(id)?);
        }
        let coco = self.records();
        coco.ann_mask(coco.get_ann(id)?)
    }

    /// The keypoints OKS reads of the detection with `id`, empty for one
    /// without: read off its record, or for detections held as columns that
    /// lend them, borrowed from the column.
    pub(super) fn keypoints(self, id: u64) -> Option<&'a [f64]> {
        if let DtHandle::Columns(columns) = self.source
            && columns.lends_keypoints()
        {
            return columns.keypoints(self.ids.position(id)?);
        }
        let ann = self.records().get_ann(id)?;
        Some(ann.keypoints.as_deref().unwrap_or(&[]))
    }
}

/// What a constructor hands `COCOeval::with_mode`: records not yet capped or
/// area-filled, or columns. No table is built until `with_mode` knows which
/// records the evaluation reads.
#[derive(Clone)]
pub(super) enum DtSource {
    Records(Arc<COCO>),
    Columns(Arc<DetectionColumns>),
}

impl DtSource {
    /// The results `COCO`, for a caller that reads it once: columns that have
    /// not built theirs build it for the caller and keep none.
    pub(super) fn records(&self) -> Arc<COCO> {
        match self {
            DtSource::Records(coco) => Arc::clone(coco),
            DtSource::Columns(columns) => columns.records(),
        }
    }

    /// How many detections.
    pub(super) fn len(&self) -> usize {
        match self {
            DtSource::Records(coco) => coco.dataset.annotations.len(),
            DtSource::Columns(columns) => columns.len(),
        }
    }
}

/// An evaluator's detections, owned: a results `COCO` and the table filled
/// from it, or the columns `load_res` kept for an array of boxes, whose `COCO`
/// is built the first time something reads the records — `report()`, TIDE,
/// the per-image records, a geometry other than boxes.
pub(super) enum DtHandle {
    Records {
        coco: Arc<COCO>,
        table: DetectionTable,
    },
    Columns(Arc<DetectionColumns>),
}

impl DtHandle {
    /// The handle of a results `COCO`: its table is filled here, so the
    /// records must be the ones the evaluation is to read — capped, expanded,
    /// and with their areas filled.
    pub(super) fn records(coco: Arc<COCO>) -> Self {
        let table = DetectionTable::from_records(&coco.dataset.annotations);
        DtHandle::Records { coco, table }
    }

    /// Make ready what the IoU kernel of `kind` reads, before the fan-out
    /// that reads it: the table's box column for a box run over records, and
    /// the records for a geometry the columns do not hold. Columns hold their
    /// boxes from the start, and those that came with keypoints lend them.
    /// The mirror of [`GtHandle::prepare`].
    pub(super) fn prepare(&mut self, kind: SimKind) {
        match self {
            DtHandle::Records { coco, table } => {
                if kind == SimKind::Bbox {
                    table.fill_boxes(&coco.dataset.annotations);
                }
            }
            DtHandle::Columns(columns) => {
                let held = match kind {
                    SimKind::Bbox => true,
                    SimKind::Oks => columns.lends_keypoints(),
                    SimKind::Mask => columns.lends_masks(),
                    SimKind::Obb => false,
                };
                if !held {
                    let _ = columns.coco();
                }
            }
        }
    }

    /// The error for the first detection whose box holds NaN, which a box
    /// run would read: as stored, after any conversion to `[x, y, w, h]`, so
    /// `inf - inf` counts.
    pub(super) fn check_boxes(&self) -> Result<()> {
        let nan = |b: &[f64; 4]| b.iter().any(|v| v.is_nan());
        let why = crate::coco::NAN_BOX_WHY;
        match self {
            DtHandle::Records { coco, .. } => {
                let anns = &coco.dataset.annotations;
                match anns.iter().position(|a| a.bbox.as_ref().is_some_and(nan)) {
                    Some(i) => Err(Error::InvalidInput(format!(
                        "annotation {i} (id {}, image_id {}) has a NaN in its box. {why}",
                        anns[i].id, anns[i].image_id
                    ))),
                    None => Ok(()),
                }
            }
            DtHandle::Columns(columns) => {
                let table = &columns.table;
                match (0..table.len()).find(|&i| table.bbox(i).as_ref().is_some_and(nan)) {
                    // Row `i` is id `i + 1`, as `load_res` numbers its results.
                    Some(i) => Err(Error::InvalidInput(format!(
                        "annotation {i} (id {}) has a NaN in its box. {why}",
                        i + 1
                    ))),
                    None => Ok(()),
                }
            }
        }
    }

    /// What the matcher reads.
    pub(super) fn dets(&self) -> Dets<'_> {
        match self {
            DtHandle::Records { coco, table } => Dets {
                index: coco.ann_index(),
                ids: coco.id_index(),
                table,
                source: self,
            },
            DtHandle::Columns(columns) => Dets {
                index: &columns.index,
                ids: &columns.ids,
                table: &columns.table,
                source: self,
            },
        }
    }

    /// The results `COCO`, built from the columns on first call.
    pub(super) fn coco(&self) -> &Arc<COCO> {
        match self {
            DtHandle::Records { coco, .. } => coco,
            DtHandle::Columns(columns) => columns.coco(),
        }
    }

    /// What [`COCO::check_mask_dims`] says of the detections, without
    /// building records for columns that lend their masks.
    pub(super) fn check_mask_dims(
        &self,
        img_ids: &[u64],
        cat_ids: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        match self {
            DtHandle::Records { coco, .. } => coco.check_mask_dims(img_ids, cat_ids),
            DtHandle::Columns(columns) => columns.check_mask_dims(img_ids, cat_ids),
        }
    }

    /// Whether the detections came as an array of boxes.
    pub(super) fn is_columns(&self) -> bool {
        matches!(self, DtHandle::Columns(_))
    }

    /// Whether something beside this handle holds the detections, or what
    /// they hold: columns keep the ground truth they were loaded against,
    /// which is its owner's.
    pub(super) fn is_shared(&self) -> bool {
        match self {
            DtHandle::Records { coco, .. } => Arc::strong_count(coco) > 1,
            DtHandle::Columns(_) => true,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::coco::GtSource;
    use crate::data;
    use crate::detection::COCOeval;
    use crate::predictions::{BoxDetections, BoxFormat, Predictions};
    use crate::types::{Annotation, Category, Dataset, Image, Rle, Segmentation};

    /// Five images and four categories. Image 4 has no annotations and no
    /// detections, image 5 detections and no ground truth, and category 4
    /// detections and no ground truth. Ids are sparse and out of array
    /// order, one annotation is a crowd region with two detections inside
    /// it, and one has no area: its box puts it in `large`, and an area of 0
    /// would put it in `small`.
    fn ground_truth() -> Dataset {
        let ann = |id: u64, image_id: u64, category_id: u64, bbox: [f64; 4]| Annotation {
            id,
            image_id,
            category_id,
            bbox: Some(bbox),
            area: Some(bbox[2] * bbox[3]),
            ..Default::default()
        };
        let annotations = vec![
            ann(90, 2, 1, [10.0, 10.0, 50.0, 50.0]),
            ann(14, 1, 1, [10.0, 10.0, 50.0, 50.0]),
            Annotation {
                iscrowd: true,
                ..ann(7, 1, 2, [200.0, 200.0, 200.0, 200.0])
            },
            Annotation {
                area: None,
                ..ann(63, 3, 3, [100.0, 100.0, 120.0, 110.0])
            },
            ann(21, 1, 1, [100.0, 100.0, 20.0, 20.0]),
            ann(22, 2, 2, [300.0, 50.0, 40.0, 60.0]),
            ann(5, 3, 1, [12.0, 12.0, 50.0, 50.0]),
        ];
        Dataset {
            images: (1..=5)
                .map(|id| Image {
                    id,
                    width: 640,
                    height: 480,
                    ..Default::default()
                })
                .collect(),
            annotations,
            categories: (1..=4)
                .map(|id| Category {
                    id,
                    name: format!("c{id}"),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    /// Scores tied within an image and across images, in an order that is
    /// not by image.
    fn detections() -> Predictions {
        let rows: Vec<(u64, u64, [f64; 4], f64)> = vec![
            (2, 1, [11.0, 11.0, 50.0, 50.0], 0.9),
            (1, 1, [12.0, 10.0, 50.0, 50.0], 0.9),
            (3, 1, [12.0, 14.0, 50.0, 50.0], 0.9),
            (1, 1, [99.0, 101.0, 20.0, 20.0], 0.9),
            (1, 2, [210.0, 210.0, 30.0, 30.0], 0.8),
            (1, 2, [300.0, 300.0, 40.0, 40.0], 0.8),
            (1, 2, [5.0, 400.0, 30.0, 30.0], 0.8),
            (3, 3, [102.0, 104.0, 118.0, 108.0], 0.7),
            (3, 3, [400.0, 300.0, 50.0, 50.0], 0.7),
            (5, 1, [10.0, 10.0, 50.0, 50.0], 0.9),
            (2, 4, [10.0, 10.0, 50.0, 50.0], 0.6),
            (2, 2, [301.0, 52.0, 40.0, 60.0], 0.5),
            (2, 2, [300.0, 50.0, 40.0, 61.0], 0.5),
        ];
        let dets = BoxDetections {
            image_ids: rows.iter().map(|r| r.0).collect(),
            category_ids: rows.iter().map(|r| r.1).collect(),
            boxes: rows.iter().map(|r| r.2).collect(),
            scores: rows.iter().map(|r| r.3).collect(),
        };
        Predictions::from_boxes(dets, BoxFormat::Xywh).unwrap()
    }

    fn evaluated(gt: GtSource, iou_type: IouType) -> COCOeval {
        let dt = match detections().columns_for(&gt) {
            Some(columns) => DtSource::Columns(Arc::new(columns.unwrap())),
            None => unreachable!("box columns"),
        };
        let mode = EvalMode::Coco;
        let mut ev = COCOeval::with_mode(gt, dt, mode.default_params(iou_type), mode, None);
        ev.evaluate().unwrap();
        ev
    }

    /// A box run reading a ground truth's columns matches as the run reading
    /// its records does: the same cells, the same per-image records with
    /// the same ids on both sides of every match, and the same numbers. It
    /// builds no ground-truth record to do so, and nor does a mask run.
    #[test]
    fn a_box_or_mask_run_over_columns_is_the_run_over_records_and_builds_none() {
        let dataset = Arc::new(data::Dataset::from_records(ground_truth()).unwrap());
        let columns = Arc::new(dataset.ground_truth());
        let mut by_columns = evaluated(GtSource::Columns(Arc::clone(&columns)), IouType::Bbox);
        let mut by_records = evaluated(
            GtSource::Records(Arc::new(dataset.to_coco())),
            IouType::Bbox,
        );
        assert!(matches!(by_columns.gt, GtHandle::Columns(_)));
        assert_eq!(
            format!("{:?}", by_columns.cells),
            format!("{:?}", by_records.cells)
        );
        let (got, want) = (by_columns.eval_imgs(), by_records.eval_imgs());
        assert_eq!(got.len(), want.len());
        assert!(want.iter().flatten().count() > 20);
        assert_eq!(format!("{got:?}"), format!("{want:?}"));
        assert!(!columns.has_records(), "a box run read a record");

        // The summary reads category names off the records.
        let bits = |ev: &mut COCOeval| -> Vec<u64> {
            ev.accumulate();
            ev.summarize_lines();
            let stats = ev.stats.as_ref().unwrap();
            stats.iter().map(|s| s.to_bits()).collect()
        };
        let stats = bits(&mut by_records);
        assert_eq!(bits(&mut by_columns), stats);
        // The annotation without an area is `large` by its box.
        assert!(f64::from_bits(stats[5]) > 0.0, "AP large: {stats:?}");

        // Nor does the evaluator that is fed the columns, start to report.
        let fresh = Arc::new(dataset.ground_truth());
        let mode = EvalMode::Coco;
        let params = mode.default_params(IouType::Bbox);
        let mut native = crate::detection::DetectionEval::new(params, mode, None).unwrap();
        native.update_columns(&fresh, detections()).unwrap();
        let report = native.compute().unwrap();
        assert_eq!(report.metrics["AP"].map(f64::to_bits), Some(stats[0]));
        assert!(!fresh.has_records(), "a box update read a record");

        // A mask run reads the columns too, each mask drawn from what the
        // columns hold, here the box of an annotation with no segmentation:
        // the same similarities and cells as the run over records, and no
        // record built.
        let unread = Arc::new(dataset.ground_truth());
        let segm = evaluated(GtSource::Columns(Arc::clone(&unread)), IouType::Segm);
        let segm_records = evaluated(
            GtSource::Records(Arc::new(dataset.to_coco())),
            IouType::Segm,
        );
        assert!(matches!(segm.gt, GtHandle::Columns(_)));
        let (got, want) = (similarities(&segm), similarities(&segm_records));
        assert!(want.len() > 4, "{want:?}");
        assert_eq!(got, want);
        assert_eq!(
            format!("{:?}", segm.cells),
            format!("{:?}", segm_records.cells)
        );
        assert!(!unread.has_records(), "a mask run read a record");
        // A ground truth evaluated once keeps no mask. A second run keeps
        // the masks it draws, and a third reads them back.
        assert_eq!(unread.kept_masks(), 0);
        let second = evaluated(GtSource::Columns(Arc::clone(&unread)), IouType::Segm);
        assert_eq!(similarities(&second), want);
        let kept = unread.kept_masks();
        assert!(kept > 4, "{kept} masks kept");
        let third = evaluated(GtSource::Columns(Arc::clone(&unread)), IouType::Segm);
        assert_eq!(similarities(&third), want);
        assert_eq!(unread.kept_masks(), kept);

        // A run that reads records takes them.
        let obb = evaluated(GtSource::Columns(Arc::clone(&unread)), IouType::Obb);
        assert!(matches!(obb.gt, GtHandle::Records { .. }));
        assert!(unread.has_records());
    }

    /// Every similarity of a run, in pair order.
    fn similarities(ev: &COCOeval) -> Vec<String> {
        (ev.iou_matrices().iter())
            .map(|cell| format!("{cell:?}"))
            .collect()
    }

    /// Seventeen keypoints spread over the box `b`, each with visibility `v`.
    fn pose(b: [f64; 4], v: f64) -> Vec<f64> {
        (0..17u32)
            .flat_map(|k| {
                let (fx, fy) = (f64::from(k * 7 % 17) / 17.0, f64::from(k * 5 % 17) / 17.0);
                [b[0] + b[2] * fx, b[1] + b[3] * fy, v]
            })
            .collect()
    }

    /// `ground_truth()` with keypoints: one annotation without, one with
    /// none labeled, the rest labeled, a count given on some; and the two
    /// lists the LVIS protocol reads on an image each.
    fn posed_ground_truth() -> Dataset {
        let mut records = ground_truth();
        for (i, ann) in records.annotations.iter_mut().enumerate() {
            let b = ann.bbox.unwrap();
            match i {
                0 => {}
                1 => ann.keypoints = Some(pose(b, 0.0)),
                _ => {
                    ann.keypoints = Some(pose(b, 2.0));
                    ann.num_keypoints = (i % 2 == 0).then_some(17);
                }
            }
        }
        records.images[0].neg_category_ids = vec![2, 4];
        records.images[1].not_exhaustive_category_ids = vec![2];
        records
    }

    /// A keypoint run reading a ground truth's columns computes the OKS the
    /// run reading its records does, to the bit, and matches alike. The
    /// keypoints are lent by the columns: no ground-truth record is built.
    /// Under LVIS too, whose image lists the columns hold.
    #[test]
    fn a_keypoint_run_over_columns_is_the_run_over_records_and_builds_none() {
        let records = posed_ground_truth();
        let source = detections();
        let rows: Vec<Annotation> = (source.records().iter())
            .map(|d| {
                let b = d.bbox.unwrap();
                Annotation {
                    bbox: None,
                    keypoints: Some(pose([b[0] + 1.5, b[1] - 0.5, b[2], b[3]], 1.0)),
                    ..d.clone()
                }
            })
            .collect();
        let pred = Predictions::from_records(rows).unwrap();

        let dataset = Arc::new(data::Dataset::from_records(records).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let columns = Arc::new(dataset.ground_truth());
            let run = |gt: GtSource| {
                let dt = pred.to_results(gt.results_base()).unwrap();
                let params = mode.default_params(IouType::Keypoints);
                let dt = DtSource::Records(Arc::new(dt));
                let mut ev = COCOeval::with_mode(gt, dt, params, mode, None);
                ev.evaluate().unwrap();
                ev
            };
            let by_columns = run(GtSource::Columns(Arc::clone(&columns)));
            let by_records = run(GtSource::Records(Arc::clone(&as_records)));
            assert!(matches!(by_columns.gt, GtHandle::Columns(_)));
            let (got, want) = (similarities(&by_columns), similarities(&by_records));
            assert!(want.len() > 4, "{mode:?}: {want:?}");
            assert_eq!(got, want, "{mode:?}");
            assert_eq!(
                format!("{:?}", by_columns.cells),
                format!("{:?}", by_records.cells),
                "{mode:?}"
            );
            assert!(
                !columns.has_records(),
                "{mode:?}: a keypoint run read a record"
            );
        }
    }
    /// Detections with a box on every row and keypoints beside, shared, are
    /// read as columns that lend their keypoints: the table and the index
    /// are those of the records `load_res` makes of them, to the bit, a
    /// keypoint run computes the same OKS and matches alike, over a ground
    /// truth held either way and under both protocols, and no detection
    /// record is built to do so.
    #[test]
    fn detections_that_lend_keypoints_are_their_records_and_build_none() {
        let boxes = detections();
        let rows: Vec<Annotation> = (boxes.records().iter().enumerate())
            .map(|(i, d)| {
                let b = d.bbox.unwrap();
                // One without keypoints, one with none labeled, the rest
                // labeled; each with an id and an area of its own, which
                // pairing with a ground truth replaces.
                let keypoints = match i {
                    3 => None,
                    6 => Some(pose([b[0] + 1.5, b[1] - 0.5, b[2], b[3]], 0.0)),
                    _ => Some(pose([b[0] + 1.5, b[1] - 0.5, b[2], b[3]], 1.0)),
                };
                Annotation {
                    id: 900 - i as u64,
                    area: Some(7.0),
                    keypoints,
                    ..d.clone()
                }
            })
            .collect();
        let shared = Arc::new(data::Predictions::from_records(rows, |_| None).unwrap());
        let (lent, copied) = (
            shared.to_engine_shared().unwrap(),
            shared.to_engine().unwrap(),
        );

        let dataset = Arc::new(data::Dataset::from_records(posed_ground_truth()).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let truths = [
                GtSource::Columns(Arc::new(dataset.ground_truth())),
                GtSource::Records(Arc::clone(&as_records)),
            ];
            for gt in truths {
                let run = |dt: DtSource| {
                    let params = mode.default_params(IouType::Keypoints);
                    let mut ev = COCOeval::with_mode(gt.clone(), dt, params, mode, None);
                    ev.evaluate().unwrap();
                    ev
                };
                assert!(copied.columns_for(&gt).is_none(), "{mode:?}: records");
                let results = Arc::new(copied.to_results(gt.results_base()).unwrap());
                let columns = lent.columns_for(&gt).expect("lent predictions are columns");
                let columns = Arc::new(columns.unwrap());
                assert_eq!(columns.load_warnings(), results.load_warnings());

                // Row for row what the records hold, and grouped alike.
                let anns = &results.dataset.annotations;
                assert_eq!(columns.len(), anns.len());
                for (i, ann) in anns.iter().enumerate() {
                    let (score, area) = (columns.table.score(i), columns.table.area(i));
                    assert_eq!(score.to_bits(), ann.score.unwrap().to_bits(), "row {i}");
                    assert_eq!(area.to_bits(), ann.area.unwrap().to_bits(), "row {i}");
                    assert_eq!(columns.table.bbox(i), ann.bbox, "row {i}");
                    assert_eq!(columns.ids.position(ann.id), Some(i), "row {i}");
                    let lent = columns.keypoints(i).expect("these columns lend");
                    assert_eq!(lent, ann.keypoints.as_deref().unwrap_or(&[]), "row {i}");
                }
                let pairs = |index: &AnnIndex| -> Vec<(u64, u64, Vec<u64>)> {
                    (index.pairs())
                        .map(|(img, cat)| (img, cat, index.for_img_cat(img, cat).to_vec()))
                        .collect()
                };
                assert_eq!(pairs(&columns.index), pairs(results.ann_index()));

                let by_lent = run(DtSource::Columns(Arc::clone(&columns)));
                let by_copied = run(DtSource::Records(Arc::clone(&results)));
                assert!(matches!(by_lent.dt, DtHandle::Columns(_)));
                let (got, want) = (similarities(&by_lent), similarities(&by_copied));
                assert!(want.len() > 4, "{mode:?}: {want:?}");
                assert_eq!(got, want, "{mode:?}");
                assert_eq!(
                    format!("{:?}", by_lent.cells),
                    format!("{:?}", by_copied.cells),
                    "{mode:?}"
                );
                assert!(
                    !columns.has_records(),
                    "{mode:?}: a keypoint run read a detection record"
                );
                // The records they stand for are the records route's.
                assert_eq!(
                    serde_json::to_value(&columns.coco().dataset).unwrap(),
                    serde_json::to_value(&results.dataset).unwrap()
                );
            }
        }
    }

    /// `ground_truth()` with a mask on every annotation that has a box, in
    /// the forms a file holds: polygons, a compressed RLE, an uncompressed
    /// one.
    fn masked_ground_truth() -> Dataset {
        let mut records = ground_truth();
        for (i, ann) in records.annotations.iter_mut().enumerate() {
            let b = ann.bbox.unwrap();
            let rle = crate::mask::fr_bbox(&b, 480, 640).unwrap();
            ann.segmentation = Some(match i % 3 {
                0 => Segmentation::Polygon(vec![Segmentation::rect_corners(&b).to_vec()]),
                1 => Segmentation::CompressedRle {
                    size: [480, 640],
                    counts: crate::mask::rle_to_string(&rle),
                },
                _ => Segmentation::UncompressedRle {
                    size: [480, 640],
                    counts: rle.counts,
                },
            });
        }
        records
    }

    /// Box detections with masks beside, shared, are read as columns that
    /// lend their masks: a mask run computes the IoUs the run over the
    /// records `load_res` makes of them does, to the bit, and matches alike,
    /// over a ground truth held either way and under both protocols, and no
    /// detection record is built to do so. The masks come in every form a
    /// results file holds, and a row without one is drawn as its box, as
    /// `load_res` draws a box result. A mask on an image without a size is
    /// refused alike.
    #[test]
    fn detections_that_lend_masks_are_their_records_and_build_none() {
        let (h, w) = (480u32, 640u32);
        let boxes = detections();
        let rows: Vec<Annotation> = (boxes.records().iter().enumerate())
            .map(|(i, d)| {
                let b = d.bbox.unwrap();
                let shifted = [b[0] + 1.5, b[1] - 0.5, b[2], b[3]];
                let rle = crate::mask::fr_bbox(&shifted, h, w).unwrap();
                // The one detection on image 5, row 9, has none.
                let segmentation = match (i + 1) % 5 {
                    0 => None,
                    1 => Some(Segmentation::Polygon(vec![
                        Segmentation::rect_corners(&shifted).to_vec(),
                    ])),
                    2 => Some(Segmentation::CompressedRle {
                        size: [h, w],
                        counts: crate::mask::rle_to_string(&rle),
                    }),
                    3 => Some(Segmentation::UncompressedRle {
                        size: [h, w],
                        counts: rle.counts,
                    }),
                    _ => {
                        // Runs that stop short of the canvas, kept as given.
                        let mut short = rle;
                        short.counts.pop();
                        Some(Segmentation::CompressedRle {
                            size: [h, w],
                            counts: crate::mask::rle_to_string(&short),
                        })
                    }
                };
                Annotation {
                    id: 900 - i as u64,
                    area: Some(7.0),
                    segmentation,
                    ..d.clone()
                }
            })
            .collect();
        let shared = Arc::new(data::Predictions::from_records(rows, |_| None).unwrap());
        let (lent, copied) = (
            shared.to_engine_shared().unwrap(),
            shared.to_engine().unwrap(),
        );

        let dataset = Arc::new(data::Dataset::from_records(masked_ground_truth()).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let truths = [
                GtSource::Columns(Arc::new(dataset.ground_truth())),
                GtSource::Records(Arc::clone(&as_records)),
            ];
            for gt in truths {
                let run = |dt: DtSource| {
                    let params = mode.default_params(IouType::Segm);
                    let mut ev = COCOeval::with_mode(gt.clone(), dt, params, mode, None);
                    ev.evaluate().unwrap();
                    ev
                };
                assert!(copied.columns_for(&gt).is_none(), "{mode:?}: records");
                let results = Arc::new(copied.to_results(gt.results_base()).unwrap());
                let columns = lent.columns_for(&gt).expect("lent predictions are columns");
                let columns = Arc::new(columns.unwrap());
                assert_eq!(columns.load_warnings(), results.load_warnings());

                let by_lent = run(DtSource::Columns(Arc::clone(&columns)));
                let by_copied = run(DtSource::Records(Arc::clone(&results)));
                assert!(matches!(by_lent.dt, DtHandle::Columns(_)));
                let (got, want) = (similarities(&by_lent), similarities(&by_copied));
                assert!(want.len() > 4, "{mode:?}: {want:?}");
                assert_eq!(got, want, "{mode:?}");
                assert_eq!(
                    format!("{:?}", by_lent.cells),
                    format!("{:?}", by_copied.cells),
                    "{mode:?}"
                );
                assert!(
                    !columns.has_records(),
                    "{mode:?}: a mask run read a detection record"
                );
            }
        }

        // Image 5 has detections and no ground truth: without a size, a
        // mask drawn on it cannot be, and both routes say so in one voice.
        let mut records = masked_ground_truth();
        records.images[4].width = 0;
        let gt = GtSource::Columns(Arc::new(
            Arc::new(data::Dataset::from_records(records).unwrap()).ground_truth(),
        ));
        let refused = |dt: DtSource| {
            let params = EvalMode::Coco.default_params(IouType::Segm);
            let mut ev = COCOeval::with_mode(gt.clone(), dt, params, EvalMode::Coco, None);
            ev.evaluate().unwrap_err().to_string()
        };
        let columns = Arc::new(lent.columns_for(&gt).unwrap().unwrap());
        let results = Arc::new(copied.to_results(gt.results_base()).unwrap());
        let got = refused(DtSource::Columns(Arc::clone(&columns)));
        assert_eq!(got, refused(DtSource::Records(results)));
        assert!(got.contains("ids 5"), "{got}");
        assert!(!columns.has_records(), "the check read a detection record");
    }

    /// Mask results with no box on any row, shared, are read as columns
    /// that lend their masks, the area and box of each what `load_res`
    /// derives from its mask or the evaluator's fill gives it: row for row
    /// the table of the records route, the same IoUs and matches on a mask
    /// run and on a box run, over a ground truth held either way and under
    /// both protocols, and no detection record built. The masks come in
    /// every form a results file holds, some with an area of their own, and
    /// one result is on an image the ground truth lacks.
    #[test]
    fn mask_results_lend_their_masks_and_are_their_records() {
        let (h, w) = (480u32, 640u32);
        let boxes = detections();
        let rows: Vec<Annotation> = (boxes.records().iter().enumerate())
            .map(|(i, d)| {
                let b = d.bbox.unwrap();
                let shifted = [b[0] + 1.5, b[1] - 0.5, b[2], b[3]];
                let rle = crate::mask::fr_bbox(&shifted, h, w).unwrap();
                let compressed = |rle: &Rle| Segmentation::CompressedRle {
                    size: [h, w],
                    counts: crate::mask::rle_to_string(rle),
                };
                let segmentation = match i % 4 {
                    0 => compressed(&rle),
                    1 => Segmentation::Polygon(vec![Segmentation::rect_corners(&shifted).to_vec()]),
                    2 => Segmentation::UncompressedRle {
                        size: [h, w],
                        counts: rle.counts,
                    },
                    _ => {
                        let mut short = rle;
                        short.counts.pop();
                        compressed(&short)
                    }
                };
                Annotation {
                    image_id: if i == 7 { 9 } else { d.image_id },
                    bbox: None,
                    area: (i % 3 == 0).then_some(11.0),
                    segmentation: Some(segmentation),
                    ..d.clone()
                }
            })
            .collect();
        let shared = Arc::new(data::Predictions::from_records(rows, |_| None).unwrap());
        let (lent, copied) = (
            shared.to_engine_shared().unwrap(),
            shared.to_engine().unwrap(),
        );

        let dataset = Arc::new(data::Dataset::from_records(masked_ground_truth()).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let truths = [
                GtSource::Columns(Arc::new(dataset.ground_truth())),
                GtSource::Records(Arc::clone(&as_records)),
            ];
            for gt in truths {
                assert!(copied.columns_for(&gt).is_none(), "{mode:?}: records");
                let results = Arc::new(copied.to_results(gt.results_base()).unwrap());
                let columns = lent.columns_for(&gt).expect("lent masks are columns");
                let columns = Arc::new(columns.unwrap());
                assert_eq!(columns.load_warnings(), results.load_warnings());
                assert!(
                    (columns.load_warnings().iter()).any(|w| w.contains("image_id 9")),
                    "{:?}",
                    columns.load_warnings()
                );

                for iou_type in [IouType::Segm, IouType::Bbox] {
                    let run = |dt: DtSource| {
                        let params = mode.default_params(iou_type);
                        let mut ev = COCOeval::with_mode(gt.clone(), dt, params, mode, None);
                        ev.evaluate().unwrap();
                        ev
                    };
                    let by_lent = run(DtSource::Columns(Arc::clone(&columns)));
                    let by_copied = run(DtSource::Records(Arc::clone(&results)));
                    assert!(matches!(by_lent.dt, DtHandle::Columns(_)));
                    // Row for row the table the records get, their areas
                    // filled as the evaluator fills them.
                    let (lent_dets, copied_dets) = (by_lent.dets(), by_copied.dets());
                    let copied_anns = &by_copied.coco_dt().dataset.annotations;
                    for (i, ann) in copied_anns.iter().enumerate() {
                        let (got, want) = (lent_dets.get(i as u64 + 1), copied_dets.get(ann.id));
                        let (got, want) = (got.unwrap(), want.unwrap());
                        assert_eq!(got.area.to_bits(), want.area.to_bits(), "{mode:?} row {i}");
                        assert_eq!(got.score.to_bits(), want.score.to_bits(), "row {i}");
                        if iou_type == IouType::Bbox {
                            assert_eq!(lent_dets.bbox(ann.id), ann.bbox, "row {i}");
                        }
                    }
                    let (got, want) = (similarities(&by_lent), similarities(&by_copied));
                    assert!(want.len() > 4, "{mode:?} {iou_type:?}: {want:?}");
                    assert_eq!(got, want, "{mode:?} {iou_type:?}");
                    assert_eq!(
                        format!("{:?}", by_lent.cells),
                        format!("{:?}", by_copied.cells),
                        "{mode:?} {iou_type:?}"
                    );
                }
                assert!(
                    !columns.has_records(),
                    "{mode:?}: a run read a detection record"
                );
            }
        }
    }
}
