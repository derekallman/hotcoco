//! A model's detections, loaded on their own.
//!
//! [`Predictions`] is what a detector returned: for each detection, an image,
//! a category, a score, and its geometry. It is read from a COCO results file,
//! from records, or from columns of boxes, and needs no ground truth to load.
//! What [`COCO::load_res`] checks and derives against a ground truth (ids,
//! areas, the images and categories the results share, the warnings about ids
//! the ground truth lacks) happens when the two are paired, by the same code:
//! [`Predictions::to_results`] is the results set `load_res` builds.
//!
//! Unlike `load_res`, every constructor here refuses a detection without a
//! score. Detections are ranked by score, so one without is not a prediction
//! an evaluation can rank.

use std::borrow::Cow;
use std::path::Path;
use std::str::FromStr;

use std::sync::Arc;

use crate::coco::{COCO, DetectionColumns, DetectionSource, GtSource, NAN_SCORE_WHY};
use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::params::IouType;
use crate::types::{Annotation, Lacking};

/// How a box's four numbers are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxFormat {
    /// `[x, y, width, height]`, COCO's layout.
    Xywh,
    /// `[x1, y1, x2, y2]`, the two corners: torchvision's layout, and most
    /// detectors'.
    Xyxy,
    /// `[center x, center y, width, height]`: YOLO's and DETR's layout.
    Cxcywh,
}

impl BoxFormat {
    /// The name [`from_str`](Self::from_str) reads: `"xywh"`, `"xyxy"`, or
    /// `"cxcywh"`.
    pub fn name(self) -> &'static str {
        match self {
            BoxFormat::Xywh => "xywh",
            BoxFormat::Xyxy => "xyxy",
            BoxFormat::Cxcywh => "cxcywh",
        }
    }

    /// `b`, laid out in this format, as COCO's `[x, y, width, height]`.
    pub fn to_xywh(self, b: [f64; 4]) -> [f64; 4] {
        match self {
            BoxFormat::Xywh => b,
            BoxFormat::Xyxy => [b[0], b[1], b[2] - b[0], b[3] - b[1]],
            BoxFormat::Cxcywh => [b[0] - b[2] / 2.0, b[1] - b[3] / 2.0, b[2], b[3]],
        }
    }
}

impl FromStr for BoxFormat {
    type Err = Error;

    /// # Errors
    ///
    /// `Error::InvalidInput` for a name other than `"xywh"`, `"xyxy"`, and
    /// `"cxcywh"`.
    fn from_str(name: &str) -> Result<Self> {
        match name {
            "xywh" => Ok(BoxFormat::Xywh),
            "xyxy" => Ok(BoxFormat::Xyxy),
            "cxcywh" => Ok(BoxFormat::Cxcywh),
            _ => Err(Error::InvalidInput(format!(
                "box_format must be \"xywh\", \"xyxy\", or \"cxcywh\", got {name:?}"
            ))),
        }
    }
}

/// Box detections as columns, one entry per detection: the shape of a
/// detector's batch output.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BoxDetections {
    /// The image each detection is on.
    pub image_ids: Vec<u64>,
    /// The category each detection predicts.
    pub category_ids: Vec<u64>,
    /// One box per detection, in the [`BoxFormat`] passed beside the columns.
    pub boxes: Vec<[f64; 4]>,
    /// One score per detection.
    pub scores: Vec<f64>,
}

/// A model's detections, loaded without the ground truth they are scored
/// against. One set can be paired with several ground truths.
///
/// ```no_run
/// use hotcoco::{COCO, Predictions};
/// # fn main() -> hotcoco::error::Result<()> {
/// let gt = COCO::new(std::path::Path::new("instances_val2017.json"))?;
/// let pred = Predictions::load(std::path::Path::new("detections.json"))?;
/// let results = pred.to_results(&gt)?; // what gt.load_res() builds
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Predictions {
    source: Source,
    /// The texts of the ids that are text, for predictions that came from a
    /// [`data::Predictions`](crate::data::Predictions).
    names: IdNames,
    /// What loading noticed and did not refuse, as [`COCO::load_warnings`]
    /// lists it.
    warnings: Vec<String>,
}

#[derive(Debug, Clone)]
enum Source {
    /// Records as given.
    Records(Vec<Annotation>),
    /// Box columns, the boxes already `[x, y, width, height]`.
    Boxes(BoxDetections),
    /// Detections with a box on every row and keypoints or masks beside:
    /// the box columns, and the source that holds the rest, row for row.
    Posed(BoxDetections, Arc<dyn DetectionSource>),
    /// Mask results, with no box on any row: each row's image, category,
    /// and score, and the source that holds the masks.
    Masked(MaskResults, Arc<dyn DetectionSource>),
}

/// The columns of mask results an evaluator ranks and groups them by; their
/// masks stay with the source that holds them.
#[derive(Debug, Clone)]
pub(crate) struct MaskResults {
    pub(crate) image_ids: Vec<u64>,
    pub(crate) category_ids: Vec<u64>,
    pub(crate) scores: Vec<f64>,
}

impl Predictions {
    /// The detections of a COCO results file: a JSON array of result records,
    /// or an object whose `annotations` are the results.
    ///
    /// # Errors
    ///
    /// The file's I/O and JSON errors, and `Error::InvalidInput` for a
    /// detection without a score or with a NaN score. A `NaN` or `Infinity`
    /// token elsewhere is read as `null`, with a load warning.
    pub fn load(path: &Path) -> Result<Self> {
        let (anns, warning) = read_results_file(path, "")?;
        Self::checked(anns, warning.into_iter().collect())
    }

    /// The detections of result records, as a COCO results file holds them.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a detection without a score or with a NaN
    /// score.
    pub fn from_records(anns: Vec<Annotation>) -> Result<Self> {
        Self::checked(anns, Vec::new())
    }

    pub(crate) fn checked(anns: Vec<Annotation>, warnings: Vec<String>) -> Result<Self> {
        crate::coco::check_scores(&anns)?;
        Ok(Predictions {
            source: Source::Records(anns),
            names: IdNames::default(),
            warnings,
        })
    }

    /// The detections of box columns, each box laid out as `format` says.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for columns of different lengths, or a NaN
    /// score.
    pub fn from_boxes(mut dets: BoxDetections, format: BoxFormat) -> Result<Self> {
        let n = dets.image_ids.len();
        for (name, len) in [
            ("category_ids", dets.category_ids.len()),
            ("boxes", dets.boxes.len()),
            ("scores", dets.scores.len()),
        ] {
            if len != n {
                return Err(Error::InvalidInput(format!(
                    "{name} has {len} entries and image_ids has {n}: every column needs \
                     one entry per detection"
                )));
            }
        }
        if let Some(i) = dets.scores.iter().position(|s| s.is_nan()) {
            return Err(Error::InvalidInput(format!(
                "detection {i} (image_id {}) has a NaN score. {NAN_SCORE_WHY}",
                dets.image_ids[i]
            )));
        }
        if format != BoxFormat::Xywh {
            for b in &mut dets.boxes {
                *b = format.to_xywh(*b);
            }
        }
        Ok(Predictions {
            source: Source::Boxes(dets),
            names: IdNames::default(),
            warnings: Vec::new(),
        })
    }

    /// [`from_boxes`](Self::from_boxes) for detections that hold keypoints
    /// or masks beside a box on every row: `dets` is their boxes, `[x, y,
    /// width, height]`, and `source` the detections whole, row for row. The
    /// same results set as `checked(source.records(), ..)`, whose keypoints
    /// and masks an evaluation borrows from the source and whose records are
    /// built only when something reads one.
    pub(crate) fn posed(dets: BoxDetections, source: Arc<dyn DetectionSource>) -> Result<Self> {
        let mut posed = Self::from_boxes(dets, BoxFormat::Xywh)?;
        if let Source::Boxes(dets) = posed.source {
            posed.source = Source::Posed(dets, source);
        }
        Ok(posed)
    }

    /// Mask results whose records `source` holds, the first with a
    /// segmentation and none with a box: `dets` is their image, category,
    /// and score, row for row. The same results set as
    /// `checked(source.records(), ..)`, whose masks an evaluation borrows
    /// from the source and whose records are built only when something reads
    /// one. The scores were checked where `source` was made.
    pub(crate) fn masked(dets: MaskResults, source: Arc<dyn DetectionSource>) -> Self {
        debug_assert!(dets.scores.iter().all(|s| !s.is_nan()));
        Predictions {
            source: Source::Masked(dets, source),
            names: IdNames::default(),
            warnings: Vec::new(),
        }
    }

    /// These predictions, whose ids that are text `names` has the texts of.
    pub(crate) fn named(self, names: &IdNames) -> Self {
        Predictions {
            names: names.clone(),
            ..self
        }
    }

    /// The texts of the ids that are text.
    pub(crate) fn id_names(&self) -> &IdNames {
        &self.names
    }

    /// How many detections.
    pub fn len(&self) -> usize {
        match &self.source {
            Source::Records(anns) => anns.len(),
            Source::Boxes(dets) | Source::Posed(dets, _) => dets.image_ids.len(),
            Source::Masked(dets, _) => dets.image_ids.len(),
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Each detection's image, in order.
    pub(crate) fn image_ids(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match &self.source {
            Source::Records(anns) => Box::new(anns.iter().map(|a| a.image_id)),
            Source::Boxes(dets) | Source::Posed(dets, _) => {
                Box::new(dets.image_ids.iter().copied())
            }
            Source::Masked(dets, _) => Box::new(dets.image_ids.iter().copied()),
        }
    }

    /// Each detection's category, in order.
    pub(crate) fn category_ids(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match &self.source {
            Source::Records(anns) => Box::new(anns.iter().map(|a| a.category_id)),
            Source::Boxes(dets) | Source::Posed(dets, _) => {
                Box::new(dets.category_ids.iter().copied())
            }
            Source::Masked(dets, _) => Box::new(dets.category_ids.iter().copied()),
        }
    }

    /// An error naming the first detection whose mask, an RLE with a size
    /// of its own, is not the size of its image, which `size_of` gives as
    /// `(height, width)`: `None` for an image the ground truth lacks, and
    /// zero on a side for one without a size. Two masks of different sizes
    /// have no IoU, so such a detection could only ever be a false positive.
    pub(crate) fn check_mask_sizes(
        &self,
        size_of: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<()> {
        use crate::types::Segmentation::{CompressedRle, UncompressedRle};
        let off = |row: usize, image_id: u64, given: Option<(u32, u32)>| {
            let (given, image) = (given?, size_of(image_id)?);
            let sized = image.0 != 0 && image.1 != 0;
            (sized && given != image).then(|| {
                Error::InvalidInput(format!(
                    "prediction {row}: its mask is {} by {} and image {image_id} is {} by {}: \
                     every mask of an image has the image's size",
                    given.0, given.1, image.0, image.1
                ))
            })
        };
        let found = match &self.source {
            Source::Records(anns) => anns.iter().enumerate().find_map(|(row, ann)| {
                let given = match ann.segmentation.as_ref()? {
                    CompressedRle { size, .. } | UncompressedRle { size, .. } => (size[0], size[1]),
                    _ => return None,
                };
                off(row, ann.image_id, Some(given))
            }),
            Source::Boxes(_) => None,
            Source::Posed(_, source) | Source::Masked(_, source) => (0..self.len())
                .find_map(|row| off(row, source.image_id(row), source.mask_size(row))),
        };
        found.map_or(Ok(()), Err)
    }

    /// What loading noticed and did not refuse.
    pub fn load_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Whether any detection has the geometry a run of `iou_type` reads,
    /// which `field` says of a record: a column of boxes has boxes and
    /// nothing else, and posed boxes have keypoints too.
    pub(crate) fn any_record(
        &self,
        iou_type: IouType,
        field: impl Fn(&Annotation) -> bool,
    ) -> bool {
        match &self.source {
            Source::Records(anns) => anns.iter().any(field),
            Source::Boxes(_) => iou_type == IouType::Bbox,
            Source::Posed(_, source) | Source::Masked(_, source) => source.has_geometry(iou_type),
        }
    }

    /// The length of each detection's keypoint list, those without one left out.
    pub(crate) fn keypoint_lens(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        let lens: Box<dyn Iterator<Item = usize> + '_> = match &self.source {
            Source::Records(anns) => {
                Box::new((anns.iter()).map(|ann| ann.keypoints.as_ref().map_or(0, Vec::len)))
            }
            Source::Posed(_, source) => {
                Box::new((0..self.len()).map(|row| source.keypoints(row).len()))
            }
            // Read by a box or a mask run.
            Source::Boxes(_) | Source::Masked(..) => Box::new(std::iter::empty()),
        };
        Box::new(lens.filter(|&len| len > 0))
    }

    /// The detections as records, as given: no id, area, or other field is
    /// derived until they are paired with a ground truth. Detections loaded
    /// as columns are made records here, their boxes `[x, y, width, height]`.
    pub fn records(&self) -> Cow<'_, [Annotation]> {
        match &self.source {
            Source::Records(anns) => Cow::Borrowed(anns),
            Source::Boxes(dets) => Cow::Owned(
                (0..dets.image_ids.len())
                    .map(|i| Annotation {
                        image_id: dets.image_ids[i],
                        category_id: dets.category_ids[i],
                        bbox: Some(dets.boxes[i]),
                        score: Some(dets.scores[i]),
                        ..Default::default()
                    })
                    .collect(),
            ),
            Source::Posed(_, source) | Source::Masked(_, source) => Cow::Owned(source.records()),
        }
    }

    /// The results set [`COCO::load_res`] builds from these detections
    /// against `gt`: ids `1..=n`, the area and geometry the result kind
    /// implies, `iscrowd` cleared, `gt`'s images and categories, and this
    /// set's own warnings after `load_res`'s, in the order
    /// [`COCO::load_res`] lists them for a file.
    ///
    /// # Errors
    ///
    /// None in practice: the checks `load_res` would fail on ran at load.
    pub fn to_results(&self, gt: &COCO) -> Result<COCO> {
        Self::results_of(self.records().into_owned(), &self.warnings, gt)
    }

    /// [`to_results`](Self::to_results), giving the records up to the
    /// results set where `to_results` copies them: for a caller that has no
    /// further use for the predictions.
    ///
    /// # Errors
    ///
    /// Those of [`to_results`](Self::to_results).
    pub fn into_results(self, gt: &COCO) -> Result<COCO> {
        let records = match self.source {
            Source::Records(anns) => anns,
            Source::Boxes(_) | Source::Posed(..) | Source::Masked(..) => {
                self.records().into_owned()
            }
        };
        Self::results_of(records, &self.warnings, gt)
    }

    fn results_of(records: Vec<Annotation>, warnings: &[String], gt: &COCO) -> Result<COCO> {
        let mut res = gt.load_res_anns(records)?;
        for w in warnings {
            res.warn(w.clone());
        }
        Ok(res)
    }

    /// The columns `load_res` keeps for an array of boxes, for detections
    /// loaded as columns: the same results set as [`to_results`](Self::to_results),
    /// whose records are built only when something reads them. `None` for
    /// detections loaded as records.
    pub(crate) fn columns_for(&self, gt: &GtSource) -> Option<Result<DetectionColumns>> {
        match &self.source {
            Source::Records(_) => None,
            Source::Boxes(dets) => Some(DetectionColumns::from_box_detections(
                gt.clone(),
                dets,
                None,
            )),
            Source::Posed(dets, source) => Some(DetectionColumns::from_box_detections(
                gt.clone(),
                dets,
                Some(Arc::clone(source)),
            )),
            Source::Masked(dets, source) => Some(DetectionColumns::from_mask_results(
                gt.clone(),
                dets,
                Arc::clone(source),
            )),
        }
    }
}

/// A results file's records, and the load warning for its non-finite tokens
/// when there were any. `context` starts the error message, naming the call.
///
/// # Errors
///
/// The file's I/O and JSON errors, and `Error::InvalidInput` for a `NaN`
/// written as a record's `score`: as `null` it would read as a detection
/// with no score.
pub(crate) fn read_results_file(
    path: &Path,
    context: &str,
) -> Result<(Vec<Annotation>, Option<String>)> {
    let (anns, non_finite) = crate::json::read_results(path)?;
    Ok((anns, results_note(path, context, non_finite)?))
}

/// [`read_results_file`], with a file of box results read as
/// [`BoxRow`](crate::json::BoxRow)s: the same file, read once, with the same
/// errors and warning.
pub(crate) fn read_results_rows_file(
    path: &Path,
    context: &str,
) -> Result<(crate::json::BoxResults, Option<String>)> {
    let (results, non_finite) = crate::json::read_results_rows(path)?;
    Ok((results, results_note(path, context, non_finite)?))
}

/// [`read_results_rows_file`] for [`data::Predictions`](crate::data::Predictions),
/// whose records can all come without some field: which, beside the records.
pub(crate) fn read_native_results_file(
    path: &Path,
) -> Result<(crate::json::BoxResults, Lacking, Option<String>)> {
    let (results, lacking, non_finite) = crate::json::read_results_lacking(path)?;
    Ok((results, lacking, results_note(path, "", non_finite)?))
}

/// The error for a NaN score in a results file, or the warning for the
/// non-finite tokens read as `null`.
fn results_note(
    path: &Path,
    context: &str,
    non_finite: crate::json::NonFinite,
) -> Result<Option<String>> {
    if let Some(line) = non_finite.nan_score_line {
        return Err(Error::InvalidInput(format!(
            "{context}{} has a NaN score at line {line}. {NAN_SCORE_WHY}",
            path.display()
        )));
    }
    let n = non_finite.rewritten;
    Ok((n > 0).then(|| {
        format!(
            "normalized {n} non-finite float value(s) (NaN/Infinity) to null while loading {}",
            path.display()
        )
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::types::{Category, Dataset, Image};

    fn gt() -> Arc<COCO> {
        Arc::new(COCO::from_dataset(Dataset {
            images: (1..=3)
                .map(|id| Image {
                    id,
                    height: 100,
                    width: 100,
                    ..Default::default()
                })
                .collect(),
            categories: (1..=2)
                .map(|id| Category {
                    id,
                    name: format!("c{id}"),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }))
    }

    fn dets() -> BoxDetections {
        BoxDetections {
            image_ids: vec![2, 1, 2, 3, 9],
            category_ids: vec![1, 2, 1, 7, 1],
            boxes: vec![
                [1.0, 2.0, 30.0, 40.0],
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 5.0, 5.0, 5.0],
                [50.0, 50.0, 20.0, 10.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            scores: vec![0.9, 0.5, 0.9, 0.1, 0.3],
        }
    }

    /// Columns from `Predictions` are the columns `load_res` keeps for the
    /// same rows: table, ids, index, and warnings.
    #[test]
    fn box_predictions_pair_into_the_columns_load_res_keeps() {
        let gt = gt();
        let d = dets();
        let rows: Vec<f64> = (0..d.image_ids.len())
            .flat_map(|i| {
                let b = d.boxes[i];
                [
                    d.image_ids[i] as f64,
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    d.scores[i],
                    d.category_ids[i] as f64,
                ]
            })
            .collect();
        DetectionColumns::check_rows(&rows, 7).unwrap();
        let want = DetectionColumns::from_checked_rows(Arc::clone(&gt), &rows, 7).unwrap();
        let pred = Predictions::from_boxes(d, BoxFormat::Xywh).unwrap();
        let got = pred
            .columns_for(&GtSource::Records(Arc::clone(&gt)))
            .unwrap()
            .unwrap();
        assert_eq!(got.len(), want.len());
        for i in 0..got.len() {
            assert_eq!(got.table.score(i), want.table.score(i));
            assert_eq!(got.table.area(i), want.table.area(i));
            assert_eq!(got.table.bbox(i), want.table.bbox(i));
        }
        let pairs = |c: &DetectionColumns| -> Vec<(u64, u64, Vec<u64>)> {
            c.index
                .pairs()
                .map(|(img, cat)| (img, cat, c.index.for_img_cat(img, cat).to_vec()))
                .collect()
        };
        assert_eq!(pairs(&got), pairs(&want));
        assert_eq!(got.load_warnings(), want.load_warnings());
        assert!(
            !got.load_warnings().is_empty(),
            "image 9 and category 7 warn"
        );
        // And the records they stand for are the records path's.
        let records = pred.to_results(&gt).unwrap();
        assert_eq!(
            serde_json::to_value(&records.dataset).unwrap(),
            serde_json::to_value(&got.coco().dataset).unwrap()
        );
    }
}
