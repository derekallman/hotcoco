//! The native detection evaluator: ground truth and predictions in, a
//! [`EvalReport`] out.
//!
//! [`DetectionEval`] is configured once, fed as many times as suits, and read
//! with [`compute`](DetectionEval::compute). [`update`](DetectionEval::update)
//! takes a ground truth and predictions paired by image id, a whole dataset
//! or a part of one; [`update_images`](DetectionEval::update_images) takes a
//! validation loop's batch, image by image, paired by position. Each update is matched
//! as it arrives and only the matches are kept, on [`StreamingEval`]'s
//! engine, so a run's numbers are the same however it was batched, and the
//! same as [`COCOeval`]'s over the same data.

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::coco::{COCO, GroundTruthColumns, GtSource};
use crate::data;
use crate::error::{Error, Result};
use crate::params::{IouType, Params};
use crate::predictions::Predictions;
use crate::report::EvalReport;
use crate::types::{self, Category, placeholder_cat_name};

use super::dets::{DtSource, reads_columns};
use super::streaming::{ParamsState, mismatch, params_mismatch};
use super::{EvalMode, StreamingEval};

/// Detection evaluation: AP and AR over boxes, masks, keypoints, or oriented
/// boxes, by the COCO or LVIS protocol.
///
/// Categories come from the data unless given: the first ground truth that
/// [`update`](Self::update) receives fixes them, and an annotation or
/// prediction in a category outside them is an error. With no categories
/// anywhere, they are inferred from the labels seen and named by id.
///
/// ```no_run
/// use std::sync::Arc;
/// use hotcoco::{COCO, DetectionEval, EvalMode, Predictions};
/// use hotcoco::params::IouType;
/// # fn main() -> hotcoco::error::Result<()> {
/// let gt = Arc::new(COCO::new(std::path::Path::new("instances_val2017.json"))?);
/// let pred = Predictions::load(std::path::Path::new("detections.json"))?;
/// let mut ev = DetectionEval::new(EvalMode::Coco.default_params(IouType::Bbox), EvalMode::Coco, None)?;
/// ev.update(&gt, &pred)?;
/// let report = ev.compute()?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct DetectionEval {
    /// The configuration as constructed.
    params: Params,
    eval_mode: EvalMode,
    /// `None` until the categories are known: given at construction, or read
    /// off the first ground truth.
    stream: Option<StreamingEval>,
    /// The categories are the labels seen, and grow as new ones arrive.
    inferred: bool,
    /// An update has succeeded.
    updated: bool,
    /// Where the image ids so far came from.
    ids: ImageIds,
}

/// Where an evaluator's image ids come from. One evaluator has one source:
/// an id counted here could be the id another update gives, and the later
/// image would replace the earlier.
///
/// The source is the form the caller feeds in, never what the data happened
/// to hold: [`ImageUpdate::gives_ids`] decides it for an item, with rows or
/// without.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum ImageIds {
    /// No image yet.
    Unset,
    /// The data: a dataset's images, or the `image_ids` of items.
    Given,
    /// Counted here, for items that carry none: `1..=count` so far, in the
    /// order the images arrived.
    Counted { count: u64 },
}

/// One image of [`DetectionEval::update_images`]: its ground truth, its
/// predictions, and what else is known about it.
///
/// ```
/// use hotcoco::data::{Annotations, ObjectColumns, Predictions};
/// use hotcoco::detection::ImageUpdate;
/// use hotcoco::BoxFormat;
///
/// let gt = Annotations::from_columns(
///     ObjectColumns::new(vec![1]).boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xyxy),
/// )?;
/// let pred = Predictions::from_columns(
///     ObjectColumns::new(vec![1])
///         .boxes(vec![[1.0, 0.0, 10.0, 10.0]], BoxFormat::Xyxy)
///         .scores(vec![0.9]),
/// )?;
/// let image = ImageUpdate::new(&gt, &pred);
/// # let _ = image;
/// # Ok::<(), hotcoco::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ImageUpdate<'a> {
    gt: &'a data::Annotations,
    pred: &'a data::Predictions,
    id: Option<u64>,
    /// The id given for the predictions alone.
    pred_id: Option<u64>,
    size: Option<(u32, u32)>,
    /// Set by [`image`](Self::image) and [`lists`](Self::lists): the two
    /// lists are the image's own, empty or not.
    lists: bool,
    absent_labels: &'a [u64],
    partial_labels: &'a [u64],
}

impl<'a> ImageUpdate<'a> {
    /// One image's ground truth and predictions. Neither needs `image_ids`:
    /// the two are one image's because they are given together.
    pub fn new(gt: &'a data::Annotations, pred: &'a data::Predictions) -> Self {
        ImageUpdate {
            gt,
            pred,
            id: None,
            pred_id: None,
            size: None,
            lists: false,
            absent_labels: &[],
            partial_labels: &[],
        }
    }

    /// Sets the image's facts from `image`: its id, its size when it has
    /// both sides, and the two lists the LVIS protocol reads.
    #[must_use]
    pub fn image(mut self, image: &'a data::Image) -> Self {
        self.id = Some(image.id());
        self.size = image.height().zip(image.width());
        self.lists = true;
        self.absent_labels = image.absent_labels();
        self.partial_labels = image.partial_labels();
        self
    }

    /// Sets the two lists the LVIS protocol reads, for an item that is not
    /// an [`image`](Self::image): the classes known to be absent from the
    /// image, and the classes not fully labeled in it. Either may be empty.
    #[must_use]
    pub fn lists(mut self, absent_labels: &'a [u64], partial_labels: &'a [u64]) -> Self {
        self.lists = true;
        self.absent_labels = absent_labels;
        self.partial_labels = partial_labels;
        self
    }

    /// Sets the image's id, for an item that knows it and nothing else about
    /// the image: a torchvision target's `image_id`.
    #[must_use]
    pub fn image_id(mut self, id: u64) -> Self {
        self.id = Some(id);
        self
    }

    /// Sets the image id the predictions were given with, when they carry
    /// one of their own. It must be the item's.
    #[must_use]
    pub fn pred_image_id(mut self, id: u64) -> Self {
        self.pred_id = Some(id);
        self
    }

    /// Whether the item is in the form that gives image ids: it has an id
    /// ([`image`](Self::image), [`image_id`](Self::image_id)), or either
    /// side has an `image_ids` column, with rows or without. An item that is
    /// neither is in the counted form, and is numbered as it arrives.
    fn gives_ids(&self) -> bool {
        self.id.is_some()
            || self.pred_id.is_some()
            || self.gt.image_ids().is_some()
            || self.pred.image_ids().is_some()
    }

    /// The image id the item carries: its image's, or the one id its rows
    /// name. `None` when it carries none.
    fn given_id(&self, at: usize) -> Result<Option<u64>> {
        let gt = one_image(self.gt.image_ids(), "gt", at)?;
        let pred = one_image(self.pred.image_ids(), "pred", at)?;
        let mut ids = [self.id, self.pred_id, gt, pred].into_iter().flatten();
        let Some(id) = ids.next() else {
            return Ok(None);
        };
        match ids.find(|&other| other != id) {
            Some(other) => Err(Error::InvalidInput(format!(
                "gt[{at}] and pred[{at}] name images {id} and {other}: item {at} of each list \
                 is one image"
            ))),
            None => Ok(Some(id)),
        }
    }

    /// The `(height, width)` of the image: the one given, or for a mask run
    /// the size its masks share.
    fn size(&self, at: usize, mask_run: bool) -> Result<(u32, u32)> {
        if !mask_run {
            return Ok(self.size.unwrap_or((0, 0)));
        }
        let gt = mask_sizes(self.gt.masks(), self.gt.mask_missing());
        let pred = mask_sizes(self.pred.masks(), self.pred.mask_missing());
        let mut sizes = (gt.map(|size| ("gt", size))).chain(pred.map(|size| ("pred", size)));
        // The size the masks are held to: the image's when it was given
        // with both sides, and the first mask's otherwise.
        let (expected, other) = match self.size.filter(|&(h, w)| h != 0 && w != 0) {
            Some(size) => (size, "the image is"),
            None => match sizes.next() {
                Some((_, first)) => (first, "another mask of the image is"),
                None => return Ok(self.size.unwrap_or((0, 0))),
            },
        };
        match sizes.find(|&(_, size)| size != expected) {
            Some((side, (h, w))) => Err(Error::InvalidInput(format!(
                "{side}[{at}]: a mask is {h} by {w} and {other} {} by {}: \
                 every mask of one image has the image's size",
                expected.0, expected.1
            ))),
            None => Ok(self.size.unwrap_or(expected)),
        }
    }
}

/// The one image the rows of an item name, `None` for an item without
/// `image_ids` or without rows.
fn one_image(image_ids: Option<&[u64]>, side: &str, at: usize) -> Result<Option<u64>> {
    let Some((&first, rest)) = image_ids.and_then(<[u64]>::split_first) else {
        return Ok(None);
    };
    match rest.iter().find(|&&id| id != first) {
        Some(other) => Err(Error::InvalidInput(format!(
            "{side}[{at}]: image_ids name images {first} and {other}: an item holds the \
             objects of one image"
        ))),
        None => Ok(Some(first)),
    }
}

/// The size of each row that has a mask.
fn mask_sizes<'a>(
    masks: Option<&'a data::Masks>,
    missing: Option<&'a [bool]>,
) -> impl Iterator<Item = (u32, u32)> + 'a {
    let n = masks.map_or(0, data::Masks::len);
    (0..n)
        .filter(move |&i| !missing.is_some_and(|m| m.get(i).copied().unwrap_or(false)))
        .filter_map(move |i| masks.and_then(|m| m.size(i)))
}

impl DetectionEval {
    /// An evaluator with `params` under `eval_mode`'s protocol, its
    /// categories `categories`, or the data's when `None`.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for no IoU threshold, recall threshold,
    /// `max_dets` cap, or area range, a threshold outside 0 to 1, an area
    /// range whose lower bound is above its upper, two categories with one
    /// id, and [`EvalMode::OpenImages`], which is not supported yet:
    /// hierarchy expansion needs the whole ground truth before the first
    /// image is matched.
    pub fn new(
        params: Params,
        eval_mode: EvalMode,
        categories: Option<Vec<Category>>,
    ) -> Result<Self> {
        if eval_mode == EvalMode::OpenImages {
            return Err(Error::InvalidInput(
                "DetectionEval does not support Open Images yet: hierarchy expansion needs the \
                 whole ground truth before the first image is matched. COCOeval evaluates \
                 Open Images."
                    .to_string(),
            ));
        }
        check_params(&params)?;
        if let Some(categories) = &categories {
            // A class list holds an id once; this is its error.
            data::Classes::from_categories(categories.clone())?;
        }
        let stream = categories
            .map(|c| StreamingEval::new(params.clone(), eval_mode, c))
            .transpose()?;
        Ok(DetectionEval {
            params,
            eval_mode,
            stream,
            inferred: false,
            updated: false,
            ids: ImageIds::Unset,
        })
    }

    /// The configuration as constructed.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The protocol.
    pub fn eval_mode(&self) -> EvalMode {
        self.eval_mode
    }

    /// The categories, once known: given at construction, read off the first
    /// ground truth, or inferred from the labels seen so far.
    pub fn categories(&self) -> Option<&[Category]> {
        self.stream.as_ref().map(StreamingEval::categories)
    }

    /// Match the images of `gt` against `pred` and keep the matches.
    ///
    /// Every image of `gt` is evaluated, those without annotations
    /// included, as [`COCOeval`](super::COCOeval) evaluates every image of
    /// its ground truth. A prediction on an image `gt` lacks is dropped with
    /// a warning, as `load_res` warns. An image seen again replaces its
    /// earlier result. Returns the warnings pairing `pred` with `gt` gave.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`] for an annotation or prediction in a
    /// category outside the fixed list, and the errors
    /// [`COCOeval::evaluate`](super::COCOeval::evaluate) checks for. A
    /// rejected update leaves the evaluator as it was.
    ///
    /// `Error::InvalidInput` when a side that has rows has none with the
    /// geometry the run reads: boxes for a box run, masks for a mask run,
    /// keypoints, or oriented boxes. `load_res` draws a mask from a box
    /// result that has none, as pycocotools does; this evaluator does not.
    ///
    /// `Error::InvalidState` after an
    /// [`update_images`](Self::update_images) whose images carried no ids:
    /// the ids counted there could be this ground truth's.
    pub fn update(&mut self, gt: &Arc<COCO>, pred: &Predictions) -> Result<Vec<String>> {
        self.update_from(GtSource::Records(Arc::clone(gt)), Cow::Borrowed(pred))
    }

    /// [`update`](Self::update) with a ground truth held as columns, which
    /// [`data::Dataset::ground_truth`] gives: the same matches and the same
    /// numbers as `update(gt.coco(), pred)`. A box, keypoint, or mask run
    /// reads the columns and builds no ground-truth record. An oriented-box
    /// run reads records built for it from the columns, which hold what the
    /// run reads of `gt.coco()` and no more.
    ///
    /// The predictions are taken by value: those held as records become the
    /// results set that is matched, where [`update`](Self::update) copies
    /// them.
    ///
    /// # Errors
    ///
    /// Those of [`update`](Self::update).
    pub fn update_columns(
        &mut self,
        gt: &Arc<GroundTruthColumns>,
        pred: Predictions,
    ) -> Result<Vec<String>> {
        self.update_from(GtSource::Columns(Arc::clone(gt)), Cow::Owned(pred))
    }

    fn update_from(&mut self, gt: GtSource, pred: Cow<'_, Predictions>) -> Result<Vec<String>> {
        if let ImageIds::Counted { .. } = self.ids {
            return Err(mixed_ids("image ids", "none"));
        }
        let iou_type = self.params.iou_type;
        let gt = match gt {
            GtSource::Columns(columns) if !reads_columns(iou_type, self.eval_mode) => {
                GtSource::Records(Arc::clone(columns.evaluated_coco(iou_type)))
            }
            gt => gt,
        };
        let no_geometry_at_all = match &gt {
            GtSource::Records(coco) => {
                let records = &coco.dataset.annotations;
                !records.is_empty() && !records.iter().any(|a| record_has_geometry(iou_type, a))
            }
            // A box, keypoint, or mask run, by `reads_columns`.
            GtSource::Columns(columns) => {
                let view = columns.view();
                let has_geometry = match iou_type {
                    IouType::Keypoints => view.has_keypoints,
                    IouType::Segm => view.has_masks,
                    _ => view.has_boxes,
                };
                view.len() > 0 && !has_geometry
            }
        };
        if no_geometry_at_all {
            return Err(no_geometry(iou_type, "the ground truth has"));
        }
        let has = |a: &types::Annotation| record_has_geometry(iou_type, a);
        if !pred.is_empty() && !pred.any_record(iou_type, has) {
            return Err(no_geometry(iou_type, "the predictions have"));
        }
        let mut off_size = None;
        if iou_type == IouType::Segm {
            pred.check_mask_sizes(|id| gt.image_size(id))?;
            off_size = gt.mask_size_note();
        }
        let mut warnings = self.apply(&gt, pred)?;
        warnings.extend(off_size);
        self.ids = ImageIds::Given;
        Ok(warnings)
    }

    /// Match a batch given image by image: item `i` is one image's ground
    /// truth and its predictions, paired by position, as a validation loop
    /// has them.
    ///
    /// # Where the image ids come from
    ///
    /// An item is in one of two forms, by what it was given and not by
    /// whether it has rows:
    ///
    /// - It **gives ids** when it has an id of its own
    ///   ([`ImageUpdate::image`], [`ImageUpdate::image_id`]) or either side
    ///   has an `image_ids` column, even one with no rows. Those are the
    ///   ids, as in [`update`](Self::update): an image seen again replaces
    ///   its earlier result, and evaluators fed in several processes
    ///   [`merge`](Self::merge) by them. An item's rows name one image, and
    ///   the two sides of an item name the same one. An item in this form
    ///   that names no image, because it has no id of its own and no rows,
    ///   is left out with a warning: it has nothing to match.
    /// - It is **counted** when it has none of those. Each such item is a
    ///   new image, numbered in the order the images arrive across every
    ///   call, and an item with no rows is an image too, as an image without
    ///   annotations is an image of the dataset [`update`](Self::update)
    ///   takes.
    ///
    /// Every item of a call is in one form, and every call to one evaluator:
    /// a number counted here could be an id the data gives. So a loop whose
    /// first image has nothing on it sets the evaluator's form like any
    /// other.
    ///
    /// `classes` is the class list the images came with, read as
    /// [`update`](Self::update) reads its ground truth's: it fixes the
    /// categories when none are fixed yet. Without it they are inferred from
    /// the labels seen.
    ///
    /// For a mask run, an image without a size takes the size its masks
    /// share. The LVIS protocol reads each image's two lists, so under it
    /// every item carries them: an [`ImageUpdate::image`], or one given
    /// [`ImageUpdate::lists`].
    ///
    /// Returns the warnings the update gave.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput`, naming the item, when an item names two
    /// images, when some items give ids and others do not, when an item that
    /// gives ids has rows and names no image, when two items are the same
    /// image, when predictions have no scores, when a side with rows lacks
    /// the column the run's geometry reads, when the masks of one image
    /// differ in size, and under the LVIS protocol for an item without
    /// the two lists; and the errors of [`update`](Self::update).
    /// `Error::InvalidState` when this call gives ids and an earlier one
    /// counted them, or the reverse. A rejected update leaves the evaluator
    /// as it was.
    pub fn update_images(
        &mut self,
        images: &[ImageUpdate<'_>],
        classes: Option<&data::Classes>,
    ) -> Result<Vec<String>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let iou_type = self.params.iou_type;
        for (at, image) in images.iter().enumerate() {
            if self.eval_mode == EvalMode::Lvis && !image.lists {
                return Err(Error::InvalidInput(format!(
                    "gt[{at}]: the LVIS protocol reads two lists from each image, the classes \
                     known to be absent and the classes not fully labeled, and this item \
                     carries neither: pass Image items (from a Dataset), or dicts with \
                     absent_labels and partial_labels"
                )));
            }
            if !image.gt.is_empty() && !image.gt.has_geometry(iou_type) {
                return Err(no_geometry(iou_type, &format!("gt[{at}] has")));
            }
            if !image.pred.is_empty() && !image.pred.has_geometry(iou_type) {
                return Err(no_geometry(iou_type, &format!("pred[{at}] has")));
            }
            if !image.pred.is_empty() && image.pred.scores().is_none() {
                return Err(Error::InvalidInput(format!(
                    "pred[{at}]: the predictions have no scores, which rank them: give every \
                     prediction a score"
                )));
            }
        }
        // The form is what the caller gave, never what happened to be empty.
        let counted = !images.iter().any(ImageUpdate::gives_ids);
        if !counted && let Some(at) = images.iter().position(|image| !image.gives_ids()) {
            return Err(Error::InvalidInput(format!(
                "gt[{at}] and pred[{at}] carry no image_ids and other items do: give every \
                 item image_ids, or none"
            )));
        }
        let given = (images.iter().enumerate())
            .map(|(at, image)| image.given_id(at))
            .collect::<Result<Vec<_>>>()?;
        let first = match (self.ids, counted) {
            (ImageIds::Given, true) => {
                return Err(mixed_ids("none", "image ids"));
            }
            (ImageIds::Counted { .. }, false) => {
                return Err(mixed_ids("image ids", "none"));
            }
            (ImageIds::Counted { count }, true) => count + 1,
            _ => 1,
        };
        if counted && !self.params.img_ids.is_empty() {
            return Err(Error::InvalidInput(
                "params.img_ids selects images by id, and these images carry none: give each \
                 item image_ids"
                    .into(),
            ));
        }

        let mask_run = iou_type == IouType::Segm;
        let mut warnings = Vec::new();
        let mut records = types::Dataset {
            categories: classes
                .map(data::Classes::to_categories)
                .unwrap_or_default(),
            ..Default::default()
        };
        let mut parts = Vec::with_capacity(images.len());
        let mut image_of = Vec::with_capacity(images.len());
        let mut seen = rustc_hash::FxHashMap::default();
        for (at, (image, given)) in images.iter().zip(given).enumerate() {
            let id = match given {
                Some(id) => id,
                None if counted => first + image_of.len() as u64,
                None if image.gt.is_empty() && image.pred.is_empty() => {
                    warnings.push(format!(
                        "gt[{at}] and pred[{at}] have no rows, so they name no image, and this \
                         evaluator's images go by their ids: the image is left out. It has \
                         nothing to match, so no metric changes."
                    ));
                    continue;
                }
                None => {
                    return Err(Error::InvalidInput(format!(
                        "gt[{at}] and pred[{at}] have rows and name no image: the side with an \
                         image_ids column has no rows, and the side with rows has no image_ids. \
                         Give the rows image_ids"
                    )));
                }
            };
            if let Some(earlier) = seen.insert(id, at) {
                return Err(Error::InvalidInput(format!(
                    "gt[{earlier}] and gt[{at}] are both image {id}: one update holds an image \
                     once"
                )));
            }
            let (height, width) = image.size(at, mask_run)?;
            records.images.push(types::Image {
                id,
                height,
                width,
                neg_category_ids: image.absent_labels.to_vec(),
                not_exhaustive_category_ids: image.partial_labels.to_vec(),
                ..Default::default()
            });
            // Ids of the update's own, as `StreamingEval::update` gives them:
            // the evaluator reads each annotation through its id.
            let start = records.annotations.len() as u64;
            let rows = image.gt.to_records().into_iter().zip(start + 1..);
            records.annotations.extend(rows.map(|(mut record, ann_id)| {
                record.id = ann_id;
                record.image_id = id;
                record
            }));
            parts.push(image.pred);
            image_of.push(id);
        }
        let source = if counted {
            ImageIds::Counted {
                count: first - 1 + image_of.len() as u64,
            }
        } else {
            ImageIds::Given
        };
        if image_of.is_empty() {
            // Every item was left out. Nothing was matched, and the form the
            // call came in is still the evaluator's from here on.
            self.ids = source;
            return Ok(warnings);
        }
        let pred = Arc::new(data::Predictions::stacked(&parts, &image_of)?).to_engine_shared()?;
        let gt = GtSource::Records(Arc::new(COCO::from_dataset(records)));
        warnings.extend(self.apply(&gt, Cow::Owned(pred))?);
        self.ids = source;
        Ok(warnings)
    }

    /// [`update`](Self::update), once the caller has settled where the image
    /// ids come from.
    fn apply(&mut self, gt: &GtSource, pred: Cow<'_, Predictions>) -> Result<Vec<String>> {
        let created = self.stream.is_none();
        if created {
            let categories = gt.categories().to_vec();
            self.inferred = categories.is_empty();
            self.stream = Some(StreamingEval::new(
                self.params.clone(),
                self.eval_mode,
                categories,
            )?);
        }
        let result = self.update_stream(gt, pred);
        if result.is_err() && created {
            self.stream = None;
            self.inferred = false;
        }
        if result.is_ok() {
            self.updated = true;
        }
        // The checks are `load_res`'s, a method this evaluator's caller
        // never called, so its name comes off what they say.
        result.map(|warnings| {
            let reworded = |w: String| match w.strip_prefix("load_res() warning — ") {
                Some(rest) => rest.to_owned(),
                None => w,
            };
            warnings.into_iter().map(reworded).collect()
        })
    }

    fn update_stream(&mut self, gt: &GtSource, pred: Cow<'_, Predictions>) -> Result<Vec<String>> {
        let refill = self.params.cat_ids.is_empty();
        let stream = self.stream.as_mut().expect("update() made the stream");
        let labels = gt.labels().chain(pred.category_ids());
        let unknown = stream.unknown_ids(labels);

        let undo = (!unknown.is_empty()).then(|| stream.category_state());
        if !unknown.is_empty() {
            if !self.inferred {
                return Err(Error::UnknownCategoryIds(unknown));
            }
            let named = unknown.into_iter().map(|id| Category {
                id,
                name: placeholder_cat_name(id),
                ..Default::default()
            });
            stream.add_categories(named.collect(), refill);
        }
        let result = Self::match_update(stream, gt, pred);
        if let (Err(_), Some(undo)) = (&result, undo) {
            stream.restore_category_state(undo);
        }
        result
    }

    fn match_update(
        stream: &mut StreamingEval,
        gt: &GtSource,
        pred: Cow<'_, Predictions>,
    ) -> Result<Vec<String>> {
        let ids = stream.image_scope(gt.image_ids());
        let (dt, warnings) = match pred.columns_for(gt) {
            Some(columns) => {
                let columns = columns?;
                let warnings = columns.load_warnings().to_vec();
                (DtSource::Columns(Arc::new(columns)), warnings)
            }
            None => {
                // Predictions the caller gave up are the results' records.
                let results = match pred {
                    Cow::Borrowed(pred) => pred.to_results(gt.results_base())?,
                    Cow::Owned(pred) => pred.into_results(gt.results_base())?,
                };
                let warnings = results.load_warnings().to_vec();
                (DtSource::Records(Arc::new(results)), warnings)
            }
        };
        if !ids.is_empty() {
            stream.match_batch(gt.clone(), dt, ids)?;
        }

        Ok(warnings)
    }

    /// Fold `other`'s updates into this evaluator, as if they had been made
    /// here: the use is a run split across processes.
    ///
    /// When the images carry ids, an image present in both keeps `other`'s
    /// result. When both evaluators counted their images
    /// ([`update_images`](Self::update_images) without ids), `other`'s are
    /// numbered after this one's, as if its updates had followed these: every
    /// image of both is kept, so each process must have been fed different
    /// images.
    ///
    /// # Errors
    ///
    /// Both must have the same protocol and params, and, once each has seen
    /// data, the same categories; inferred categories are joined. A mismatch
    /// is an error naming what differs. `Error::InvalidState` when one
    /// evaluator's images carry ids and the other's were counted. `self` is
    /// then as it was.
    pub fn merge(&mut self, other: DetectionEval) -> Result<()> {
        if self.eval_mode != other.eval_mode {
            return Err(mismatch("eval_mode"));
        }
        if let Some(field) = params_mismatch(&self.params, &other.params) {
            return Err(mismatch(&format!("params.{field}")));
        }
        let (ids, offset) = match (self.ids, other.ids) {
            (ours, ImageIds::Unset) => (ours, 0),
            (ImageIds::Unset, theirs) => (theirs, 0),
            (ImageIds::Given, ImageIds::Given) => (ImageIds::Given, 0),
            (ImageIds::Counted { count: ours }, ImageIds::Counted { count: theirs }) => (
                ImageIds::Counted {
                    count: ours + theirs,
                },
                ours,
            ),
            (ImageIds::Given, ImageIds::Counted { .. })
            | (ImageIds::Counted { .. }, ImageIds::Given) => {
                return Err(Error::InvalidState(
                    "cannot merge an evaluator whose images carry ids with one that numbered \
                     its images by position: the numbers could be the other's ids. Give every \
                     item image_ids when evaluating across processes."
                        .into(),
                ));
            }
        };
        let Some(theirs) = other.stream else {
            // Nothing matched there, but the form its updates came in is
            // this evaluator's from here on, as if they had been made here.
            self.ids = ids;
            return Ok(());
        };
        let mut theirs = theirs.with_image_ids_moved(offset);
        let Some(ours) = self.stream.as_mut() else {
            self.stream = Some(theirs);
            self.inferred = other.inferred;
            self.updated |= other.updated;
            self.ids = ids;
            return Ok(());
        };
        if self.inferred && other.inferred {
            let refill = self.params.cat_ids.is_empty();
            let missing = |from: &StreamingEval, into: &StreamingEval| -> Vec<Category> {
                let ids = into.unknown_ids(from.categories().iter().map(|c| c.id));
                from.categories()
                    .iter()
                    .filter(|c| ids.binary_search(&c.id).is_ok())
                    .cloned()
                    .collect()
            };
            let (to_ours, to_theirs) = (missing(&theirs, ours), missing(ours, &theirs));
            let undo = ours.category_state();
            ours.add_categories(to_ours, refill);
            theirs.add_categories(to_theirs, refill);
            if let Err(e) = ours.merge(theirs) {
                ours.restore_category_state(undo);
                return Err(e);
            }
        } else {
            ours.merge(theirs)?;
        }
        self.updated |= other.updated;
        self.ids = ids;
        Ok(())
    }

    /// The report of every update so far: AP and AR, per class, curves,
    /// params, and provenance. The evaluator is left as it is, and takes
    /// further updates.
    ///
    /// # Errors
    ///
    /// `Error::InvalidState` before the first successful update: there is
    /// nothing to evaluate.
    pub fn compute(&self) -> Result<EvalReport> {
        let stream = match (&self.stream, self.updated) {
            (Some(stream), true) => stream,
            _ => {
                return Err(Error::InvalidState(
                    "compute() before any update(): there is nothing to evaluate yet".into(),
                ));
            }
        };
        let mut ev = stream.finalized();
        ev.accumulate();
        ev.summarize_lines();
        ev.report()
    }

    /// The evaluator's state as bytes, for [`from_bytes`](Self::from_bytes)
    /// to restore in this or another process. Not a stable interchange format
    /// across hotcoco versions.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header = serde_json::to_vec(&Header {
            eval_mode: mode_name(self.eval_mode).to_string(),
            params: ParamsState::from(&self.params),
            inferred: self.inferred,
            updated: self.updated,
            ids: self.ids,
        })
        .expect("a header of plain data serializes");
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        if let Some(stream) = &self.stream {
            out.extend_from_slice(&stream.to_bytes());
        }
        out
    }

    /// Restore an evaluator from [`to_bytes`](Self::to_bytes) output.
    ///
    /// # Errors
    ///
    /// Bytes that are truncated, were not written by `to_bytes`, or carry a
    /// format version this build does not know.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |why: &str| Error::InvalidInput(format!("invalid DetectionEval state: {why}"));
        if bytes.len() < 16 || &bytes[..4] != MAGIC {
            return Err(bad("not a DetectionEval state"));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(bad(&format!(
                "format version {version}, this build reads version {VERSION}"
            )));
        }
        let header_len = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let header_end = usize::try_from(header_len)
            .ok()
            .and_then(|n| n.checked_add(16))
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| bad("truncated header"))?;
        let header: Header =
            serde_json::from_slice(&bytes[16..header_end]).map_err(|e| bad(&e.to_string()))?;
        let eval_mode = match header.eval_mode.as_str() {
            "coco" => EvalMode::Coco,
            "lvis" => EvalMode::Lvis,
            other => return Err(bad(&format!("unknown eval mode {other:?}"))),
        };
        let rest = &bytes[header_end..];
        let stream = (!rest.is_empty())
            .then(|| StreamingEval::from_bytes(rest))
            .transpose()?;
        Ok(DetectionEval {
            params: Params::from(header.params),
            eval_mode,
            stream,
            inferred: header.inferred,
            updated: header.updated,
            ids: header.ids,
        })
    }
}

/// Whether `record` has the geometry a run of `iou_type` reads.
fn record_has_geometry(iou_type: IouType, record: &types::Annotation) -> bool {
    match iou_type {
        IouType::Bbox => record.bbox.is_some(),
        IouType::Segm => record.segmentation.is_some(),
        IouType::Keypoints => record.keypoints.is_some(),
        IouType::Obb => record.obb.is_some(),
    }
}

/// The error for a side with rows and none of the geometry the run reads.
/// `who` is the side and its verb: `"gt[3] has"`, `"the predictions have"`.
fn no_geometry(iou_type: IouType, who: &str) -> Error {
    let column = match iou_type {
        IouType::Bbox => "boxes",
        IouType::Segm => "masks",
        IouType::Keypoints => "keypoints",
        IouType::Obb => "oriented boxes",
    };
    let geometry = iou_type.geometry();
    let article = if geometry.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "an"
    } else {
        "a"
    };
    Error::InvalidInput(format!(
        "{who} no {column}, which {article} {geometry} run reads"
    ))
}

/// The error for an update whose image ids come from the other source than
/// the evaluator's earlier ones.
fn mixed_ids(this: &str, earlier: &str) -> Error {
    Error::InvalidState(format!(
        "this update gives {this}, and the evaluator's earlier updates gave {earlier}: an \
         image numbered by position could take an id the data gives. Give every update image \
         ids or none, or use one evaluator for each."
    ))
}

/// The configuration an evaluation can run: what a pycocotools `Params`
/// edited by hand can get wrong, refused before anything is matched.
fn check_params(params: &Params) -> Result<()> {
    let bad = |msg: String| Err(Error::InvalidInput(msg));
    if params.iou_thrs.is_empty() {
        return bad("iou_thrs is empty: give at least one IoU threshold".into());
    }
    if let Some(t) = params.iou_thrs.iter().find(|t| !(0.0..=1.0).contains(*t)) {
        return bad(format!("iou_thrs must be between 0 and 1, got {t}"));
    }
    if params.rec_thrs.is_empty() {
        return bad("rec_thrs is empty: give at least one recall threshold".into());
    }
    if let Some(t) = params.rec_thrs.iter().find(|t| !(0.0..=1.0).contains(*t)) {
        return bad(format!("rec_thrs must be between 0 and 1, got {t}"));
    }
    if params.max_dets.is_empty() {
        return bad("max_dets is empty: give at least one detection cap".into());
    }
    if params.area_ranges.is_empty() {
        return bad("area_ranges is empty: give at least one area range".into());
    }
    // Ordered or equal, which a NaN bound is not.
    let ordered = |r: &&crate::params::AreaRange| {
        matches!(
            r.range[0].partial_cmp(&r.range[1]),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    };
    if let Some(r) = params.area_ranges.iter().find(|r| !ordered(r)) {
        return bad(format!(
            "area range {:?} runs from {} to {}: its lower bound must not be above its upper",
            r.label, r.range[0], r.range[1]
        ));
    }
    Ok(())
}

const MAGIC: &[u8; 4] = b"HCDE";
/// Bumped whenever the bytes `to_bytes` writes change meaning.
/// 2: where the image ids come from, and how many were counted.
const VERSION: u32 = 2;

#[derive(Serialize, Deserialize)]
struct Header {
    eval_mode: String,
    params: ParamsState,
    inferred: bool,
    updated: bool,
    ids: ImageIds,
}

fn mode_name(mode: EvalMode) -> &'static str {
    match mode {
        EvalMode::Coco => "coco",
        EvalMode::Lvis => "lvis",
        EvalMode::OpenImages => unreachable!("rejected by new()"),
    }
}
