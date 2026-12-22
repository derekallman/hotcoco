//! The native detection evaluator: ground truth and predictions in, a
//! [`EvalReport`] out.
//!
//! [`DetectionEval`] is configured once, fed as many times as suits, and read
//! with [`compute`](DetectionEval::compute). [`update`](DetectionEval::update)
//! takes a ground truth and predictions paired by image id, a whole dataset
//! or a part of one; [`update_images`](DetectionEval::update_images) takes a
//! validation loop's batch, image by image, paired by position. Each update is
//! matched as it arrives and its matches are kept, on [`StreamingEval`]'s
//! engine, so a run's numbers are the same however it was batched, and the
//! same as [`COCOeval`]'s over the same data. Its inputs are kept too for a
//! run that is one whole file, and for any other on request: see
//! [`keep_inputs`](DetectionEval::keep_inputs).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::coco::{COCO, GroundTruthColumns, GtSource, no_labels};
use crate::data;
use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::image_ids::ImageIds;
use crate::params::{IouType, Params};
use crate::predictions::Predictions;
use crate::report::EvalReport;
use crate::types::{self, Category};

use super::dets::{DtSource, reads_columns};
use super::hierarchy::Hierarchy;
use super::inputs::{Inputs, InputsState, Kept};
use super::ranks::Ranks;
use super::streaming::{ParamsState, mismatch, params_mismatch};
use super::{
    COCOeval, CalibrationResult, CompareOpts, ComparisonResult, ConfusionMatrix, EvalMode,
    ImageDiagnostics, StreamingEval, TideErrors, compare,
};

/// Detection evaluation: AP and AR over boxes, masks, keypoints, or oriented
/// boxes, by the COCO, LVIS, or Open Images protocol.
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
    /// The texts of the images' ids and the categories' that are text, and
    /// maybe of others. What is matched knows them as numbers.
    names: IdNames,
    /// What the updates were given, where it is kept.
    kept: Kept,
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
    /// The texts of the ids below that are text.
    names: Option<&'a IdNames>,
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
            names: None,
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

    /// Sets the texts of the ids that are text among those set here: of
    /// [`image`](Self::image), [`lists`](Self::lists),
    /// [`image_id`](Self::image_id), and
    /// [`pred_image_id`](Self::pred_image_id). The two sides carry their own.
    #[must_use]
    pub fn id_names(mut self, names: &'a IdNames) -> Self {
        self.names = Some(names);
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

    /// Adds the texts of the item's ids, its rows' included, to `names`.
    fn join_names(&self, names: &mut IdNames) -> Result<()> {
        if let Some(ours) = self.names {
            let ids = self.id.into_iter().chain(self.pred_id);
            let lists = self.absent_labels.iter().chain(self.partial_labels);
            names.join_some(ours, ids.chain(lists.copied()))?;
        }
        for (theirs, image_ids, labels) in [
            (self.gt.id_names(), self.gt.image_ids(), self.gt.labels()),
            (
                self.pred.id_names(),
                self.pred.image_ids(),
                self.pred.labels(),
            ),
        ] {
            let ids = image_ids.into_iter().flatten().chain(labels);
            names.join_some(theirs, ids.copied())?;
        }
        Ok(())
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
    /// Under [`EvalMode::OpenImages`], ground-truth boxes count for every
    /// class above their own, and predictions do with `params.expand_dt`. The
    /// hierarchy is the one the categories hold in their supercategories;
    /// [`with_classes`](Self::with_classes) takes one with added parents.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for no IoU threshold, recall threshold,
    /// `max_dets` cap, or area range, a threshold outside 0 to 1, an area
    /// range whose lower bound is above its upper, a keypoint run's sigma that
    /// is not a positive number, two categories with one id, and
    /// [`EvalMode::OpenImages`] with a geometry other than boxes.
    pub fn new(
        params: Params,
        eval_mode: EvalMode,
        categories: Option<Vec<Category>>,
    ) -> Result<Self> {
        // A class list holds an id once; this is its error.
        let classes = categories.map(data::Classes::from_categories).transpose()?;
        Self::over(params, eval_mode, classes.as_ref())
    }

    /// [`new`](Self::new) with the categories `classes`, and the parents added
    /// to them with [`Classes::with_parents`](data::Classes::with_parents) or
    /// [`Classes::with_oid_hierarchy`](data::Classes::with_oid_hierarchy),
    /// which the Open Images protocol reads.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new).
    pub fn with_classes(
        params: Params,
        eval_mode: EvalMode,
        classes: &data::Classes,
    ) -> Result<Self> {
        Self::over(params, eval_mode, Some(classes))
    }

    fn over(params: Params, eval_mode: EvalMode, classes: Option<&data::Classes>) -> Result<Self> {
        check_params(&params)?;
        if eval_mode == EvalMode::OpenImages && params.iou_type != IouType::Bbox {
            return Err(Error::InvalidInput(format!(
                "the Open Images protocol evaluates boxes, not {}",
                params.iou_type.geometry()
            )));
        }
        let mut ev = DetectionEval {
            params,
            eval_mode,
            stream: None,
            inferred: false,
            updated: false,
            ids: ImageIds::Unset,
            names: classes.map_or_else(IdNames::default, |classes| classes.id_names().clone()),
            kept: Kept::default(),
        };
        if let Some(classes) = classes {
            ev.stream = Some(ev.stream_over(classes.to_categories(), Some(classes))?);
        }
        Ok(ev)
    }

    /// What matches images of `categories`. `classes` is the list they came
    /// from, when there is one: it can hold parents that records cannot.
    fn stream_over(
        &self,
        categories: Vec<Category>,
        classes: Option<&data::Classes>,
    ) -> Result<StreamingEval> {
        let params = self.params.clone();
        if self.eval_mode != EvalMode::OpenImages {
            return StreamingEval::new(params, self.eval_mode, categories);
        }
        let hierarchy = classes.map_or_else(
            || Hierarchy::from_categories(&categories),
            Hierarchy::from_classes,
        );
        Ok(StreamingEval::open_images(params, categories, hierarchy))
    }

    /// Whether to keep what every update is given, for
    /// [`tide_errors`](Self::tide_errors),
    /// [`confusion_matrix`](Self::confusion_matrix), and
    /// [`image_diagnostics`](Self::image_diagnostics), which read the boxes
    /// and masks and not the matches. Off by default.
    ///
    /// A run that is one [`update`](Self::update) of a whole dataset needs
    /// no such setting: the caller has loaded the data anyway, and the
    /// evaluator shares it. A loop's batches stay in memory with this on, are
    /// written by [`to_bytes`](Self::to_bytes), and are joined by
    /// [`merge`](Self::merge).
    ///
    /// Set it before the first update: it says nothing of an earlier one.
    #[must_use]
    pub fn keep_inputs(mut self, keep: bool) -> Self {
        self.kept = Kept::new(keep);
        if self.updated {
            self.kept.push(None);
        }
        self
    }

    /// The name of class `id`, or a placeholder built from the id for one
    /// without a name or not known: what an analysis that gives class ids is
    /// shown with.
    pub fn category_name(&self, id: u64) -> String {
        self.stream
            .as_ref()
            .map_or_else(|| self.names.placeholder(id), |s| s.category_name(id))
    }

    /// The texts of the ids that were text: of the images and classes of the
    /// updates, and of the annotations of a run whose inputs are
    /// [kept](Self::keep_inputs).
    pub fn id_names(&self) -> &IdNames {
        &self.names
    }

    /// Whether every update's inputs are kept: see
    /// [`keep_inputs`](Self::keep_inputs).
    pub fn keeps_inputs(&self) -> bool {
        self.kept.always()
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
    /// ground truth, or inferred from the labels seen so far. Under Open
    /// Images they include the hierarchy's groups that are no class of the
    /// data, which are scored as classes are.
    pub fn categories(&self) -> Option<&[Category]> {
        self.stream.as_ref().map(StreamingEval::categories)
    }

    /// The class list, once known: [`categories`](Self::categories) without
    /// the groups that are no class of the data, and with the parents the
    /// Open Images protocol reads. An evaluator made with it is this one's
    /// match.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when two categories of the data have one id.
    pub fn classes(&self) -> Result<Option<data::Classes>> {
        let Some(stream) = &self.stream else {
            return Ok(None);
        };
        let mut categories = stream.categories().to_vec();
        let Some(hierarchy) = stream.hierarchy() else {
            return self.classes_of(categories).map(Some);
        };
        categories.retain(|c| hierarchy.name_of(c.id).is_none());
        let classes = self.classes_of(categories)?;
        let name_of = |id: u64| {
            let class = || classes.get(id).map(data::Class::name);
            hierarchy.name_of(id).or_else(class)
        };
        let mut edges = Vec::new();
        for child in hierarchy.all_ids() {
            let parents = hierarchy.parents(child).iter();
            for (child, parent) in parents.filter_map(|&p| name_of(child).zip(name_of(p))) {
                // A supercategory is in the records already.
                if classes.parents_of_name(child).all(|known| known != parent) {
                    edges.push((child, parent));
                }
            }
        }
        Ok(Some(classes.with_parents(edges)))
    }

    fn classes_of(&self, categories: Vec<Category>) -> Result<data::Classes> {
        data::Classes::from_named_categories(categories, self.names.clone())
    }

    /// Match the images of `gt` against `pred` and keep the matches.
    ///
    /// Every image of `gt` is evaluated, those without annotations
    /// included, as [`COCOeval`] evaluates every image of
    /// its ground truth. A prediction on an image `gt` lacks is dropped with
    /// a warning, as `load_res` warns. An image seen again replaces its
    /// earlier result. Returns the warnings pairing `pred` with `gt` gave.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`] for an annotation or prediction in a
    /// category outside the fixed list, and the errors
    /// [`COCOeval::evaluate`] checks for. A
    /// rejected update leaves the evaluator as it was.
    ///
    /// `Error::InvalidInput` when a side that has rows has none with the
    /// geometry the run reads: boxes for a box run, masks for a mask run,
    /// keypoints, or oriented boxes. `load_res` draws a mask from a box
    /// result that has none, as pycocotools does; this evaluator does not.
    /// Also when an object has more or fewer keypoints than
    /// `params.kpt_oks_sigmas` has sigmas, which pair with them in order.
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
        // The texts are added before the update is known to be good: one
        // that is refused leaves some that no id here uses.
        if let GtSource::Columns(columns) = &gt {
            if !columns.has_labels() {
                return Err(no_labels("the ground truth has"));
            }
            self.learn(columns.id_names(), &gt)?;
        }
        let ids = pred.image_ids().chain(pred.category_ids());
        self.names.join_some(pred.id_names(), ids)?;
        let result = self.update_sources(gt, pred);
        self.told(result)
    }

    /// Adds the texts `names` has of the ids of `gt`: those of its
    /// annotations too, when they are kept for an analysis that gives them.
    fn learn(&mut self, names: &IdNames, gt: &GtSource) -> Result<()> {
        if self.kept.wants(true) {
            return self.names.join(names);
        }
        let categories = gt.categories().iter().map(|category| category.id);
        let ids = gt.image_ids().chain(categories);
        self.names.join_some(names, ids.chain(gt.labels()))
    }

    /// That `ids`, images of a further update or of another evaluator, are of
    /// the kind the images so far are, numbers or text: image `1` given again
    /// as `"1"` would count twice.
    fn check_images_alike(
        &self,
        names: &IdNames,
        ids: impl IntoIterator<Item = u64>,
    ) -> Result<()> {
        let seen = self.stream.iter().flat_map(|s| s.image_ids().take(1));
        let first = ids.into_iter().take(1);
        names.check_one_kind("the image ids so far and these", seen.chain(first))
    }

    /// What an update gave, its messages with the texts of the ids in them.
    fn told(&self, result: Result<Vec<String>>) -> Result<Vec<String>> {
        match result {
            Ok(warnings) => Ok((warnings.into_iter()).map(|w| self.names.tell(w)).collect()),
            Err(e) => Err(self.names.tell_error(e)),
        }
    }

    fn update_sources(&mut self, gt: GtSource, pred: Cow<'_, Predictions>) -> Result<Vec<String>> {
        self.ids.check_given()?;
        // Paired by id, the images of one side would match none of the
        // other's, and every object be missed with only a warning.
        let firsts = [gt.image_ids().next(), pred.image_ids().next()];
        self.names.check_one_kind(
            "the image ids of the ground truth and the predictions",
            firsts.into_iter().flatten(),
        )?;
        self.check_images_alike(&self.names, firsts[0])?;
        let iou_type = self.params.iou_type;
        let columns = match &gt {
            GtSource::Columns(columns) => Some(Arc::clone(columns)),
            GtSource::Records(_) => None,
        };
        let classes = columns.as_ref().map(|columns| columns.classes());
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
        self.check_sigmas(gt.keypoint_lens(), format_args!("the ground truth has"))?;
        self.check_sigmas(pred.keypoint_lens(), format_args!("the predictions have"))?;
        let mut off_size = None;
        if iou_type == IouType::Segm {
            pred.check_mask_sizes(|id| gt.image_size(id))?;
            off_size = gt.mask_size_note();
        }
        let mut warnings = self.apply(&gt, pred, classes, true)?;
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
        if let Some(classes) = classes {
            let ids = classes.iter().map(data::Class::id);
            self.names.join_some(classes.id_names(), ids)?;
        }
        for image in images {
            image.join_names(&mut self.names)?;
        }
        let result = self.update_items(images, classes);
        self.told(result)
    }

    fn update_items(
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
            if !image.gt.is_empty() && !image.gt.has_labels() {
                return Err(no_labels(&format!("gt[{at}] has")));
            }
            if !image.pred.is_empty() && !image.pred.has_labels() {
                return Err(no_labels(&format!("pred[{at}] has")));
            }
            if !image.gt.is_empty() && !image.gt.has_geometry(iou_type) {
                return Err(no_geometry(iou_type, &format!("gt[{at}] has")));
            }
            if !image.pred.is_empty() && !image.pred.has_geometry(iou_type) {
                return Err(no_geometry(iou_type, &format!("pred[{at}] has")));
            }
            for (side, column) in [
                ("gt", image.gt.keypoints()),
                ("pred", image.pred.keypoints()),
            ] {
                // A row without keypoints holds an empty list.
                let rows = column.map_or(&[][..], |column| column.values());
                let lens = rows.iter().map(Vec::len).filter(|&len| len > 0);
                self.check_sigmas(lens, format_args!("{side}[{at}] has"))?;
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
        let ids = given.iter().flatten().copied();
        self.names.check_one_kind("the image ids", ids.clone())?;
        self.check_images_alike(&self.names, ids)?;
        let first = if counted {
            self.ids.check_counted()? + 1
        } else {
            self.ids.check_given()?;
            1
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
        warnings.extend(self.apply(&gt, Cow::Owned(pred), classes, false)?);
        self.ids = source;
        Ok(warnings)
    }

    /// That a keypoint run has a sigma for each keypoint of every object.
    /// `lens` are the lengths of one side's `[x, y, v, ...]` lists, and `who`
    /// is the side and its verb.
    ///
    /// The default sigmas are those of COCO's 17 body keypoints. With another
    /// skeleton they would leave keypoints out, or weigh a hand as a nose.
    fn check_sigmas(
        &self,
        mut lens: impl Iterator<Item = usize>,
        who: std::fmt::Arguments<'_>,
    ) -> Result<()> {
        let sigmas = self.params.kpt_oks_sigmas.len();
        if self.params.iou_type != IouType::Keypoints {
            return Ok(());
        }
        match lens.find(|&len| len != 3 * sigmas) {
            None => Ok(()),
            Some(len) => Err(Error::InvalidInput(format!(
                "{who} an object with {} keypoint(s), and kpt_oks_sigmas has {sigmas}: give one \
                 sigma for each keypoint, in order",
                len / 3
            ))),
        }
    }

    /// [`update`](Self::update), once the caller has settled where the image
    /// ids come from. `classes` is the class list `gt` came with, and `whole`
    /// says the update is a dataset and its predictions, not a batch given
    /// image by image.
    fn apply(
        &mut self,
        gt: &GtSource,
        pred: Cow<'_, Predictions>,
        classes: Option<&data::Classes>,
        whole: bool,
    ) -> Result<Vec<String>> {
        let created = self.stream.is_none();
        if created {
            let categories = gt.categories().to_vec();
            self.inferred = categories.is_empty();
            self.stream = Some(self.stream_over(categories, classes)?);
        }
        let result = self.update_stream(gt, pred, whole);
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

    fn update_stream(
        &mut self,
        gt: &GtSource,
        pred: Cow<'_, Predictions>,
        whole: bool,
    ) -> Result<Vec<String>> {
        let refill = self.params.cat_ids.is_empty();
        let stream = self.stream.as_mut().expect("update() made the stream");
        let labels = gt.labels().chain(pred.category_ids());
        let unknown = stream.unknown_ids(labels);

        let undo = (!unknown.is_empty()).then(|| stream.category_state());
        if !unknown.is_empty() {
            if !self.inferred {
                return Err(Error::UnknownCategoryIds(unknown));
            }
            let known = stream.categories().iter().map(|category| category.id);
            let ids = known.chain(unknown.iter().copied());
            self.names.check_one_kind("the labels", ids)?;
            let named = unknown.into_iter().map(|id| Category {
                id,
                name: self.names.placeholder(id),
                ..Default::default()
            });
            stream.add_categories(named.collect(), refill);
        }
        let result = Self::match_update(stream, &mut self.kept, &self.names, gt, pred, whole);
        if let (Err(_), Some(undo)) = (&result, undo) {
            stream.restore_category_state(undo);
        }
        result
    }

    fn match_update(
        stream: &mut StreamingEval,
        kept: &mut Kept,
        names: &IdNames,
        gt: &GtSource,
        pred: Cow<'_, Predictions>,
        whole: bool,
    ) -> Result<Vec<String>> {
        let ids = stream.image_scope(gt.image_ids(), names);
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
            let inputs = (kept.wants(whole))
                .then(|| Inputs::new(gt.clone(), dt.clone(), ids.clone(), !whole));
            stream.match_batch(gt.clone(), dt, ids, names)?;
            kept.push(inputs);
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
    /// Both must have the same protocol, params, and
    /// [`keep_inputs`](Self::keep_inputs), and, once each has seen data, the
    /// same categories; inferred categories are joined. A mismatch is an error
    /// naming what differs. `Error::InvalidState` when one evaluator's images
    /// carry ids and the other's were counted. `self` is then as it was.
    pub fn merge(&mut self, other: DetectionEval) -> Result<()> {
        if self.eval_mode != other.eval_mode {
            return Err(mismatch("eval_mode"));
        }
        if let Some(field) = params_mismatch(&self.params, &other.params) {
            return Err(mismatch(&format!("params.{field}")));
        }
        if self.kept.always() != other.kept.always() {
            return Err(mismatch("keep_inputs"));
        }
        let (ids, offset) = self.ids.merged(other.ids)?;
        self.names.join(&other.names)?;
        let theirs = other.stream.iter().flat_map(StreamingEval::image_ids);
        self.check_images_alike(&self.names, theirs)?;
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
            self.kept.merge(other.kept, offset);
            return Ok(());
        };
        if self.inferred && other.inferred {
            let refill = self.params.cat_ids.is_empty();
            let to_ours = missing_categories(&theirs, ours);
            let to_theirs = missing_categories(ours, &theirs);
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
        self.kept.merge(other.kept, offset);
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
        let mut ev = self.matched("compute()")?.finalized(&self.names);
        ev.accumulate();
        ev.summarize_lines();
        ev.report()
    }

    /// The matches so far, for `method`, which reads them.
    fn matched(&self, method: &str) -> Result<&StreamingEval> {
        self.matched_of(method, "")
    }

    /// [`matched`](Self::matched), with `of` saying whose they are.
    fn matched_of(&self, method: &str, of: &str) -> Result<&StreamingEval> {
        match (&self.stream, self.updated) {
            (Some(stream), true) => Ok(stream),
            _ => Err(Error::InvalidState(format!(
                "{method} before any update(){of}: there is nothing to evaluate yet"
            ))),
        }
    }

    /// F-beta scores of every update so far, under the names and by the rule
    /// of [`COCOeval::f_scores`]: `F1`, `F1_50`, and `F1_75` for a `beta` of 1.
    /// `None` for one that was not computed, such as `F1_50` on a grid without
    /// 0.5.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a `beta` that is not a positive, finite
    /// number, and `Error::InvalidState` before the first successful update.
    pub fn f_scores(&self, beta: f64) -> Result<BTreeMap<String, Option<f64>>> {
        if !(beta.is_finite() && beta > 0.0) {
            return Err(Error::InvalidInput(format!(
                "beta must be a positive number, got {beta}"
            )));
        }
        let mut ev = self.matched("f_scores()")?.finalized(&self.names);
        ev.accumulate();
        let scores = ev.f_scores(beta).into_iter();
        Ok(scores
            .map(|(name, score)| (name, crate::metrics::computed(score)))
            .collect())
    }

    /// How well the scores of every update so far predict whether a detection
    /// is correct: the result of [`COCOeval::calibration`] over the same data.
    ///
    /// # Errors
    ///
    /// Those of [`COCOeval::calibration`], and `Error::InvalidState` before
    /// the first successful update.
    pub fn calibration(&self, n_bins: usize, iou_threshold: f64) -> Result<CalibrationResult> {
        self.matched("calibration()")?
            .finalized(&self.names)
            .calibration(n_bins, iou_threshold)
    }

    /// One report per slice, a named list of image ids, in the order given:
    /// what [`compute`](Self::compute) returns for an evaluator fed only those
    /// images. Nothing is matched again. Slices may share images, and need not
    /// cover them all. Images given without ids are numbered from 1 in the
    /// order they arrived.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a slice that names an image no update held,
    /// and `Error::InvalidState` before the first successful update.
    pub fn slice_by(&self, slices: &[(String, Vec<u64>)]) -> Result<Vec<(String, EvalReport)>> {
        let stream = self.matched("slice_by()")?;
        for (name, ids) in slices {
            let unknown = stream.unseen_images(ids.iter().copied());
            if !unknown.is_empty() {
                return Err(Error::InvalidInput(self.names.tell(format!(
                    "slice {name:?}: image id(s) {unknown:?} are in no update so far"
                ))));
            }
        }
        stream.finalized(&self.names).slice_reports(slices)
    }

    /// `new` against this evaluator, the baseline, over the images both have
    /// seen: [`compare`](super::compare()), whose deltas are `new` minus the
    /// baseline.
    ///
    /// Classes an evaluator inferred from its labels are joined with the
    /// other's: a class only one model predicted has no ground truth, so it
    /// is in no mean.
    ///
    /// # Errors
    ///
    /// `Error::InvalidState` when either has had no successful update.
    /// `Error::InvalidInput` when the two differ in configuration or in the
    /// classes they were given, when they share no image, and when images
    /// cannot be paired: those of one carry ids and the other's were counted,
    /// or both were counted and one has more.
    pub fn compare(&self, new: &DetectionEval, opts: &CompareOpts) -> Result<ComparisonResult> {
        let ours = self.matched_of("compare()", " of the baseline")?;
        let theirs = new.matched_of("compare()", " of the new evaluator")?;
        let unpaired = |why: String| Err(Error::InvalidInput(format!("cannot compare: {why}")));
        match (self.ids, new.ids) {
            (ImageIds::Counted { count: a }, ImageIds::Counted { count: b }) if a != b => {
                return unpaired(format!(
                    "the images of both were numbered by position, and one has {a} images and \
                     the other {b}. Feed both the same images in the same order, or give every \
                     item image ids"
                ));
            }
            (ImageIds::Given, ImageIds::Counted { .. })
            | (ImageIds::Counted { .. }, ImageIds::Given) => {
                return unpaired(
                    "the images of one carry ids and the other numbered its images by position. \
                     Give every item image ids"
                        .into(),
                );
            }
            _ => {}
        }
        if self.eval_mode == new.eval_mode && ours.hierarchy() != theirs.hierarchy() {
            return unpaired(
                "the two have different class hierarchies, so a box counts for other classes in \
                 one than in the other. Give both the same classes"
                    .into(),
            );
        }
        let mut names = self.names.clone();
        names.join(&new.names)?;
        let to_ours = missing_categories(theirs, ours);
        let to_theirs = missing_categories(ours, theirs);
        for (side, inferred, missing) in [
            ("the baseline", self.inferred, &to_ours),
            ("the new evaluator", new.inferred, &to_theirs),
        ] {
            if !inferred && !missing.is_empty() {
                let ids: Vec<u64> = missing.iter().map(|c| c.id).collect();
                return unpaired(names.tell(format!(
                    "{side} was not given the classes {ids:?}, which the other has, and a mean \
                     over other classes is another metric. Give both the same classes"
                )));
            }
        }
        compare(
            &ours.finalized_with(to_ours, self.params.cat_ids.is_empty(), &names),
            &theirs.finalized_with(to_theirs, new.params.cat_ids.is_empty(), &names),
            opts,
        )
    }

    /// Which classes are taken for which: [`COCOeval::confusion_matrix`]'s
    /// matrix over the same data, matched across classes. `max_det` is the
    /// largest cap of the configuration when `None`.
    ///
    /// Callable any time, with any thresholds, while the evaluator has what
    /// its updates were given: after one [`update`](Self::update) of a
    /// dataset, or with [`keep_inputs`](Self::keep_inputs) on.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for an `iou_thr` of NaN. `Error::InvalidState`
    /// before the first successful update, and when the inputs were not kept.
    pub fn confusion_matrix(
        &self,
        iou_thr: f64,
        max_det: Option<usize>,
        min_score: Option<f64>,
    ) -> Result<ConfusionMatrix> {
        let (stream, ev, ranks) = self.with_inputs("confusion_matrix()")?;
        let mut matrix = ev.confusion_matrix(iou_thr, max_det, min_score)?;
        for id in &mut matrix.cat_ids {
            *id = ranks.labels.id(*id);
        }
        // The evaluator's class list, which the caller may have given, names
        // the classes, not the dataset's.
        let ids = matrix.cat_ids.iter();
        matrix.cat_names = ids.map(|&id| stream.category_name(id)).collect();
        Ok(matrix)
    }

    /// Where the lost AP goes, by kind of error: [`COCOeval::tide_errors`]
    /// over the same data. Callable when
    /// [`confusion_matrix`](Self::confusion_matrix) is.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for an evaluator that pools its classes, and the
    /// `Error::InvalidState` of [`confusion_matrix`](Self::confusion_matrix).
    pub fn tide_errors(&self, pos_thr: f64, bg_thr: f64) -> Result<TideErrors> {
        if !self.params.use_cats {
            return Err(Error::InvalidInput(
                "tide_errors() sorts errors by class, and this evaluator pools the classes: \
                 build it with use_cats on"
                    .into(),
            ));
        }
        let (ev, _) = self.evaluated("tide_errors()")?;
        ev.tide_errors(pos_thr, bg_thr)
    }

    /// What became of each annotation and detection, a score per image, and
    /// likely label errors: [`COCOeval::image_diagnostics`] over the same
    /// data. Callable when [`confusion_matrix`](Self::confusion_matrix) is.
    ///
    /// A detection's id is its row number over every update, from 1, as
    /// `load_res` numbers a results file. An annotation's is its dataset's;
    /// in a run fed image by image, or when two updates share an id, it is the
    /// row number too.
    ///
    /// # Errors
    ///
    /// The `Error::InvalidState` of [`confusion_matrix`](Self::confusion_matrix).
    pub fn image_diagnostics(&self, iou_thr: f64, score_thr: f64) -> Result<ImageDiagnostics> {
        let (ev, ranks) = self.evaluated("image_diagnostics()")?;
        let mut found = ev.image_diagnostics(iou_thr, score_thr)?;
        ranks.restore(&mut found);
        Ok(found)
    }

    /// A batch evaluator over what the updates were given, for `method`,
    /// which reads it, with the matches so far. Ids that are text are there by
    /// the numbers the `Ranks` give, so that a tie broken by id is broken as
    /// the texts are ordered.
    fn with_inputs(&self, method: &str) -> Result<(&StreamingEval, COCOeval, Ranks)> {
        let stream = self.matched(method)?;
        let Some((gt, dt)) = self.kept.joined(stream.categories()) else {
            let why = if self.kept.always() {
                "does not have those of every update(): either keep_inputs was turned on after \
                 the first, or the evaluator was restored from a state that could not hold an \
                 infinite score or coordinate"
            } else {
                "kept only the matches: build it with keep_inputs on to keep what every \
                 update() is given"
            };
            return Err(Error::InvalidState(format!(
                "{method} reads the boxes and masks, and this evaluator {why}"
            )));
        };
        let (mut params, hierarchy) = (stream.params().clone(), stream.hierarchy());
        let (ranks, gt, dt) = Ranks::give(&self.names, gt, dt);
        ranks.images.rank_all(&mut params.img_ids);
        ranks.labels.rank_all(&mut params.cat_ids);
        params.cat_ids.sort_unstable();
        let hierarchy = hierarchy.map(|h| h.renumbered(|id| ranks.labels.rank(id)));
        let ev = COCOeval::with_mode(gt, dt, params, self.eval_mode, hierarchy);
        Ok((stream, ev, ranks))
    }

    /// [`with_inputs`](Self::with_inputs), matched again: the analyses read
    /// full per-image records, which the matches kept here are not.
    fn evaluated(&self, method: &str) -> Result<(COCOeval, Ranks)> {
        let (_, mut ev, ranks) = self.with_inputs(method)?;
        ev.evaluate()?;
        Ok((ev, ranks))
    }

    /// The texts of the ids a restored evaluator can meet, and no others: its
    /// first dataset may have brought its every annotation's.
    fn own_names(&self) -> IdNames {
        if self.names.is_empty() {
            return IdNames::default();
        }
        let Some(stream) = &self.stream else {
            return self.names.clone();
        };
        let categories = stream.categories().iter().map(|category| category.id);
        let ids = stream.image_ids().chain(categories);
        self.names.only(ids.chain(self.kept.saved_annotation_ids()))
    }

    /// The evaluator's state as bytes, for [`from_bytes`](Self::from_bytes)
    /// to restore in this or another process. Not a stable interchange format
    /// across hotcoco versions.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header = serde_json::to_vec(&Header {
            eval_mode: self.eval_mode.state_name().to_string(),
            params: ParamsState::from(&self.params),
            inferred: self.inferred,
            updated: self.updated,
            ids: self.ids,
            names: self.own_names(),
            keep_inputs: self.kept.always(),
            inputs: self.kept.state(),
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
        let eval_mode = EvalMode::from_state_name(&header.eval_mode)
            .ok_or_else(|| bad(&format!("unknown eval mode {:?}", header.eval_mode)))?;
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
            names: header.names,
            kept: Kept::restored(header.keep_inputs, header.inputs)?,
        })
    }
}

/// The categories of `from` that `into` lacks.
fn missing_categories(from: &StreamingEval, into: &StreamingEval) -> Vec<Category> {
    let ids = into.unknown_ids(from.categories().iter().map(|c| c.id));
    from.categories()
        .iter()
        .filter(|c| ids.binary_search(&c.id).is_ok())
        .cloned()
        .collect()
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
    if params.iou_type == IouType::Keypoints {
        let positive = |s: &f64| s.is_finite() && *s > 0.0;
        if params.kpt_oks_sigmas.is_empty() {
            return bad("kpt_oks_sigmas is empty: give one sigma for each keypoint".into());
        }
        if let Some(s) = params.kpt_oks_sigmas.iter().find(|s| !positive(s)) {
            return bad(format!("kpt_oks_sigmas must be positive numbers, got {s}"));
        }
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
/// 3: what the updates were given, for an evaluator that keeps it.
/// 4: the texts of ids that are text.
const VERSION: u32 = 4;

#[derive(Serialize, Deserialize)]
struct Header {
    eval_mode: String,
    params: ParamsState,
    inferred: bool,
    updated: bool,
    ids: ImageIds,
    names: IdNames,
    keep_inputs: bool,
    inputs: Option<Vec<InputsState>>,
}
