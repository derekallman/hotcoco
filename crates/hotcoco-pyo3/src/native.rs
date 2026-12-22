//! Python binding for `detection.DetectionEval`, the native detection
//! evaluator.
//!
//! It reads the data model of `data.rs`: a `Dataset` and `Predictions` are
//! converted at the door to what the core evaluator reads, and so is a
//! training loop's batch, one item per image.

use std::borrow::Cow;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyMapping};

use hotcoco_core::data::{Annotations, Classes, Dataset, IdNames, ObjectColumns, Predictions};
use hotcoco_core::detection::ImageUpdate;
use hotcoco_core::{BoxFormat, Category, DetectionEval, Error, EvalMode, IouType};

use crate::convert::{
    as_array, boxes_arg, dict_list, extract_int, f64_vec, flag_vec, keypoints_arg, map_to_dict,
    py_to_category_with, record_list, type_name, with_context,
};
use crate::data::{
    Keywords, PyAnnotations, PyClasses, PyDataset, PyImage, PyMasks, PyPredictions, ids_arg,
    masks_arg,
};
use crate::ids::{IdReader, told};
use crate::report::PyReport;
use crate::{analyses, to_pyerr, warn_on_load};

/// The `classes=` argument: a `Classes`, or a list of category records.
pub(crate) fn classes_arg(obj: &Bound<'_, PyAny>) -> PyResult<Arc<Classes>> {
    if let Ok(classes) = obj.cast::<PyClasses>() {
        return Ok(Arc::clone(&classes.get().inner));
    }
    let list = record_list(obj).ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "classes must be a Classes or a list of dicts, got {}",
            type_name(obj)
        ))
    })?;
    let ids = IdReader::either();
    let categories: Vec<Category> = dict_list(&list, "classes", |c| py_to_category_with(c, &ids))?;
    let classes = Classes::from_named_categories(categories, ids.into_names()).map_err(to_pyerr)?;
    Ok(Arc::new(classes))
}

/// The dataset and position of an `Image`.
type ImageOf = (Arc<Dataset>, usize);

/// One image of a list given to `update`, as core reads it.
struct Item {
    gt: Arc<Annotations>,
    pred: Arc<Predictions>,
    /// Set when the ground truth was given as an `Image`.
    image: Option<ImageOf>,
    /// The `image_id` of a ground-truth dict.
    gt_id: Option<u64>,
    /// The `image_id` of a prediction dict.
    pred_id: Option<u64>,
    /// The `absent_labels` and `partial_labels` of a ground-truth dict.
    lists: Option<(Vec<u64>, Vec<u64>)>,
    /// The texts of the ids above.
    names: IdNames,
}

/// The ground truth of one item, as `gt_item` reads it.
struct GtItem {
    rows: Arc<Annotations>,
    image: Option<ImageOf>,
    /// A dict's `image_id`.
    id: Option<u64>,
    /// A dict's `absent_labels` and `partial_labels`.
    lists: Option<(Vec<u64>, Vec<u64>)>,
    /// The texts of the ids beside the rows.
    names: IdNames,
}

/// The two lists the LVIS protocol reads, from a dict that carries them:
/// `absent_labels` and `partial_labels`, each a list of labels, empty or
/// not. `None` when the dict has neither key; a dict with one names the
/// other.
fn dict_lists(dict: &Bound<'_, PyDict>, ids: &IdReader) -> PyResult<Option<(Vec<u64>, Vec<u64>)>> {
    let get = |key: &str| -> PyResult<Option<Vec<u64>>> {
        (dict.get_item(key)?.filter(|value| !value.is_none()))
            .map(|value| ids.stored_column(&as_array(&value, key)?, key))
            .transpose()
    };
    match (get("absent_labels")?, get("partial_labels")?) {
        (Some(absent), Some(partial)) => Ok(Some((absent, partial))),
        (None, None) => Ok(None),
        (absent, _) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "missing key '{}': an item carries both lists or neither, and an empty list \
             says the image has none",
            if absent.is_some() {
                "partial_labels"
            } else {
                "absent_labels"
            }
        ))),
    }
}

/// The `image_id` of a dict item, as a torchvision target carries it: an
/// int, a str, or an array or tensor of one element. `None` without the key.
pub(crate) fn dict_image_id(dict: &Bound<'_, PyDict>, ids: &IdReader) -> PyResult<Option<u64>> {
    let Some(value) = dict.get_item("image_id")?.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let py = dict.py();
    let array = as_array(&value, "image_id")?;
    let one = if array.len().is_ok_and(|n| n == 1) {
        array.get_item(0)?
    } else if array.len().is_ok() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "image_id holds {} values: an item is one image, and has one id",
            array.len()?
        )));
    } else {
        // A 0-d array: its one element.
        array.call_method0("item")?
    };
    ids.read(&one)
        .map(Some)
        .map_err(|e| crate::convert::field_error(py, "image_id", e))
}

/// What a run reads of an item, which decides the keys of a dict.
#[derive(Clone, Copy)]
pub(crate) enum Reads {
    /// A detection run: one geometry.
    Detection(IouType),
    /// A tracking run: boxes and tracks.
    Tracks,
}

/// The columns of a dict item, torchvision style: `boxes` (xyxy), `labels`,
/// and what the run or the side asks for. Any other key is ignored. A
/// value is an array, or anything `numpy.asarray` reads.
///
/// Only a detection run's `labels` are required here. Which geometry a run
/// reads, that predictions need scores, and that a tracking run needs tracks
/// are core's rules (`DetectionEval::update_images`,
/// `SequencePairs::from_frames`), checked there for a dict as for the types.
fn dict_columns(
    dict: &Bound<'_, PyDict>,
    reads: Reads,
    prediction: bool,
) -> PyResult<ObjectColumns> {
    let ids = IdReader::either();
    let raw = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(dict.get_item(key)?.filter(|value| !value.is_none()))
    };
    let get = |key: &str| raw(key)?.map(|value| as_array(&value, key)).transpose();
    // A key that is another spelling of one read here would be ignored
    // with the rest, and the run would go on without the column.
    let (tracks, geometry) = match reads {
        Reads::Detection(geometry) => (false, geometry),
        Reads::Tracks => (true, IouType::Bbox),
    };
    for (given, read) in MISSPELLED_KEYS {
        let is_read = match read {
            "boxes" | "labels" => true,
            "track_ids" => tracks,
            _ => !tracks,
        };
        if is_read && dict.contains(given)? {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "key '{given}' is not read from a dict item, which spells it '{read}'"
            )));
        }
    }
    let labels = (get("labels")?)
        .map(|labels| ids.stored_column(&labels, "labels"))
        .transpose()?;
    let track_ids = (if tracks { get("track_ids")? } else { None })
        .map(|track_ids| ids.stored_column(&track_ids, "track_ids"))
        .transpose()?;
    let mut columns = match labels {
        Some(labels) => ObjectColumns::new(labels),
        None if tracks => ObjectColumns::unlabeled(),
        None => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "missing key 'labels', which every run reads",
            ));
        }
    };
    columns = columns.id_names(ids.into_names());
    if let Some(track_ids) = track_ids {
        columns = columns.track_ids(track_ids);
    }
    if let Some(boxes) = get("boxes")? {
        columns = columns.boxes(boxes_arg(&boxes, "boxes")?, BoxFormat::Xyxy);
    }
    match geometry {
        IouType::Bbox => {}
        // Masks are encoded as they are read, so only a mask run reads them.
        IouType::Segm => {
            if let Some(masks) = raw("masks")? {
                let masks = if masks.is_instance_of::<PyMasks>() {
                    masks
                } else {
                    as_array(&masks, "masks")?
                };
                columns = columns.masks(masks_arg(&masks, "masks")?);
            }
        }
        IouType::Keypoints => {
            if let Some(keypoints) = get("keypoints")? {
                columns = columns.keypoints(keypoints_arg(&keypoints, "keypoints")?);
            }
        }
        IouType::Obb => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a dict item has no key for oriented boxes: an obb run takes a Dataset and \
                 Predictions",
            ));
        }
    }
    if tracks {
        if let Some(ignore) = get("ignore")?.filter(|_| !prediction) {
            columns = columns.ignore(flag_vec(&ignore, "ignore")?);
        }
    } else if prediction {
        if let Some(scores) = get("scores")? {
            columns = columns.scores(f64_vec(&scores, "scores")?);
        }
    } else {
        if let Some(crowd) = get("iscrowd")? {
            columns = columns.crowd(flag_vec(&crowd, "iscrowd")?);
        }
        if let Some(area) = get("area")? {
            columns = columns.areas(f64_vec(&area, "area")?);
        }
        if let Some(group_of) = get("group_of")? {
            columns = columns.group_of(flag_vec(&group_of, "group_of")?);
        }
    }
    Ok(columns)
}

/// Keys a dict item does not read, each beside the torchvision key that
/// holds the same column: the names of the types' own columns, and of a COCO
/// record's fields.
const MISSPELLED_KEYS: [(&str, &str); 12] = [
    ("crowd", "iscrowd"),
    ("xyxy", "boxes"),
    ("xywh", "boxes"),
    ("cxcywh", "boxes"),
    ("bbox", "boxes"),
    ("label", "labels"),
    ("category_id", "labels"),
    ("score", "scores"),
    ("mask", "masks"),
    ("segmentation", "masks"),
    ("is_group_of", "group_of"),
    ("track_id", "track_ids"),
];

/// The `TypeError` for an `Annotations` and a `Predictions` on each other's
/// side.
fn swapped(got: &str) -> PyErr {
    pyo3::exceptions::PyTypeError::new_err(format!(
        "got {got}: the two lists look swapped. Ground truth comes first: update(gt, pred)"
    ))
}

/// Item `i` of the ground-truth list: an `Annotations`, an `Image`, or a
/// dict.
fn gt_item(obj: &Bound<'_, PyAny>, reads: Reads) -> PyResult<GtItem> {
    let item = |rows, image, names| GtItem {
        rows,
        image,
        id: None,
        lists: None,
        names,
    };
    if let Ok(annotations) = obj.cast::<PyAnnotations>() {
        let rows = Arc::clone(&annotations.get().inner);
        return Ok(item(rows, None, IdNames::new()));
    }
    if let Ok(image) = obj.cast::<PyImage>() {
        let image = image.get();
        let rows = image.dataset.annotations_of(image.at);
        let of = (Arc::clone(&image.dataset), image.at);
        let names = image.dataset.id_names().clone();
        return Ok(item(Arc::new(rows), Some(of), names));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let columns = dict_columns(dict, reads, false)?;
        let annotations = Annotations::from_columns(columns).map_err(to_pyerr)?;
        if matches!(reads, Reads::Tracks) {
            return Ok(item(Arc::new(annotations), None, IdNames::new()));
        }
        let ids = IdReader::either();
        return Ok(GtItem {
            rows: Arc::new(annotations),
            image: None,
            id: dict_image_id(dict, &ids)?,
            lists: dict_lists(dict, &ids)?,
            names: ids.into_names(),
        });
    }
    if obj.is_instance_of::<PyPredictions>() {
        return Err(swapped("a Predictions as ground truth"));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "expected an Annotations, an Image, or a dict, got {}",
        type_name(obj)
    )))
}

/// Item `i` of the prediction list: a `Predictions` or a dict, and the
/// `image_id` of a detection run's dict, read by `ids`.
fn pred_item(
    obj: &Bound<'_, PyAny>,
    reads: Reads,
    ids: &IdReader,
) -> PyResult<(Arc<Predictions>, Option<u64>)> {
    if let Ok(predictions) = obj.cast::<PyPredictions>() {
        return Ok((Arc::clone(&predictions.get().inner), None));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let columns = dict_columns(dict, reads, true)?;
        let predictions = Predictions::from_columns(columns).map_err(to_pyerr)?;
        let id = match reads {
            Reads::Detection(_) => dict_image_id(dict, ids)?,
            Reads::Tracks => None,
        };
        return Ok((Arc::new(predictions), id));
    }
    if obj.is_instance_of::<PyAnnotations>() || obj.is_instance_of::<PyImage>() {
        return Err(swapped(&format!(
            "{} as a prediction",
            if obj.is_instance_of::<PyImage>() {
                "an Image"
            } else {
                "an Annotations"
            }
        )));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "expected a Predictions or a dict, got {}",
        type_name(obj)
    )))
}

/// An error unless the two lists of `update` have one item per `what` each.
fn same_length(gt: &Bound<'_, PyList>, pred: &Bound<'_, PyList>, what: &str) -> PyResult<()> {
    if gt.len() != pred.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "gt has {} items and pred has {}: the lists match by position, one item per {what}",
            gt.len(),
            pred.len()
        )));
    }
    Ok(())
}

/// The two lists of `TrackingEval.update`, one item per frame of a video.
pub(crate) fn frame_items(
    gt: &Bound<'_, PyList>,
    pred: &Bound<'_, PyList>,
) -> PyResult<Vec<(Arc<Annotations>, Arc<Predictions>)>> {
    let py = gt.py();
    same_length(gt, pred, "frame")?;
    let ids = IdReader::either();
    (gt.iter().zip(pred.iter()).enumerate())
        .map(|(i, (gt, pred))| {
            let gt = gt_item(&gt, Reads::Tracks)
                .map_err(|e| with_context(py, format_args!("gt[{i}]"), e))?;
            let (pred, _) = pred_item(&pred, Reads::Tracks, &ids)
                .map_err(|e| with_context(py, format_args!("pred[{i}]"), e))?;
            Ok((gt.rows, pred))
        })
        .collect()
}

/// The two lists of `DetectionEval.update` as one item per image.
fn items(
    gt: &Bound<'_, PyList>,
    pred: &Bound<'_, PyList>,
    geometry: IouType,
) -> PyResult<Vec<Item>> {
    let py = gt.py();
    let reads = Reads::Detection(geometry);
    same_length(gt, pred, "image")?;
    (gt.iter().zip(pred.iter()).enumerate())
        .map(|(i, (gt, pred))| {
            let gt =
                gt_item(&gt, reads).map_err(|e| with_context(py, format_args!("gt[{i}]"), e))?;
            let ids = IdReader::either();
            let (pred, pred_id) = pred_item(&pred, reads, &ids)
                .map_err(|e| with_context(py, format_args!("pred[{i}]"), e))?;
            let mut names = gt.names;
            names.join(&ids.into_names()).map_err(to_pyerr)?;
            Ok(Item {
                gt: gt.rows,
                pred,
                image: gt.image,
                gt_id: gt.id,
                pred_id,
                lists: gt.lists,
                names,
            })
        })
        .collect()
}

#[doc = "Detection evaluation: AP and AR for boxes, masks, keypoints, or oriented
boxes, by the COCO, LVIS, or Open Images protocol.

Feed it with ``update(gt, pred)``, once with a whole dataset or once per
batch, and read the result with ``compute()``, a ``Report``. Each update
is matched as it arrives and only the matches are kept, so the numbers are the
same however the data was batched, and the same as ``COCOeval``'s.

``f_scores()``, ``calibration()``, ``slice_by()``, and
``detection.compare()`` read the matches, so they work after any update.
``confusion_matrix()``, ``tide_errors()``, and ``image_diagnostics()`` read
the boxes and masks: they work after one update of a whole ``Dataset``, which
the evaluator holds on to, and after a loop with ``keep_inputs=True``.

Parameters
----------
geometry : str
    What is matched: ``\"box\"``, ``\"mask\"``, ``\"keypoints\"``, or
    ``\"obb\"``.
protocol : str, default \"coco\"
    ``\"coco\"``, ``\"lvis\"``, or ``\"openimages\"``. Open Images evaluates
    boxes only, at an IoU of 0.5, and counts a ground-truth box for every
    class above its own.
classes : Classes, list of dict, or None, default None
    The classes: a dataset's ``classes``, or category records. ``None``
    takes them from the first ``Dataset`` or ``Image`` passed to ``update``;
    pass them for a loop whose batches may not show every class. With no
    classes anywhere, they are the labels seen, named by id. A label
    outside a fixed list raises ``KeyError``. Open Images reads which class
    is above which from here: each class's supercategory, and the parents
    added with ``Classes.with_oid_hierarchy`` or ``Classes.with_parents``.
iou_thrs : list of float or None, default None
    IoU thresholds. Default: the protocol's, ``0.50:0.05:0.95``, or
    ``[0.5]`` for Open Images.
rec_thrs : list of float or None, default None
    Recall thresholds AP averages precision over. Default: the protocol's
    101 points, ``0.00:0.01:1.00``.
max_dets : list of int or None, default None
    Detections kept per image. Default: ``[1, 10, 100]`` for COCO, ``[300]``
    for LVIS, ``[100]`` for Open Images.
area_ranges : dict or None, default None
    Area range name to ``(low, high)``. Default: ``all``, ``small``,
    ``medium``, and ``large``, or ``all`` alone for Open Images.
kpt_oks_sigmas : list of float or None, default None
    How far off each keypoint may be, one positive number per keypoint in
    order, for a keypoint run. Default: those of COCO's 17 body keypoints.
    Another skeleton needs its own.
expand_dt : bool, default False
    Under Open Images, count a prediction for every class above its own too.
use_cats : bool, default True
    Match within each category. ``False`` pools every category.
keep_inputs : bool, default False
    Keep every update's ground truth and predictions, for the analyses that
    read boxes and masks. They stay in memory, and in a pickle of the
    evaluator. One update of a whole ``Dataset`` does not need it.

Example
-------
::

    from hotcoco import Dataset, Predictions, detection

    ev = detection.DetectionEval(\"box\")
    ev.update(Dataset.load(\"instances_val2017.json\"), Predictions.load(\"detections.json\"))
    report = ev.compute()
    print(report)
    report.metrics[\"AP\"]

In a validation loop, ``update`` takes the batch as two lists, one item per
image::

    ev = detection.DetectionEval(\"box\")
    for images, targets in loader:
        ev.update(targets, model(images))
    report = ev.compute()
"]
#[pyclass(name = "DetectionEval", module = "hotcoco.detection")]
pub(crate) struct PyDetectionEval {
    pub(crate) inner: DetectionEval,
}

#[pymethods]
impl PyDetectionEval {
    #[new]
    #[pyo3(
        signature = (
            geometry, *, protocol="coco", classes=None, use_cats=true, keep_inputs=false, **kwargs
        ),
        text_signature = "(geometry, *, protocol='coco', classes=None, iou_thrs=None, \
                          rec_thrs=None, max_dets=None, area_ranges=None, \
                          kpt_oks_sigmas=None, expand_dt=False, use_cats=True, \
                          keep_inputs=False)"
    )]
    fn new(
        geometry: &str,
        protocol: &str,
        classes: Option<&Bound<'_, PyAny>>,
        use_cats: bool,
        keep_inputs: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let options = [
            "iou_thrs",
            "rec_thrs",
            "max_dets",
            "area_ranges",
            "kpt_oks_sigmas",
            "expand_dt",
        ];
        let options = Keywords::read("DetectionEval", &options, kwargs)?;
        let iou_type = IouType::from_geometry(geometry).map_err(to_pyerr)?;
        let mode = match protocol {
            "coco" => EvalMode::Coco,
            "lvis" => EvalMode::Lvis,
            "openimages" => EvalMode::OpenImages,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "protocol must be \"coco\", \"lvis\", or \"openimages\", got {other:?}"
                )));
            }
        };
        let mut params = mode.default_params(iou_type);
        if let Some(thrs) = options.get("iou_thrs") {
            params.iou_thrs = f64_vec(thrs, "iou_thrs")?;
        }
        if let Some(thrs) = options.get("rec_thrs") {
            params.rec_thrs = f64_vec(thrs, "rec_thrs")?;
        }
        if let Some(caps) = options.get("max_dets") {
            // A cap is read by the one integer rule, so a negative one is a
            // `ValueError` and not the `OverflowError` of a failed cast.
            let named = |e: PyErr| with_context(caps.py(), "max_dets", e);
            params.max_dets = (caps.try_iter().map_err(named)?)
                .map(|cap| extract_int(&cap?))
                .collect::<PyResult<_>>()
                .map_err(named)?;
        }
        if let Some(ranges) = options.get("area_ranges") {
            params.area_ranges = (ranges.cast::<PyDict>()?.iter())
                .map(|(label, range)| {
                    Ok(hotcoco_core::AreaRange {
                        label: label.extract()?,
                        range: range.extract()?,
                    })
                })
                .collect::<PyResult<_>>()?;
        }
        // Only one kind of run reads either of these: given to another, the
        // caller meant that run.
        let unread = |name, run| {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} is read by {run} only"
            )))
        };
        if let Some(sigmas) = options.get("kpt_oks_sigmas") {
            if iou_type != IouType::Keypoints {
                return unread("kpt_oks_sigmas", "geometry=\"keypoints\"");
            }
            params.kpt_oks_sigmas = f64_vec(sigmas, "kpt_oks_sigmas")?;
        }
        if let Some(expand) = options.get("expand_dt") {
            params.expand_dt = expand
                .extract()
                .map_err(|e| with_context(expand.py(), "expand_dt", e))?;
            if params.expand_dt && mode != EvalMode::OpenImages {
                return unread("expand_dt", "protocol=\"openimages\"");
            }
        }
        params.use_cats = use_cats;
        let inner = match classes.map(classes_arg).transpose()? {
            Some(classes) => DetectionEval::with_classes(params, mode, &classes),
            None => DetectionEval::new(params, mode, None),
        };
        let inner = inner.map_err(to_pyerr)?;
        Ok(PyDetectionEval {
            inner: inner.keep_inputs(keep_inputs),
        })
    }

    /// Match ground truth against predictions and keep the matches.
    ///
    /// ``update(gt, pred)`` takes one of two forms.
    ///
    /// A ``Dataset`` and a ``Predictions`` are paired by image id. Every
    /// image of ``gt`` is evaluated, those without annotations included. A
    /// prediction on an image ``gt`` lacks is dropped with a
    /// ``DatasetWarning``. An image seen again replaces its earlier result.
    ///
    /// Two lists of the same length are paired by position, one item per
    /// image, as a validation loop has them. A ground-truth item is an
    /// ``Annotations``, an ``Image``, or a dict; a prediction item is a
    /// ``Predictions`` or a dict. A dict holds arrays, torchvision style:
    /// ``boxes`` as ``[x1, y1, x2, y2]``, ``labels``, ``masks`` of shape
    /// ``(n, H, W)`` for a mask run, ``scores`` for predictions, and
    /// optionally ``iscrowd``, ``area``, and ``group_of`` for ground truth,
    /// and ``image_id``, as a torchvision target has it. Any other key is
    /// ignored. A value is a numpy array or anything ``numpy.asarray``
    /// reads, such as a CPU tensor.
    ///
    /// Items need no image ids: each is then a new image, numbered in the
    /// order given, an item with nothing on it included. An item gives ids
    /// when it is an ``Image``, when either side has an ``image_ids`` column
    /// (even one with no rows), or when a dict has ``image_id``. Those are
    /// then the ids, as with a ``Dataset``: the order of the loop does not
    /// matter, and an image seen again replaces its earlier result. Every
    /// item of every update to one evaluator is in the same form. The LVIS
    /// protocol reads two lists of labels from each image: the classes known
    /// to be absent, and the classes not fully labeled. An ``Image`` carries
    /// them, and a dict gives them as ``absent_labels`` and
    /// ``partial_labels``, both keys, either list empty or not.
    ///
    /// A side with rows needs the column the geometry reads: boxes for a
    /// box run, masks for a mask run. A box is never read as a mask.
    ///
    /// Raises ``KeyError`` for a label outside the fixed classes;
    /// ``ValueError`` for predictions without ``scores``, for a side
    /// without the column its geometry reads, for an object with more or
    /// fewer keypoints than ``kpt_oks_sigmas``, for a ``Predictions`` with
    /// rows and without ``image_ids`` beside a ``Dataset``, for lists of
    /// different lengths, for a dict without ``labels``, and under LVIS for
    /// an item without the two lists, naming the item; ``TypeError`` for a ``Dataset`` beside a
    /// list, and for an item of the wrong kind; and ``RuntimeError`` when
    /// one evaluator is given image ids in some updates and none in others.
    /// The evaluator is then as it was.
    fn update(
        &mut self,
        py: Python<'_>,
        gt: &Bound<'_, PyAny>,
        pred: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if let (Ok(gt), Ok(pred)) = (gt.cast::<PyDataset>(), pred.cast::<PyPredictions>()) {
            let (dataset, gt) = (gt.get().dataset(), gt.get().ground_truth());
            let pred = Arc::clone(&pred.get().inner);
            let inner = &mut self.inner;
            let warnings = py
                .detach(|| {
                    // Predictions can name an image by its place in a video.
                    let pred = match dataset.on_images(&pred)? {
                        Cow::Borrowed(_) => pred.to_engine_shared()?,
                        Cow::Owned(pred) => Arc::new(pred).to_engine_shared()?,
                    };
                    inner.update_columns(&gt, pred)
                })
                .map_err(|e| told([self.inner.id_names()], e))?;
            return warn_on_load(py, &warnings);
        }
        let (Some(gt), Some(pred)) = (record_list(gt), record_list(pred)) else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "update() takes a Dataset and a Predictions, or two lists with one item per \
                 image, got {} and {}",
                type_name(gt),
                type_name(pred)
            )));
        };
        // Every array is read here, with the GIL held; core gets its own copies.
        let items = items(&gt, &pred, self.inner.params().iou_type)?;
        let classes: Option<&Classes> = (items.iter())
            .find_map(|item| item.image.as_ref())
            .map(|(dataset, _)| dataset.classes());
        let updates: Vec<ImageUpdate<'_>> = (items.iter())
            .map(|item| {
                let mut update = ImageUpdate::new(&item.gt, &item.pred).id_names(&item.names);
                let image =
                    (item.image.as_ref()).and_then(|(dataset, at)| dataset.images().get(*at));
                if let Some(image) = image {
                    update = update.image(image);
                }
                if let Some(id) = item.gt_id {
                    update = update.image_id(id);
                }
                if let Some((absent, partial)) = &item.lists {
                    update = update.lists(absent, partial);
                }
                if let Some(id) = item.pred_id {
                    update = update.pred_image_id(id);
                }
                update
            })
            .collect();
        let inner = &mut self.inner;
        let warnings = py
            .detach(|| inner.update_images(&updates, classes))
            .map_err(|e| told([self.inner.id_names()], e))?;
        warn_on_load(py, &warnings)
    }

    /// Fold ``other``'s updates into this evaluator, as if they had been made
    /// here: one rank of a sharded run merging the others.
    ///
    /// When the images carry ids, an image in both keeps ``other``'s result.
    /// When both evaluators numbered their images by position, ``other``'s
    /// are numbered after this one's and every image is kept, so the ranks
    /// must have been fed different images.
    ///
    /// Raises ``ValueError`` when the two differ in configuration,
    /// ``keep_inputs`` included, or categories, and ``RuntimeError`` when the images of one carry ids and
    /// the other numbered its own by position: pass ``image_ids`` when
    /// evaluating across processes. This evaluator is then as it was.
    fn merge(slf: &Bound<'_, Self>, other: &Bound<'_, PyDetectionEval>) -> PyResult<()> {
        if slf.is(other) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "an evaluator cannot merge with itself; merge takes the other shards",
            ));
        }
        let theirs = other.borrow().inner.clone();
        slf.borrow_mut().inner.merge(theirs).map_err(to_pyerr)
    }

    /// The ``Report`` of every update so far. The evaluator takes further
    /// updates after.
    ///
    /// Raises ``RuntimeError`` before the first update.
    fn compute(&self, py: Python<'_>) -> PyResult<PyReport> {
        let inner = &self.inner;
        let report = py.detach(|| inner.compute()).map_err(to_pyerr)?;
        PyReport::computed(py, &report)
    }

    #[doc = "F-beta scores: the best F-beta over the confidence thresholds,
averaged over the classes.

Works after any update.

Parameters
----------
beta : float, default 1.0
    Below 1 weights precision more, above 1 recall.

Returns
-------
dict[str, float or None]
    ``{\"F1\": ..., \"F1_50\": ..., \"F1_75\": ...}``, with the ``beta`` in the
    key for another one, such as ``F0.5_50``. ``None`` for a score that was
    not computed, such as one at an IoU threshold not in ``iou_thrs``.

Raises ``ValueError`` for a ``beta`` that is not a positive number, and
``RuntimeError`` before the first update."]
    #[pyo3(signature = (beta=1.0))]
    fn f_scores<'py>(&self, py: Python<'py>, beta: f64) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let scores = py.detach(|| inner.f_scores(beta)).map_err(to_pyerr)?;
        map_to_dict(py, scores)
    }

    #[doc = "How well the scores predict whether a detection is right.

Works after any update.

Parameters
----------
n_bins : int, default 10
    Confidence bins, of equal width.
iou_threshold : float, default 0.5
    What makes a detection right. One of the evaluator's ``iou_thrs``.

Returns
-------
dict
    ``ece`` and ``mce``, the mean and the largest gap between confidence and
    accuracy; ``bins``, a list of dicts with ``bin_lower``, ``bin_upper``,
    ``avg_confidence``, ``avg_accuracy``, and ``count``; ``per_category``,
    class name to ECE; and ``iou_threshold``, ``n_bins``, and
    ``num_detections``.

Raises ``ValueError`` for an ``iou_threshold`` that was not evaluated or an
``n_bins`` of 0, and ``RuntimeError`` before the first update."]
    #[pyo3(signature = (n_bins=10, iou_threshold=0.5))]
    fn calibration<'py>(
        &self,
        py: Python<'py>,
        n_bins: usize,
        iou_threshold: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let result = py
            .detach(|| inner.calibration(n_bins, iou_threshold))
            .map_err(to_pyerr)?;
        analyses::calibration(py, &result, |id| inner.category_name(id))
    }

    #[doc = "A ``Report`` per slice of the images: by weather, camera, or site.

Works after any update. Each report is what ``compute()`` returns for an
evaluator given only the slice's images. Slices may share images and leave
some out.

Parameters
----------
slices : dict of str to list of int or str
    The image ids of each slice, by its name. In a loop that gave no ids, an
    image is numbered from 1 in the order it was given.

Returns
-------
dict[str, Report]
    In the order of ``slices``.

Raises ``KeyError`` for an image no update held, naming the slice, and
``RuntimeError`` before the first update.

Example
-------
::

    reports = ev.slice_by({\"day\": day_ids, \"night\": night_ids})
    print(reports[\"night\"].metrics[\"AP\"])
"]
    fn slice_by<'py>(
        &self,
        py: Python<'py>,
        slices: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let given = slices.cast::<PyMapping>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "slices must be a dict of a name to its image ids, got {}",
                type_name(slices)
            ))
        })?;
        let image_ids = IdReader::either();
        let slices = (given.items()?.iter())
            .map(|item| {
                let (name, ids): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
                let name: String = name.extract().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "a slice is named by a str, got {}",
                        type_name(&name)
                    ))
                })?;
                let ids = ids_arg(&ids, &format!("slice {name:?}"), false, &image_ids)?;
                Ok((name, ids))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inner = &self.inner;
        let reports = py.detach(|| inner.slice_by(&slices)).map_err(|e| match e {
            // The one thing wrong a slice can hold here: an image that is
            // not known, which is a `KeyError` as an unknown class is.
            Error::InvalidInput(why) => {
                pyo3::exceptions::PyKeyError::new_err(image_ids.names().tell(why))
            }
            other => to_pyerr(other),
        })?;
        let dict = PyDict::new(py);
        // The deviations are the configuration's, so every slice has the
        // same ones: warned of once.
        for (at, (name, report)) in reports.iter().enumerate() {
            let report = if at == 0 {
                PyReport::computed(py, report)?
            } else {
                PyReport::from_report(py, report)?
            };
            dict.set_item(name, Py::new(py, report)?)?;
        }
        Ok(dict)
    }

    #[doc = "Which classes are taken for which.

Every detection of an image is matched against every ground truth on it,
whatever their classes. Call it any time after one update of a whole
``Dataset``, or with ``keep_inputs=True``.

Parameters
----------
iou_thr : float, default 0.5
    IoU a detection needs to match.
max_det : int or None, default None
    Detections per image, highest scores first. Default: the largest of the
    evaluator's ``max_dets``.
min_score : float or None, default None
    Leave out detections scored below this, before ``max_det`` counts.

Returns
-------
dict
    ``matrix``, a ``uint64`` array of shape ``(K + 1, K + 1)`` with ground
    truth in rows and predictions in columns, where the last row holds false
    positives and the last column misses; ``normalized``, each row divided by
    its sum; ``cat_ids`` and ``cat_names`` of the first ``K`` rows and
    columns; ``num_cats``; and ``iou_thr``.

Raises ``RuntimeError`` before the first update, and when the evaluator did
not keep what its updates were given."]
    #[pyo3(signature = (iou_thr=0.5, max_det=None, min_score=None))]
    fn confusion_matrix<'py>(
        &self,
        py: Python<'py>,
        iou_thr: f64,
        max_det: Option<usize>,
        min_score: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let matrix = py
            .detach(|| inner.confusion_matrix(iou_thr, max_det, min_score))
            .map_err(to_pyerr)?;
        analyses::confusion(py, matrix, inner.id_names())
    }

    #[doc = "Where the lost AP goes, by kind of error (TIDE).

Call it any time after one update of a whole ``Dataset``, or with
``keep_inputs=True``.

Parameters
----------
pos_thr : float, default 0.5
    IoU a detection needs to match.
bg_thr : float, default 0.1
    IoU below which a detection is on background.

Returns
-------
dict
    ``delta_ap``, the AP gained by fixing each kind of error: ``Cls``,
    ``Loc``, ``Both``, ``Dupe``, ``Bkg``, ``Miss``, and the overall ``FP``
    and ``FN``; ``counts`` of the first six; ``ap_base``, the AP at
    ``pos_thr``; ``pos_thr``; and ``bg_thr``.

Raises ``ValueError`` with ``use_cats=False``, and ``RuntimeError`` before
the first update and when the evaluator did not keep what its updates were
given."]
    #[pyo3(signature = (pos_thr=0.5, bg_thr=0.1))]
    fn tide_errors<'py>(
        &self,
        py: Python<'py>,
        pos_thr: f64,
        bg_thr: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let errors = py
            .detach(|| inner.tide_errors(pos_thr, bg_thr))
            .map_err(to_pyerr)?;
        analyses::tide(py, &errors)
    }

    #[doc = "What became of each object and detection, a score per image, and likely
label errors.

Call it any time after one update of a whole ``Dataset``, or with
``keep_inputs=True``.

Parameters
----------
iou_thr : float, default 0.5
    IoU a detection needs to match: the nearest of the evaluator's
    ``iou_thrs``.
score_thr : float, default 0.5
    Score a detection needs to be evidence of a label error.

Returns
-------
dict
    ``dt_status``, detection id to ``\"tp\"`` or ``\"fp\"``; ``gt_status``,
    annotation id to ``\"matched\"`` or ``\"fn\"``; ``dt_match`` and
    ``gt_match``, each id to the other's; ``img_summary``, image id to a
    dict of ``tp``, ``fp``, ``fn``, ``f1``, ``ap``, and ``error_profile``;
    ``label_errors``, a list of dicts, highest score first; ``iou_thr``; and
    ``score_thr``.

    A detection's id is its row number over every update, from 1. An
    annotation's is its ``Dataset``'s, or its row number too when the ground
    truth was given image by image or two datasets share an id.

Raises ``RuntimeError`` before the first update, and when the evaluator did
not keep what its updates were given."]
    #[pyo3(signature = (iou_thr=0.5, score_thr=0.5))]
    fn image_diagnostics<'py>(
        &self,
        py: Python<'py>,
        iou_thr: f64,
        score_thr: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let found = py
            .detach(|| inner.image_diagnostics(iou_thr, score_thr))
            .map_err(to_pyerr)?;
        analyses::diagnostics(py, &found, score_thr, inner.id_names(), |id| {
            inner.category_name(id)
        })
    }

    /// What is matched: ``\"box\"``, ``\"mask\"``, ``\"keypoints\"``, or
    /// ``\"obb\"``.
    #[getter]
    fn geometry(&self) -> &'static str {
        self.inner.params().iou_type.geometry()
    }

    /// ``\"coco\"`` or ``\"lvis\"``.
    #[getter]
    fn protocol(&self) -> &'static str {
        match self.inner.eval_mode() {
            EvalMode::Coco => "coco",
            EvalMode::Lvis => "lvis",
            EvalMode::OpenImages => "openimages",
        }
    }

    /// The classes, as a ``Classes``, once known: given at construction, read
    /// off the first update's dataset, or the labels seen so far. ``None``
    /// before then. Under Open Images they have the parents the run reads,
    /// and a report also scores the groups above them.
    #[getter]
    fn classes(&self) -> PyResult<Option<PyClasses>> {
        let classes = self.inner.classes().map_err(to_pyerr)?;
        Ok(classes.map(|classes| PyClasses {
            inner: Arc::new(classes),
        }))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let bytes = PyBytes::new(py, &slf.borrow().inner.to_bytes());
        let restore = slf.get_type().getattr("_from_bytes")?;
        (restore, (bytes,)).into_pyobject(py).map(Bound::into_any)
    }

    /// Restore a pickled evaluator.
    #[staticmethod]
    fn _from_bytes(data: &[u8]) -> PyResult<Self> {
        DetectionEval::from_bytes(data)
            .map(|inner| PyDetectionEval { inner })
            .map_err(to_pyerr)
    }
}
