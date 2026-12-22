//! Python binding for `detection.DetectionEval`, the native detection
//! evaluator.
//!
//! It reads the data model of `data.rs`: a `Dataset` and `Predictions` are
//! converted at the door to what the core evaluator reads, and so is a
//! training loop's batch, one item per image.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use hotcoco_core::data::{Annotations, Classes, Dataset, ObjectColumns, Predictions};
use hotcoco_core::detection::ImageUpdate;
use hotcoco_core::{BoxFormat, Category, DetectionEval, EvalMode, IouType};

use crate::convert::{
    as_array, boxes_arg, dict_list, extract_int, f64_vec, flag_vec, keypoints_arg, py_to_category,
    record_list, type_name, with_context,
};
use crate::data::{
    Keywords, PyAnnotations, PyClasses, PyDataset, PyImage, PyMasks, PyPredictions, labels_arg,
    masks_arg,
};
use crate::report::PyReport;
use crate::{to_pyerr, warn_on_load};

/// The `classes=` argument: a `Classes`, or a list of category records.
fn classes_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Category>> {
    if let Ok(classes) = obj.cast::<PyClasses>() {
        return Ok(classes.get().inner.to_categories());
    }
    let list = record_list(obj).ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "classes must be a Classes or a list of dicts, got {}",
            type_name(obj)
        ))
    })?;
    dict_list(&list, "classes", py_to_category)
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
}

/// The ground truth of one item, as `gt_item` reads it.
struct GtItem {
    rows: Arc<Annotations>,
    image: Option<ImageOf>,
    /// A dict's `image_id`.
    id: Option<u64>,
    /// A dict's `absent_labels` and `partial_labels`.
    lists: Option<(Vec<u64>, Vec<u64>)>,
}

/// The two lists the LVIS protocol reads, from a dict that carries them:
/// `absent_labels` and `partial_labels`, each a list of labels, empty or
/// not. `None` when the dict has neither key; a dict with one names the
/// other.
fn dict_lists(dict: &Bound<'_, PyDict>) -> PyResult<Option<(Vec<u64>, Vec<u64>)>> {
    let get = |key: &str| -> PyResult<Option<Vec<u64>>> {
        (dict.get_item(key)?.filter(|value| !value.is_none()))
            .map(|value| labels_arg(&as_array(&value, key)?, key))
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
/// int, or an array or tensor of one element. `None` without the key.
fn dict_image_id(dict: &Bound<'_, PyDict>) -> PyResult<Option<u64>> {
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
    extract_int(&one)
        .map(Some)
        .map_err(|e| crate::convert::field_error(py, "image_id", e))
}

/// The columns of a dict item, torchvision style: `boxes` (xyxy), `labels`,
/// and what `geometry` or the side asks for. Any other key is ignored. A
/// value is an array, or anything `numpy.asarray` reads.
///
/// Only `labels` is required here. Which geometry a run reads, and that
/// predictions need scores, are core's rules (`DetectionEval::update_images`),
/// checked there for a dict as for the types.
fn dict_columns(
    dict: &Bound<'_, PyDict>,
    geometry: IouType,
    prediction: bool,
) -> PyResult<ObjectColumns> {
    let raw = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(dict.get_item(key)?.filter(|value| !value.is_none()))
    };
    let get = |key: &str| raw(key)?.map(|value| as_array(&value, key)).transpose();
    // A key that is another spelling of one read here would be ignored
    // with the rest, and the run would go on without the column.
    for (given, read) in MISSPELLED_KEYS {
        if dict.contains(given)? {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "key '{given}' is not read from a dict item, which spells it '{read}'"
            )));
        }
    }
    let labels = get("labels")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("missing key 'labels', which every run reads")
    })?;
    let mut columns = ObjectColumns::new(labels_arg(&labels, "labels")?);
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
    if prediction {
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
    }
    Ok(columns)
}

/// Keys a dict item does not read, each beside the torchvision key that
/// holds the same column: the names of the types' own columns, and of a COCO
/// record's fields.
const MISSPELLED_KEYS: [(&str, &str); 10] = [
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
fn gt_item(obj: &Bound<'_, PyAny>, geometry: IouType) -> PyResult<GtItem> {
    let item = |rows, image| GtItem {
        rows,
        image,
        id: None,
        lists: None,
    };
    if let Ok(annotations) = obj.cast::<PyAnnotations>() {
        return Ok(item(Arc::clone(&annotations.get().inner), None));
    }
    if let Ok(image) = obj.cast::<PyImage>() {
        let image = image.get();
        let rows = image.dataset.annotations_of(image.at);
        let of = (Arc::clone(&image.dataset), image.at);
        return Ok(item(Arc::new(rows), Some(of)));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let columns = dict_columns(dict, geometry, false)?;
        let annotations = Annotations::from_columns(columns).map_err(to_pyerr)?;
        return Ok(GtItem {
            rows: Arc::new(annotations),
            image: None,
            id: dict_image_id(dict)?,
            lists: dict_lists(dict)?,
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

/// Item `i` of the prediction list: a `Predictions` or a dict, and a dict's
/// `image_id`.
fn pred_item(
    obj: &Bound<'_, PyAny>,
    geometry: IouType,
) -> PyResult<(Arc<Predictions>, Option<u64>)> {
    if let Ok(predictions) = obj.cast::<PyPredictions>() {
        return Ok((Arc::clone(&predictions.get().inner), None));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let columns = dict_columns(dict, geometry, true)?;
        let predictions = Predictions::from_columns(columns).map_err(to_pyerr)?;
        return Ok((Arc::new(predictions), dict_image_id(dict)?));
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

/// The two lists of `update` as one item per image.
fn items(
    gt: &Bound<'_, PyList>,
    pred: &Bound<'_, PyList>,
    geometry: IouType,
) -> PyResult<Vec<Item>> {
    let py = gt.py();
    if gt.len() != pred.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "gt has {} items and pred has {}: the lists match by position, one item per image",
            gt.len(),
            pred.len()
        )));
    }
    (gt.iter().zip(pred.iter()).enumerate())
        .map(|(i, (gt, pred))| {
            let gt =
                gt_item(&gt, geometry).map_err(|e| with_context(py, format_args!("gt[{i}]"), e))?;
            let (pred, pred_id) = pred_item(&pred, geometry)
                .map_err(|e| with_context(py, format_args!("pred[{i}]"), e))?;
            Ok(Item {
                gt: gt.rows,
                pred,
                image: gt.image,
                gt_id: gt.id,
                pred_id,
                lists: gt.lists,
            })
        })
        .collect()
}

#[doc = "Detection evaluation: AP and AR for boxes, masks, keypoints, or oriented
boxes, by the COCO or LVIS protocol.

Feed it with ``update(gt, pred)``, once with a whole dataset or once per
batch, and read the result with ``compute()``, a ``Report``. Each update
is matched as it arrives and only the matches are kept, so the numbers are the
same however the data was batched, and the same as ``COCOeval``'s.

Parameters
----------
geometry : str
    What is matched: ``\"box\"``, ``\"mask\"``, ``\"keypoints\"``, or
    ``\"obb\"``.
protocol : str, default \"coco\"
    ``\"coco\"`` or ``\"lvis\"``. Open Images is not supported yet.
classes : Classes, list of dict, or None, default None
    The classes: a dataset's ``classes``, or category records. ``None``
    takes them from the first ``Dataset`` or ``Image`` passed to ``update``;
    pass them for a loop whose batches may not show every class. With no
    classes anywhere, they are the labels seen, named by id. A label
    outside a fixed list raises ``KeyError``.
iou_thrs : list of float or None, default None
    IoU thresholds. Default: the protocol's, ``0.50:0.05:0.95``.
rec_thrs : list of float or None, default None
    Recall thresholds AP averages precision over. Default: the protocol's
    101 points, ``0.00:0.01:1.00``.
max_dets : list of int or None, default None
    Detections kept per image. Default: ``[1, 10, 100]`` for COCO, ``[300]``
    for LVIS.
area_ranges : dict or None, default None
    Area range name to ``(low, high)``. Default: ``all``, ``small``,
    ``medium``, and ``large``.
use_cats : bool, default True
    Match within each category. ``False`` pools every category.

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
    inner: DetectionEval,
}

#[pymethods]
impl PyDetectionEval {
    #[new]
    #[pyo3(
        signature = (geometry, *, protocol="coco", classes=None, use_cats=true, **kwargs),
        text_signature = "(geometry, *, protocol='coco', classes=None, iou_thrs=None, \
                          rec_thrs=None, max_dets=None, area_ranges=None, use_cats=True)"
    )]
    fn new(
        geometry: &str,
        protocol: &str,
        classes: Option<&Bound<'_, PyAny>>,
        use_cats: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let axes = ["iou_thrs", "rec_thrs", "max_dets", "area_ranges"];
        let axes = Keywords::read("DetectionEval", &axes, kwargs)?;
        let iou_type = IouType::from_geometry(geometry).map_err(to_pyerr)?;
        let mode = match protocol {
            "coco" => EvalMode::Coco,
            "lvis" => EvalMode::Lvis,
            "openimages" => EvalMode::OpenImages,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "protocol must be \"coco\" or \"lvis\", got {other:?}"
                )));
            }
        };
        let mut params = mode.default_params(iou_type);
        if let Some(thrs) = axes.get("iou_thrs") {
            params.iou_thrs = f64_vec(thrs, "iou_thrs")?;
        }
        if let Some(thrs) = axes.get("rec_thrs") {
            params.rec_thrs = f64_vec(thrs, "rec_thrs")?;
        }
        if let Some(caps) = axes.get("max_dets") {
            // A cap is read by the one integer rule, so a negative one is a
            // `ValueError` and not the `OverflowError` of a failed cast.
            let named = |e: PyErr| with_context(caps.py(), "max_dets", e);
            params.max_dets = (caps.try_iter().map_err(named)?)
                .map(|cap| extract_int(&cap?))
                .collect::<PyResult<_>>()
                .map_err(named)?;
        }
        if let Some(ranges) = axes.get("area_ranges") {
            params.area_ranges = (ranges.cast::<PyDict>()?.iter())
                .map(|(label, range)| {
                    Ok(hotcoco_core::AreaRange {
                        label: label.extract()?,
                        range: range.extract()?,
                    })
                })
                .collect::<PyResult<_>>()?;
        }
        params.use_cats = use_cats;
        let categories = classes.map(classes_arg).transpose()?;
        let inner = DetectionEval::new(params, mode, categories).map_err(to_pyerr)?;
        Ok(PyDetectionEval { inner })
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
    /// optionally ``iscrowd`` and ``area`` for ground truth, and
    /// ``image_id``, as a torchvision target has it. Any other key is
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
    /// without the column its geometry reads, for a ``Predictions`` with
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
            let gt = gt.get().ground_truth();
            let pred = Arc::clone(&pred.get().inner);
            let inner = &mut self.inner;
            let warnings = py
                .detach(|| inner.update_columns(&gt, pred.to_engine_shared()?))
                .map_err(to_pyerr)?;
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
                let mut update = ImageUpdate::new(&item.gt, &item.pred);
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
            .map_err(to_pyerr)?;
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
    /// Raises ``ValueError`` when the two differ in configuration or
    /// categories, and ``RuntimeError`` when the images of one carry ids and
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
    /// before then.
    #[getter]
    fn classes(&self) -> PyResult<Option<PyClasses>> {
        self.inner
            .categories()
            .map(|cats| PyClasses::of(cats.to_vec()))
            .transpose()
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
