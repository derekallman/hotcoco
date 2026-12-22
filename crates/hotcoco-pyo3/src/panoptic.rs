//! Python bindings for `hotcoco::panoptic` — PQ, SQ, RQ.
//!
//! `PanopticEval` is the driver object: shaped like `COCOeval` over two whole
//! datasets, and like `DetectionEval` in a loop, which gives it each image's
//! label maps. `pq_compute` is the one-call form with panopticapi's signature
//! and return value, for code that imports
//! `from panopticapi.evaluation import pq_compute`.

use std::path::PathBuf;

use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use hotcoco_core::panoptic::{
    ImageUpdate, METRIC_NAMES, PanopticDataset, PanopticEval, PanopticResult, SegmentInfo,
};

use crate::convert::{
    LabelArray, as_array, label_array, numeric_array, py_to_dataset, py_to_panoptic_dataset,
    py_to_segment_with, record_list, set_segment_matches, type_name, with_context,
};
use crate::ids::{IdReader, id_py, told};
use crate::native::{classes_arg, dict_image_id};
use crate::old_names::goes;
use crate::primitives::segments_with;
use crate::report::PyReport;
use crate::{
    PyCOCO, ReferenceDeviationWarning, print_lines, provenance_str, serde_to_py, to_pyerr, warn,
};

/// Whether a dict is COCO panoptic JSON — its annotations carry
/// `segments_info` — rather than a detection-style dataset.
fn is_panoptic_shaped(dict: &Bound<'_, PyDict>) -> PyResult<bool> {
    let Some(anns) = dict.get_item("annotations")? else {
        return Ok(false);
    };
    let Some(anns) = record_list(&anns) else {
        return Ok(false);
    };
    // No annotation to tell by. Panoptic, as the same content is from a file:
    // either reading has no segments, and only this one takes a folder.
    if anns.is_empty() {
        return Ok(true);
    }
    let first = anns.get_item(0)?;
    let Ok(first) = first.cast::<PyDict>() else {
        return Ok(false);
    };
    first.contains("segments_info")
}

/// Build one side's dataset from whatever Python handed over.
fn dataset_arg(
    obj: &Bound<'_, PyAny>,
    folder: Option<PathBuf>,
    name: &str,
) -> PyResult<PanopticDataset> {
    let masks_carry_no_folder = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{name}_folder applies to COCO panoptic JSON; a detection-style dataset carries its masks"
        ))
    };
    let dataset = if let Ok(coco) = obj.cast::<PyCOCO>() {
        if folder.is_some() {
            return Err(masks_carry_no_folder());
        }
        PanopticDataset::from_dataset(&PyCOCO::synced(coco)?.dataset)
    } else if let Ok(dict) = obj.cast::<PyDict>() {
        if is_panoptic_shaped(dict)? {
            // A dict has no path to derive the folder from; without one its
            // segments must carry masks, and the run says so if they do not.
            py_to_panoptic_dataset(dict).map_err(|e| with_context(obj.py(), name, e))?
        } else {
            if folder.is_some() {
                return Err(masks_carry_no_folder());
            }
            PanopticDataset::from_dataset(&py_to_dataset(dict)?)
        }
    } else if let Ok(path) = obj.extract::<PathBuf>() {
        PanopticDataset::from_file(&path).map_err(to_pyerr)?
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} must be a panoptic JSON path (str or os.PathLike), a COCO dataset, or a dict, got {}",
            type_name(obj)
        )));
    };
    Ok(match folder {
        Some(folder) => dataset.with_folder(folder),
        None => dataset,
    })
}

/// One side of one image given to `update`.
struct Side<'py> {
    map: LabelArray<'py>,
    segments: Vec<SegmentInfo>,
    /// The `image_id` of a dict.
    id: Option<u64>,
}

/// A `segments_info` entry as a model or a file writes it: the category is
/// `category_id`, or `label_id` in what Hugging Face models return.
fn model_segment(dict: &Bound<'_, PyDict>, classes: &IdReader) -> PyResult<SegmentInfo> {
    match dict.get_item("label_id")? {
        Some(label) if !dict.contains("category_id")? => {
            let dict = dict.copy()?;
            dict.set_item("category_id", label)?;
            py_to_segment_with(&dict, classes)
        }
        _ => py_to_segment_with(dict, classes),
    }
}

/// A map of segment ids of shape `(H, W)`.
fn segment_map<'py>(obj: &Bound<'py, PyAny>) -> PyResult<LabelArray<'py>> {
    let array = as_array(obj, "segmentation")?;
    // Hugging Face models return a float map of -1 for an image where they
    // find nothing: void everywhere. No other float map is read.
    let nothing = (array.cast::<numpy::PyUntypedArray>()).is_ok_and(|a| a.dtype().kind() == b'f')
        && numeric_array::<numpy::IxDyn>(&array, "segmentation")?
            .is_some_and(|a| a.as_array().iter().all(|&v| v == 0.0 || v == -1.0));
    let map = if nothing {
        let zeros = array.py().import("numpy")?.getattr("zeros")?;
        label_array(
            &zeros.call1((array.getattr("shape")?, "uint8"))?,
            "segmentation",
        )?
    } else {
        label_array(&array, "segmentation")?
    };
    match map.shape() {
        [_, _] => Ok(map),
        shape => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "segmentation must be one (H, W) map of segment ids, got shape {shape:?}. The colors \
             of a COCO panoptic PNG become ids with R + 256 * G + 65536 * B"
        ))),
    }
}

/// One side of one image: a dict with `segmentation` and `segments_info`, or
/// the pair of them, as Detectron2 returns it, alone or under `panoptic_seg`.
/// `ids` reads the image's id and the segments' categories.
fn image_side<'py>(obj: &Bound<'py, PyAny>, ids: &IdReader) -> PyResult<Side<'py>> {
    let value = |dict: &Bound<'py, PyDict>, key: &str| {
        dict.get_item(key)?.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "missing key '{key}': an image is a dict with 'segmentation' and 'segments_info'"
            ))
        })
    };
    let pair = |obj: &Bound<'py, PyAny>| {
        let pair = record_list(obj).filter(|pair| pair.len() == 2)?;
        Some((pair.get_item(0).ok()?, pair.get_item(1).ok()?))
    };
    let (map, segments, id) = if let Ok(dict) = obj.cast::<PyDict>() {
        let id = dict_image_id(dict, ids)?;
        match dict.get_item("panoptic_seg")?.as_ref().and_then(pair) {
            Some((map, segments)) => (map, segments, id),
            None => (
                value(dict, "segmentation")?,
                value(dict, "segments_info")?,
                id,
            ),
        }
    } else if let Some((map, segments)) = pair(obj) {
        (map, segments, None)
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a dict with 'segmentation' and 'segments_info', or the pair of them, got \
             {}. One image goes in a list of one",
            type_name(obj)
        )));
    };
    if segments.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "segments_info is None: give a list with each segment's id and category_id",
        ));
    }
    Ok(Side {
        map: segment_map(&map)?,
        segments: segments_with(&segments, "segments_info", |s| model_segment(s, ids))?,
        id,
    })
}

/// The items of one list given to `update`, named `name`.
fn image_sides<'py>(
    list: &Bound<'py, PyList>,
    name: &str,
    ids: &IdReader,
) -> PyResult<Vec<Side<'py>>> {
    (list.iter().enumerate())
        .map(|(i, item)| {
            let context = format_args!("{name}[{i}]");
            image_side(&item, ids).map_err(|e| with_context(list.py(), context, e))
        })
        .collect()
}

#[doc = "Panoptic quality evaluation: PQ, SQ, and RQ against panopticapi.

It compares two whole datasets, ``PanopticEval(gt, pred)``, or in a loop the
images given to ``update``, ``PanopticEval(classes=...)``. The numbers are the
same for the same pixels.

Parameters
----------
gt : str, os.PathLike, COCO, or dict
    Ground truth. A path to a COCO panoptic JSON whose PNG files sit in
    ``gt_folder`` (default: the path without ``.json``, panopticapi's
    convention); or a ``COCO`` dataset whose annotations carry masks, one
    annotation per segment, which needs no PNG files; or a dict of either
    shape.
pred : same as ``gt``
    Predictions. Its ``categories`` are ignored; the ground truth's are
    scored, as in panopticapi.
classes : Classes or list of dict
    The classes, for a loop: a ``Classes``, or category records with ``id``,
    ``name``, and ``isthing``, as the ``categories`` of a COCO panoptic JSON.
    Given alone, without ``gt`` and ``pred``.
gt_folder, pred_folder : str or os.PathLike, optional
    Where the PNG files are, for the JSON form.

Example
-------
::

    from hotcoco import panoptic

    ev = panoptic.PanopticEval(\"panoptic_val2017.json\", \"predictions.json\")
    ev.run()                 # prints the panopticapi table
    ev.results()[\"All\"][\"pq\"]
    ev.report()              # the EvalReport dict every family shares

Without PNG files, from detection-style datasets with RLE or polygon masks::

    gt = COCO(\"instances.json\")
    ev = panoptic.PanopticEval(gt, gt.load_res(\"segments.json\"))

In a validation loop, one image or one batch at a time::

    ev = panoptic.PanopticEval(classes=json.load(open(\"panoptic_val2017.json\"))[\"categories\"])
    for images, targets in loader:
        ev.update(targets, model(images))
    report = ev.compute()
"]
#[pyclass(name = "PanopticEval", module = "hotcoco.panoptic")]
pub(crate) struct PyPanopticEval {
    inner: PanopticEval,
}

impl PyPanopticEval {
    fn match_all(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.run()).map_err(to_pyerr)
    }

    fn print_table(&self, py: Python<'_>) -> PyResult<()> {
        for w in self.inner.reference_deviations() {
            warn::<ReferenceDeviationWarning>(py, &w)?;
        }
        print_lines(py, &self.inner.summarize_lines())
    }

    /// The result, or the `RuntimeError` every reader raises before
    /// `evaluate()`; `method` is the reader as the caller spelled it.
    fn check_evaluated(&self, method: &str) -> PyResult<&PanopticResult> {
        self.inner.result().ok_or_else(|| {
            to_pyerr(hotcoco_core::Error::InvalidState(format!(
                "evaluate() must be called before {method}"
            )))
        })
    }
}

#[pymethods]
impl PyPanopticEval {
    #[new]
    #[pyo3(signature = (gt=None, pred=None, *, classes=None, gt_folder=None, pred_folder=None))]
    fn new(
        gt: Option<&Bound<'_, PyAny>>,
        pred: Option<&Bound<'_, PyAny>>,
        classes: Option<&Bound<'_, PyAny>>,
        gt_folder: Option<PathBuf>,
        pred_folder: Option<PathBuf>,
    ) -> PyResult<Self> {
        let inner = match (gt, pred, classes) {
            (Some(gt), Some(pred), None) => PanopticEval::new(
                dataset_arg(gt, gt_folder, "gt")?,
                dataset_arg(pred, pred_folder, "pred")?,
            ),
            (None, None, Some(classes)) if gt_folder.is_none() && pred_folder.is_none() => {
                let classes = classes_arg(classes)?;
                PanopticEval::with_categories(classes.to_categories())
                    .with_id_names(classes.id_names().clone())
            }
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "PanopticEval takes a ground truth and predictions, or classes= alone to be \
                     given images by update()",
                ));
            }
        };
        Ok(PyPanopticEval { inner })
    }

    /// Match a batch of images and keep their counts, not their maps.
    ///
    /// ``gt`` and ``pred`` are two lists of the same length, one item per
    /// image, paired by position. An item is a dict with:
    ///
    /// - ``segmentation``: an ``(H, W)`` integer array of segment ids. ``0``
    ///   and ``-1`` are void, a pixel in no segment.
    /// - ``segments_info``: a list of dicts, one per segment, with ``id`` and
    ///   ``category_id``, and for ground truth optionally ``iscrowd``. A
    ///   segment's area is its pixels in the map: an ``area`` is not read,
    ///   since the map may have been resized.
    /// - ``image_id``, optional.
    ///
    /// Model outputs go in as they are. What Hugging Face's
    /// ``post_process_panoptic_segmentation`` returns is such a dict, with
    /// ``label_id`` for ``category_id``. Detectron2's ``(panoptic_seg,
    /// segments_info)`` pair is read too, and so is its output dict, which
    /// holds the pair as ``panoptic_seg``. Any other key is ignored. A map is
    /// a numpy array or anything ``numpy.asarray`` reads, such as a CPU
    /// tensor.
    ///
    /// Images need no ids: each is then a new image. When every item has an
    /// ``image_id``, on either side, an image seen again replaces its earlier
    /// counts.
    ///
    /// The maps are read under the GIL. ``evaluate()`` must run again after an
    /// update for the readers other than ``compute()``.
    ///
    /// Raises ``KeyError`` for a segment on either side whose category is not
    /// in ``classes``; ``ValueError`` for lists of different lengths, maps of
    /// different sizes, an id in a map that its ``segments_info`` does not
    /// list, a predicted segment without pixels, a segment with id 0, one
    /// image twice in an update, and ids on only some items; ``TypeError`` for
    /// an item of the wrong kind and a map that does not hold integers; and
    /// ``RuntimeError`` for an evaluator made with ``gt`` and ``pred``, and
    /// for image ids in some updates and none in others. The evaluator is then
    /// as it was.
    fn update(&mut self, gt: &Bound<'_, PyAny>, pred: &Bound<'_, PyAny>) -> PyResult<()> {
        let (Some(gt), Some(pred)) = (record_list(gt), record_list(pred)) else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "update() takes two lists with one item per image, got {} and {}",
                type_name(gt),
                type_name(pred)
            )));
        };
        if gt.len() != pred.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "gt has {} items and pred has {}: the lists match by position, one item per image",
                gt.len(),
                pred.len()
            )));
        }
        let ids = IdReader::either();
        let (gt, pred) = (
            image_sides(&gt, "gt", &ids)?,
            image_sides(&pred, "pred", &ids)?,
        );
        let names = ids.into_names();
        for (i, (gt, pred)) in gt.iter().zip(&pred).enumerate() {
            let (g, p) = (gt.map.shape(), pred.map.shape());
            if g != p {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "gt[{i}] is a map of {} by {} and pred[{i}] one of {} by {}: both maps of an \
                     image have its size",
                    g[0], g[1], p[0], p[1]
                )));
            }
        }
        let maps: Vec<_> = (gt.iter().zip(&pred))
            .map(|(gt, pred)| (gt.map.map(), pred.map.map()))
            .collect();
        let updates: Vec<ImageUpdate<'_>> = (gt.iter().zip(&pred).zip(&maps))
            .map(|((gt, pred), (gt_map, pred_map))| {
                let mut update = ImageUpdate::new(gt_map, &gt.segments, pred_map, &pred.segments)
                    .id_names(&names);
                if let Some(id) = gt.id {
                    update = update.image_id(id);
                }
                if let Some(id) = pred.id {
                    update = update.pred_image_id(id);
                }
                update
            })
            .collect();
        // The maps may be numpy's memory, so they are read under the GIL —
        // see the GIL rule in `mask.rs`.
        (self.inner.update_images(&updates)).map_err(|e| told([self.inner.id_names()], e))
    }

    /// Fold ``other``'s images into this evaluator, as if they had been given
    /// here: one rank of a sharded run merging the others.
    ///
    /// When the images carry ids, an image in both keeps ``other``'s counts.
    /// When neither evaluator's do, ``other``'s are numbered after this one's
    /// and every image is kept, so the ranks must have been fed different
    /// images.
    ///
    /// Raises ``ValueError`` when the two have different classes, and
    /// ``RuntimeError`` when the images of one carry ids and the other's do
    /// not, and for an evaluator made with ``gt`` and ``pred``. This evaluator
    /// is then as it was.
    fn merge(slf: &Bound<'_, Self>, other: &Bound<'_, PyPanopticEval>) -> PyResult<()> {
        if slf.is(other) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "an evaluator cannot merge with itself; merge takes the other shards",
            ));
        }
        let theirs = other.borrow().inner.clone();
        slf.borrow_mut().inner.merge(theirs).map_err(to_pyerr)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let bytes = PyBytes::new(py, &slf.borrow().inner.to_bytes().map_err(to_pyerr)?);
        let restore = slf.get_type().getattr("_from_bytes")?;
        (restore, (bytes,)).into_pyobject(py).map(Bound::into_any)
    }

    /// Restore a pickled evaluator.
    #[staticmethod]
    fn _from_bytes(data: &[u8]) -> PyResult<Self> {
        PanopticEval::from_bytes(data)
            .map(|inner| PyPanopticEval { inner })
            .map_err(to_pyerr)
    }

    #[doc = "Evaluate every ground-truth image against its prediction.

Images run in parallel without the GIL. Raises ``ValueError`` on the
inputs panopticapi rejects: an image with no prediction, a predicted
segment in the JSON but not the PNG or the other way around, an unknown
prediction category, or label maps of different sizes. In a loop, sums the
images given to ``update()`` so far; ``RuntimeError`` before the first."]
    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        goes(py, "PanopticEval.evaluate()", "PanopticEval.compute()")?;
        self.match_all(py)
    }

    #[doc = "Print the summary table — PQ, SQ, RQ, N for All, Things, Stuff — in
percent, as panopticapi prints it. Each entry of ``reference_deviations()``
is emitted first as a ``ReferenceDeviationWarning``. Raises ``RuntimeError``
before ``evaluate()``."]
    fn summarize(&mut self, py: Python<'_>) -> PyResult<()> {
        goes(
            py,
            "PanopticEval.summarize()",
            "print() on the Report from PanopticEval.compute()",
        )?;
        self.check_evaluated("summarize()")?;
        self.print_table(py)
    }

    #[doc = "The run as a ``Report``, evaluating first if ``evaluate()`` has not run:
the nine PQ/SQ/RQ values in ``metrics`` (``None`` for an empty things or stuff
split), PQ, SQ, and RQ per category in ``per_class``, the splits in
``per_group``, and panopticapi's table as ``print(report)``. Each of the
report's ``deviations`` is emitted first as a ``ReferenceDeviationWarning``."]
    fn compute(&mut self, py: Python<'_>) -> PyResult<PyReport> {
        if self.inner.result().is_none() {
            self.match_all(py)?;
        }
        PyReport::computed(py, &self.inner.report().map_err(to_pyerr)?)
    }

    #[doc = "The summary table as a list of strings, without printing it. Raises
``RuntimeError`` before ``evaluate()``."]
    fn summary_lines(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        goes(
            py,
            "PanopticEval.summary_lines()",
            "str() of the Report from PanopticEval.compute()",
        )?;
        self.check_evaluated("summary_lines()")?;
        Ok(self.inner.summarize_lines())
    }

    #[doc = "``evaluate()`` then ``summarize()``."]
    fn run(&mut self, py: Python<'_>) -> PyResult<()> {
        goes(
            py,
            "PanopticEval.run()",
            "print() on the Report from PanopticEval.compute()",
        )?;
        self.match_all(py)?;
        self.print_table(py)
    }

    #[getter]
    #[doc = "The nine headline values, fractions in [0, 1]: PQ, SQ, RQ over all
categories, then over things, then over stuff — ``panoptic.METRIC_NAMES``
gives the order. ``-1.0`` where a split had no category to average. Raises
``RuntimeError`` before ``evaluate()``."]
    fn stats(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        goes(py, "PanopticEval.stats", "Report.metrics")?;
        Ok(self.check_evaluated("stats")?.stats().to_vec())
    }

    #[getter]
    #[doc = "Per-image match records, the panoptic counterpart of ``COCOeval.eval_imgs``.

One dict per ground-truth image, in the order ``evaluate()`` visits them:
``image_id``, then the four lists ``primitives.match_segments`` returns for
the image. Ids are the input's: the PNG colors of the COCO panoptic format, or
the annotation ids of a ``COCO`` dataset, repeated where the annotations repeat
them. ``matched`` is in the order the IoUs were summed: by id for the COCO
panoptic format, by annotation order for a ``COCO`` dataset. Raises
``RuntimeError`` before ``evaluate()``. Each read converts every record, so bind the list once rather
than indexing the attribute in a loop."]
    fn eval_imgs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_evaluated("eval_imgs")?;
        let records = PyList::empty(py);
        for rec in self.inner.eval_imgs() {
            let d = PyDict::new(py);
            d.set_item("image_id", id_py(self.inner.id_names(), rec.image_id))?;
            set_segment_matches(&d, &rec.matches)?;
            records.append(d)?;
        }
        Ok(records.into_any().unbind())
    }

    #[doc = "Results as a dict in panopticapi's shape.

``All``, ``Things`` and ``Stuff`` each map to ``{\"pq\", \"sq\", \"rq\", \"n\"}``
with the scores as fractions and ``n`` the categories averaged;
``per_class`` maps each ground-truth category id to its ``pq``, ``sq``, ``rq``
and, beyond panopticapi, the ``tp``, ``fp``, ``fn`` and summed ``iou`` they
came from. A category with no segment on either side reports ``-1.0`` for the
three scores, where panopticapi prints ``0.0`` and skips it in the mean —
the counts beside it are all zero either way. Also carries ``provenance``,
``reference_deviations`` and ``hotcoco_version``. Raises ``RuntimeError``
before ``evaluate()``."]
    fn results(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        goes(py, "PanopticEval.results()", "PanopticEval.compute()")?;
        // Checked here too, for the message every reader gives: core's names
        // Rust's `run()`, which in Python also prints the summary.
        self.check_evaluated("results()")?;
        let results = self.inner.results().map_err(to_pyerr)?;
        let dict = serde_to_py(py, &results)?;
        let dict = dict.bind(py).cast::<PyDict>()?;
        // JSON object keys are strings; panopticapi keys `per_class` by the
        // integer category id, and so does this.
        let per_class = PyDict::new(py);
        let names = self.inner.id_names();
        let mut ids: Vec<u64> = results.per_class.keys().copied().collect();
        names.sort(&mut ids);
        for id in ids {
            per_class.set_item(id_py(names, id), serde_to_py(py, &results.per_class[&id])?)?;
        }
        dict.set_item("per_class", per_class)?;
        Ok(dict.clone().into_any().unbind())
    }

    #[doc = "The run as the ``EvalReport`` dict every hotcoco family produces:
``task``, ``provenance``, ``metrics`` (the nine headline values, plus ``mIoU``,
``fwIoU``, ``mAcc``, ``aAcc`` and ``mDice`` — the same pixels scored as semantic
segmentation, every segment painted with its category, a predicted void
counting as a miss and not as a class), ``per_class`` (PQ/SQ/RQ by category
name for evaluable categories, and IoU, Acc, and Dice where computed), ``per_group``
(``all``, ``things``, ``stuff`` with their ``n``), ``curves`` (empty) and
``params``. Raises ``RuntimeError`` before ``evaluate()``."]
    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        goes(py, "PanopticEval.report()", "PanopticEval.compute()")?;
        self.check_evaluated("report()")?;
        let report = self.inner.report().map_err(to_pyerr)?;
        serde_to_py(py, &report.legacy_value().map_err(to_pyerr)?)
    }

    #[doc = "Ways this run departs from what panopticapi would compute. Empty means
the numbers are comparable to the reference. Readable before ``evaluate()``."]
    fn reference_deviations(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        goes(
            py,
            "PanopticEval.reference_deviations()",
            "Report.deviations",
        )?;
        Ok(self.inner.reference_deviations())
    }

    #[doc = "``'parity_verified'`` or ``'extension'`` — see ``reference_deviations()``.
Readable before ``evaluate()``."]
    fn provenance(&self, py: Python<'_>) -> PyResult<String> {
        goes(py, "PanopticEval.provenance()", "Report.provenance")?;
        provenance_str(self.inner.provenance())
    }
}

#[pyfunction]
#[pyo3(
    signature = (gt_json_file, pred_json_file, gt_folder=None, pred_folder=None),
    text_signature = "(gt_json_file, pred_json_file, gt_folder=None, pred_folder=None)"
)]
#[doc = "panopticapi's ``pq_compute``: evaluate two COCO panoptic JSON files, print
the summary table, and return the results dict.

Same arguments and the same return shape (``All``/``Things``/``Stuff`` and
``per_class``) as ``panopticapi.evaluation.pq_compute``, with scores as
fractions. Folders default to each JSON path without its ``.json``. See
``PanopticEval.results()`` for the two additions to the dict and the one
difference in it."]
fn pq_compute(
    py: Python<'_>,
    gt_json_file: &Bound<'_, PyAny>,
    pred_json_file: &Bound<'_, PyAny>,
    gt_folder: Option<PathBuf>,
    pred_folder: Option<PathBuf>,
) -> PyResult<Py<PyAny>> {
    let (gt, pred) = (Some(gt_json_file), Some(pred_json_file));
    let mut ev = PyPanopticEval::new(gt, pred, None, gt_folder, pred_folder)?;
    ev.run(py)?;
    ev.results(py)
}

pub fn register(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "panoptic")?;
    m.add_class::<PyPanopticEval>()?;
    m.add_function(wrap_pyfunction!(pq_compute, &m)?)?;
    m.add("METRIC_NAMES", METRIC_NAMES.to_vec())?;
    Ok(m)
}
