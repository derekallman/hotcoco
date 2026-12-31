use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple, PyType};

use hotcoco_core::Annotation;

mod convert;
mod data;
mod io;
mod live;
mod mask;
mod metrics;
mod native;
mod panoptic;
mod primitives;
mod report;
mod semantic;
mod tracking;

/// `(width, height)` for every image in `dir`, keyed by file stem, read by
/// core from each file's header without the GIL.
fn read_image_dims(py: Python<'_>, dir: &str) -> PyResult<HashMap<String, (u32, u32)>> {
    py.detach(|| hotcoco_core::convert::read_image_dims(Path::new(dir)))
        .map_err(|e| to_pyerr(e.into()))
}

/// Convert a hotcoco error to the Python exception its kind names.
///
/// Every binding that surfaces a core error comes through here (for
/// `ConvertError`, via `e.into()`), so `except` in user code catches what the
/// exception's name promises whichever path the input took: bad input is
/// `ValueError`, a call made before the step it needs is `RuntimeError`, an
/// id the dataset or evaluator does not know is `KeyError`, and I/O is the
/// `OSError` subclass its kind names (`FileNotFoundError`, `PermissionError`,
/// ...), its message naming the path; unlike `open()`'s, it carries no
/// `errno` or `filename` attribute. The match has no
/// wildcard arm, so a new core variant does not compile until it is mapped.
pub(crate) fn to_pyerr(err: hotcoco_core::Error) -> PyErr {
    use hotcoco_core::{ConvertError, Error};
    match err {
        Error::Io(e) | Error::Convert(ConvertError::Io(e)) => e.into(),
        e @ (Error::Json(_) | Error::Convert(_) | Error::InvalidInput(_)) => {
            pyo3::exceptions::PyValueError::new_err(e.to_string())
        }
        Error::InvalidState(msg) => pyo3::exceptions::PyRuntimeError::new_err(msg),
        // A lookup failure, so the exception a mapping lookup raises.
        e @ (Error::UnknownAnnIds(_) | Error::UnknownCategoryIds(_)) => {
            pyo3::exceptions::PyKeyError::new_err(e.to_string())
        }
    }
}

pyo3::create_exception!(
    hotcoco,
    HotcocoWarning,
    pyo3::exceptions::PyUserWarning,
    "Base class for every Python warning hotcoco emits.\n\n\
     A ``UserWarning`` subclass, so a filter written for ``UserWarning`` still \
     catches it. Filter on this class for all of hotcoco's warnings, or on a \
     subclass for one kind. hotcoco never emits this class itself: every \
     warning is one of its subclasses."
);
pyo3::create_exception!(
    hotcoco,
    ReferenceDeviationWarning,
    HotcocoWarning,
    "The run is configured differently from the reference implementation.\n\n\
     ``summarize()`` emits one per entry of ``reference_deviations()``."
);
pyo3::create_exception!(
    hotcoco,
    CallOrderWarning,
    HotcocoWarning,
    "A method was called before the step it needs.\n\n\
     For example, ``accumulate()`` before ``evaluate()``."
);
pyo3::create_exception!(
    hotcoco,
    ConversionWarning,
    HotcocoWarning,
    "A format converter imported part of its input.\n\n\
     For example, ``COCO.from_cvat()`` skipping shapes COCO cannot express."
);
pyo3::create_exception!(
    hotcoco,
    DropInWarning,
    HotcocoWarning,
    "A drop-in shim could not take over everything.\n\n\
     For example, ``init_as_pycocotools()`` called after a module imported \
     the real pycocotools: that module keeps it."
);
pyo3::create_exception!(
    hotcoco,
    DatasetWarning,
    HotcocoWarning,
    "A dataset loaded with a problem the loader tolerated.\n\n\
     Duplicate annotation ids, a category without a name, a non-finite \
     number in a file. The same text is kept on ``COCO.load_warnings``."
);

/// Emit `hotcoco: {msg}` as a warning of class `W` through Python's
/// `warnings` machinery.
///
/// `W` is one of the leaf classes defined with `create_exception!`, never the
/// base `HotcocoWarning`: a filter on one category then never has to catch a
/// warning of another kind (`tests/test_warning_categories.py` holds every
/// call to that). Every class is a `UserWarning` subclass, so a filter written
/// before the categories existed still catches them.
///
/// `eprintln!` writes to fd 2, which bypasses `sys.stderr` — invisible in a
/// Jupyter cell, uncatchable by `warnings.catch_warnings`. Routing through
/// `PyErr::warn` makes filters, `-W` flags, and `pytest.warns` all work. The
/// prefix is added here so every message carries it, and a downstream filter
/// on `^hotcoco:` matches each one.
pub(crate) fn warn<W: pyo3::PyTypeInfo>(py: Python<'_>, msg: &str) -> PyResult<()> {
    let msg = std::ffi::CString::new(format!("hotcoco: {msg}"))
        .unwrap_or_else(|_| c"hotcoco: warning text contained a NUL byte".to_owned());
    PyErr::warn(py, py.get_type::<W>().as_any(), &msg, 1)
}

/// Emit a just-loaded dataset's [`load_warnings`](hotcoco_core::COCO::load_warnings)
/// as Python warnings, where the user data came in: a constructor, the
/// ``dataset`` setter, ``load_res``, ``from_arrays``, ``merge``, a converter.
/// The library only records them.
pub(crate) fn warn_on_load(py: Python<'_>, warnings: &[String]) -> PyResult<()> {
    for w in warnings {
        warn::<DatasetWarning>(py, w)?;
    }
    Ok(())
}

/// Print each line through Python's `print`, so it lands on `sys.stdout`.
///
/// Rust's `println!` writes to fd 1 and skips `sys.stdout`, so
/// `contextlib.redirect_stdout`, pytest's `capsys`, and notebook cells never
/// see it. Every user-facing table the bindings print goes through here.
pub(crate) fn print_lines(py: Python<'_>, lines: &[String]) -> PyResult<()> {
    let print = py.import("builtins")?.getattr("print")?;
    for line in lines {
        print.call1((line,))?;
    }
    Ok(())
}

/// The string Python sees for a [`Provenance`](hotcoco_core::Provenance):
/// `'parity_verified'` or `'extension'`.
///
/// Serialized rather than matched, so this and `report()['provenance']`
/// cannot spell the same variant two ways. Falls back to the *non*-verified
/// side: an unrecognized provenance is a reason to caveat, not to certify.
pub(crate) fn provenance_str(prov: hotcoco_core::Provenance) -> PyResult<String> {
    let value = serde_json::to_value(prov)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(value.as_str().unwrap_or("extension").to_string())
}

/// Hand Python a serde-serializable value as plain dicts and lists.
///
/// The bindings return plain Python containers rather than wrapped Rust
/// structs, and the cheapest way to get there for a whole report tree is
/// serialize-then-`json.loads`. Used by `healthcheck`, `report` and `results`,
/// so all three agree on the failure type: a serialization failure is
/// `Error::Json`, and `to_pyerr` maps it as it does everywhere else.
pub(crate) fn serde_to_py<T: serde::Serialize + ?Sized>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyAny>> {
    let json_str =
        serde_json::to_string(value).map_err(|e| to_pyerr(hotcoco_core::Error::Json(e)))?;
    let json_mod = py.import("json")?;
    Ok(json_mod.call_method1("loads", (json_str,))?.unbind())
}

/// The Python spelling of an LVIS frequency bucket.
///
/// Spelled out rather than derived from `Debug`: this string is public API —
/// `metric_defs()[i]["freq_group"]` — and a `#[derive(Debug)]` rename in the
/// core crate must not silently rename a key Python code branches on.
fn freq_group_name(group: hotcoco_core::FreqGroup) -> &'static str {
    match group {
        hotcoco_core::FreqGroup::Rare => "rare",
        hotcoco_core::FreqGroup::Common => "common",
        hotcoco_core::FreqGroup::Frequent => "frequent",
    }
}

use convert::{
    AreaRng, Flag, IdList, NameList, annotation_to_py, category_to_py, confusion_counts_to_py,
    dataset_stats_to_py, dict_list, image_to_py, map_to_dict, merge_ann_dict_checked,
    py_to_annotation, py_to_category, py_to_dataset, py_to_image, py_to_record, rle_to_coco_py,
    shaped_array,
};

// ---------------------------------------------------------------------------
// COCO
// ---------------------------------------------------------------------------

/// COCO dataset — load, index, and query COCO-format annotations.
///
/// `image_dir` is an optional path to the directory containing images for
/// this dataset. It is used by `browse()` and `coco explore` to locate
/// image files. Propagated automatically through `filter`, `split`,
/// `sample`, and `load_res`.
// Wrappers over one `Arc` cannot observe each other: `COCO` is plain data
// with no interior mutability, and an edit replaces this wrapper's `Arc`.
#[pyclass(name = "COCO", module = "hotcoco", subclass)]
pub(crate) struct PyCOCO {
    /// The data and the dict `dataset` hands out — see `live.rs`. Read it
    /// through `live.get(py)`, which reads an edit to the dict back first.
    live: live::LiveDataset,
    /// Root directory for image files. Used by `browse()` and `coco explore`.
    /// Set at construction time or assign directly: ``coco.image_dir = "/data/images"``.
    #[pyo3(get, set)]
    image_dir: Option<String>,
}

/// An empty `collections.defaultdict(list)`, the type of pycocotools' and
/// lvis-api's index maps.
fn default_list_dict(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("collections")?
        .getattr("defaultdict")?
        .call1((py.get_type::<PyList>(),))
}

/// Constructors, kept out of `#[pymethods]` so they stay Rust-only.
///
/// The distinction they encode is whether the new object inherits
/// `image_dir`: a dataset derived
/// from this one sits in the same image directory, while one built from a
/// foreign format or merged from several sources does not.
impl PyCOCO {
    /// A dataset derived from this one — same images, so same `image_dir`.
    fn derived(&self, inner: impl Into<Arc<hotcoco_core::COCO>>) -> PyCOCO {
        self.derived_live(live::LiveDataset::new(inner))
    }

    /// Same, for data that may still be the columns `load_res` kept.
    fn derived_live(&self, live: live::LiveDataset) -> PyCOCO {
        PyCOCO {
            live,
            image_dir: self.image_dir.clone(),
        }
    }

    /// Same, starting from a bare [`Dataset`](hotcoco_core::Dataset).
    fn derived_from(&self, dataset: hotcoco_core::Dataset) -> PyCOCO {
        self.derived(hotcoco_core::COCO::from_dataset(dataset))
    }

    /// A dataset with no image directory to inherit: a conversion from a foreign
    /// format, or a merge whose inputs came from different directories.
    fn without_image_dir(py: Python<'_>, dataset: hotcoco_core::Dataset) -> PyResult<PyCOCO> {
        Self::indexed_without_image_dir(py, hotcoco_core::COCO::from_dataset(dataset))
    }

    /// [`without_image_dir`](Self::without_image_dir) for a dataset core has
    /// already indexed, its load warnings raised the same way.
    fn indexed_without_image_dir(py: Python<'_>, coco: hotcoco_core::COCO) -> PyResult<PyCOCO> {
        warn_on_load(py, coco.load_warnings())?;
        Ok(Self::shared(coco))
    }

    /// No image directory either; takes a `COCO` to own or an `Arc` to share,
    /// which is how the evaluator's datasets are handed out without a copy.
    fn shared(inner: impl Into<Arc<hotcoco_core::COCO>>) -> PyCOCO {
        PyCOCO {
            live: live::LiveDataset::new(inner),
            image_dir: None,
        }
    }

    /// Another wrapper's data, read back first. For a method that reads two
    /// wrappers, which may be one object passed twice — `COCOeval(coco, coco)`
    /// — so each is borrowed on its own and the borrows never overlap.
    pub(crate) fn synced(coco: &Bound<'_, PyCOCO>) -> PyResult<Arc<hotcoco_core::COCO>> {
        coco.borrow_mut().live.get(coco.py())
    }

    /// The columns a results set from `load_res(array)` still is, before
    /// anything has read it — see [`live::LiveDataset::pending_columns`].
    fn pending_columns(coco: &Bound<'_, PyCOCO>) -> Option<Arc<hotcoco_core::DetectionColumns>> {
        coco.borrow().live.pending_columns().cloned()
    }

    /// `load_res`'s three input forms, returning the owned `COCO` so a caller
    /// can transform it before wrapping. `segmentation` goes only with an array.
    fn load_res_core(
        inner: &hotcoco_core::COCO,
        res: &Bound<'_, PyAny>,
        segmentation: Option<&Bound<'_, PyList>>,
    ) -> PyResult<hotcoco_core::COCO> {
        // Case 1: file path (str)
        if let Ok(path) = res.extract::<String>() {
            if segmentation.is_some() {
                return Err(segmentation_needs_array("load_res"));
            }
            return Self::loaded(res.py(), inner.load_res(Path::new(&path)));
        }

        // Case 2: list of annotation dicts
        if let Ok(list) = res.cast::<PyList>() {
            if segmentation.is_some() {
                return Err(segmentation_needs_array("load_res"));
            }
            let anns = dict_list(list, "load_res", py_to_record)?;
            return Self::loaded(res.py(), inner.load_res_anns(anns));
        }

        // Case 3: numpy array, shape (N, 6) or (N, 7)
        if let Some(anns) = anns_from_array(res, "load_res", segmentation)? {
            return Self::loaded(res.py(), inner.load_res_anns(anns));
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "load_res expects a file path (str), list of annotation dicts, \
             or numpy array of shape (N, 6) or (N, 7)",
        ))
    }

    /// A results set `load_res` built, its load warnings emitted.
    fn loaded(
        py: Python<'_>,
        result: hotcoco_core::error::Result<hotcoco_core::COCO>,
    ) -> PyResult<hotcoco_core::COCO> {
        let coco = result.map_err(to_pyerr)?;
        warn_on_load(py, coco.load_warnings())?;
        Ok(coco)
    }
}

#[pymethods]
impl PyCOCO {
    #[new]
    #[pyo3(signature = (annotation_file=None, image_dir=None))]
    fn new(
        py: Python<'_>,
        annotation_file: Option<&Bound<'_, PyAny>>,
        image_dir: Option<String>,
    ) -> PyResult<Self> {
        let inner = match annotation_file {
            Some(obj) => {
                if let Ok(dict) = obj.cast::<PyDict>() {
                    let dataset = py_to_dataset(dict)?;
                    hotcoco_core::COCO::from_dataset(dataset)
                } else if let Ok(path) = obj.extract::<std::path::PathBuf>() {
                    // `PathBuf` extraction is `os.fspath`: a `str`, or any
                    // `os.PathLike` — pycocotools opens a `pathlib.Path` as-is.
                    hotcoco_core::COCO::new(&path).map_err(to_pyerr)?
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "COCO() argument must be a file path (str or os.PathLike) or dataset dict, got {}",
                        convert::type_name(obj)
                    )));
                }
            }
            None => hotcoco_core::COCO::from_dataset(hotcoco_core::Dataset::default()),
        };
        warn_on_load(py, inner.load_warnings())?;
        let mut coco = Self::shared(inner);
        coco.image_dir = image_dir;
        Ok(coco)
    }

    // The snake_case names are lvis-api's too, whose id arguments default to
    // `None` for "no filter" (`get_ann_ids(img_ids=..., cat_ids=None)` is how
    // its own `_prepare` calls it), so `None` reads as the empty list here.
    #[pyo3(signature = (img_ids=Some(IdList::default()), cat_ids=Some(IdList::default()), area_rng=None, iscrowd=None))]
    fn get_ann_ids(
        &mut self,
        py: Python<'_>,
        img_ids: Option<IdList>,
        cat_ids: Option<IdList>,
        area_rng: Option<[f64; 2]>,
        iscrowd: Option<bool>,
    ) -> PyResult<Vec<u64>> {
        let (img_ids, cat_ids) = (img_ids.unwrap_or_default(), cat_ids.unwrap_or_default());
        let inner = self.live.get(py)?;
        Ok(inner.get_ann_ids(&img_ids.0, &cat_ids.0, area_rng, iscrowd))
    }

    #[pyo3(signature = (cat_nms=NameList::default(), sup_nms=NameList::default(), cat_ids=Some(IdList::default())))]
    fn get_cat_ids(
        &mut self,
        py: Python<'_>,
        cat_nms: NameList,
        sup_nms: NameList,
        cat_ids: Option<IdList>,
    ) -> PyResult<Vec<u64>> {
        let cat_ids = cat_ids.unwrap_or_default();
        let inner = self.live.get(py)?;
        let cat_nms_ref: Vec<&str> = cat_nms.0.iter().map(String::as_str).collect();
        let sup_nms_ref: Vec<&str> = sup_nms.0.iter().map(String::as_str).collect();
        Ok(inner.get_cat_ids(&cat_nms_ref, &sup_nms_ref, &cat_ids.0))
    }

    #[pyo3(signature = (img_ids=Some(IdList::default()), cat_ids=Some(IdList::default())))]
    fn get_img_ids(
        &mut self,
        py: Python<'_>,
        img_ids: Option<IdList>,
        cat_ids: Option<IdList>,
    ) -> PyResult<Vec<u64>> {
        let (img_ids, cat_ids) = (img_ids.unwrap_or_default(), cat_ids.unwrap_or_default());
        let inner = self.live.get(py)?;
        Ok(inner.get_img_ids(&img_ids.0, &cat_ids.0))
    }

    /// The annotations with these ids, in the order given. ``None`` or no
    /// argument loads every annotation, as lvis-api's ``load_anns`` does.
    #[pyo3(signature = (ids=None))]
    fn load_anns(&mut self, py: Python<'_>, ids: Option<IdList>) -> PyResult<Py<PyAny>> {
        let inner = self.live.get(py)?;
        let anns = match &ids {
            Some(ids) => inner.load_anns(&ids.0),
            None => inner.dataset.annotations.iter().collect(),
        };
        let list = PyList::new(
            py,
            anns.iter()
                .map(|a| annotation_to_py(py, a))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        Ok(list.into_any().unbind())
    }

    /// The categories with these ids; ``None`` or no argument loads them all.
    #[pyo3(signature = (ids=None))]
    fn load_cats(&mut self, py: Python<'_>, ids: Option<IdList>) -> PyResult<Py<PyAny>> {
        let inner = self.live.get(py)?;
        let cats = match &ids {
            Some(ids) => inner.load_cats(&ids.0),
            None => inner.dataset.categories.iter().collect(),
        };
        let list = PyList::new(
            py,
            cats.iter()
                .map(|c| category_to_py(py, c))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        Ok(list.into_any().unbind())
    }

    /// The images with these ids; ``None`` or no argument loads them all.
    #[pyo3(signature = (ids=None))]
    fn load_imgs(&mut self, py: Python<'_>, ids: Option<IdList>) -> PyResult<Py<PyAny>> {
        let inner = self.live.get(py)?;
        let imgs = match &ids {
            Some(ids) => inner.load_imgs(&ids.0),
            None => inner.dataset.images.iter().collect(),
        };
        let list = PyList::new(
            py,
            imgs.iter()
                .map(|i| image_to_py(py, i))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        Ok(list.into_any().unbind())
    }

    /// Load detection results into a new COCO object.
    ///
    /// Accepts three input formats:
    ///
    /// - **str** — path to a JSON file containing a list of detection dicts.
    /// - **list[dict]** — detection dicts already in memory.
    /// - **numpy.ndarray** — any integer or float dtype, shape ``(N, 6)`` or ``(N, 7)``,
    ///   with columns ``[image_id, x, y, w, h, score]`` or
    ///   ``[image_id, x, y, w, h, score, category_id]``.
    ///   Matches pycocotools ``loadNumpyAnnotations`` convention.
    ///
    /// ``segmentation``, with an array only: a list of ``N`` RLE or polygon
    /// entries, one per row, for segm evaluation without a dict per detection.
    /// Each row has a box, so its ``area`` is the box's, as for a dict that has
    /// a ``bbox``; :meth:`update_anns` can replace it with the mask's.
    ///
    /// Returns a new ``COCO`` object containing the detections, with images and
    /// categories copied from the ground truth. Missing fields (``area``,
    /// ``segmentation``) are computed automatically.
    ///
    /// Also available as ``loadRes()`` (camelCase alias).
    #[pyo3(signature = (res, *, segmentation=None))]
    fn load_res(
        &mut self,
        py: Python<'_>,
        res: &Bound<'_, PyAny>,
        segmentation: Option<&Bound<'_, PyList>>,
    ) -> PyResult<PyCOCO> {
        let inner = self.live.get(py)?;
        // An array of boxes alone stays the columns it is, its records built
        // only when something reads them; with masks, the records hold them.
        // So does a results file of boxes alone.
        if segmentation.is_none() {
            let columns = match res.extract::<String>() {
                // The file is read once, whichever way it loads.
                Ok(path) => match hotcoco_core::DetectionColumns::from_results_file(
                    Arc::clone(&inner),
                    Path::new(&path),
                )
                .map_err(to_pyerr)?
                {
                    hotcoco_core::ResultsFile::Columns(columns) => Some(columns),
                    hotcoco_core::ResultsFile::Records(coco) => {
                        warn_on_load(py, coco.load_warnings())?;
                        return Ok(self.derived(coco));
                    }
                },
                Err(_) => columns_from_array(&inner, res, "load_res")?,
            };
            if let Some(columns) = columns {
                warn_on_load(py, columns.load_warnings())?;
                return Ok(self.derived_live(live::LiveDataset::columns(Arc::new(columns))));
            }
        }
        Self::load_res_core(&inner, res, segmentation).map(|inner| self.derived(inner))
    }

    /// ``LVISResults``' loader: ``load_res`` then the per-image cap, on a
    /// ``COCO`` this call owns — so a results set no image of which exceeds
    /// the cap is marked capped without the copy ``cap_detections_per_image``
    /// makes of a shared one. ``None`` keeps every detection.
    fn _load_res_capped(
        &mut self,
        py: Python<'_>,
        res: &Bound<'_, PyAny>,
        max_det: Option<usize>,
    ) -> PyResult<PyCOCO> {
        let inner = self.live.get(py)?;
        Self::load_res_core(&inner, res, None)
            .map(|inner| self.derived(inner.cap_detections_per_image(max_det)))
    }

    /// Keep each image's ``max_det`` highest-scoring annotations, across every
    /// category — lvis-api's per-image detection cap. ``None`` keeps every
    /// detection, lvis-api's ``max_dets=-1``.
    ///
    /// Ties keep results-file order. Returns a new ``COCO``, marked as capped:
    /// ``LVISeval`` evaluates it as is instead of applying its default
    /// 300-per-image cap, as lvis-api's ``LVISEval`` takes an ``LVISResults``
    /// unchanged. ``LVISResults(gt, results, max_dets=)`` is the same cap.
    fn cap_detections_per_image(slf: &Bound<'_, Self>, max_det: Option<usize>) -> PyResult<PyCOCO> {
        // Read back, then drop the borrow before detaching from the GIL, so a
        // call on this object from another thread is not refused meanwhile.
        let inner = Self::synced(slf)?;
        let capped = slf
            .py()
            .detach(|| inner.cap_detections_per_image_shared(max_det));
        Ok(slf.borrow().derived(capped))
    }

    /// Build a dataset from columns, with no Python dict per annotation.
    ///
    /// ``images`` and ``categories`` are lists of dicts, as ``COCO(dict)``
    /// takes them — there is one per image and category, not one per
    /// annotation. The annotations are parallel arrays of length ``N``:
    ///
    /// - ``image_ids``, ``category_ids``: integers.
    /// - ``boxes``: array of shape ``(N, 4)``, COCO ``[x, y, w, h]``, any
    ///   integer or float dtype.
    /// - ``ids``: integer annotation ids. Default: ``1`` to ``N``.
    /// - ``area``: floats. Default: the box's ``w * h``.
    /// - ``iscrowd``: ints or bools. Default: all false.
    /// - ``segmentation``: a list of ``N`` RLE or polygon segmentations.
    ///   ``area`` is then required, because the box area would not match the
    ///   mask.
    ///
    /// The result equals ``COCO(dict)`` over the same annotations. Raises
    /// ``ValueError`` for columns of different lengths, a box array that is not
    /// ``(N, 4)``, or an id that is negative or fractional, and ``TypeError``
    /// for a column that is not an array or sequence. An id written as a
    /// whole float, such as ``1.0``, is the id ``1``.
    #[classmethod]
    // The keyword-only columns arrive through `**kwargs`: nine parameters would
    // trip clippy's argument limit. `text_signature` keeps their names visible
    // to `help()` and `inspect.signature`.
    #[pyo3(
        signature = (images, categories, image_ids, category_ids, boxes, **kwargs),
        text_signature = "($cls, images, categories, image_ids, category_ids, boxes, *, ids=None, \
                          area=None, iscrowd=None, segmentation=None)"
    )]
    fn from_arrays(
        cls: &Bound<'_, PyType>,
        images: &Bound<'_, PyList>,
        categories: &Bound<'_, PyList>,
        image_ids: &Bound<'_, PyAny>,
        category_ids: &Bound<'_, PyAny>,
        boxes: &Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyCOCO> {
        let (mut ids, mut area, mut iscrowd, mut segmentation) = (None, None, None, None);
        for (key, value) in kwargs.into_iter().flatten() {
            let key: String = key.extract()?;
            let slot = match key.as_str() {
                "ids" => &mut ids,
                "area" => &mut area,
                "iscrowd" => &mut iscrowd,
                "segmentation" => &mut segmentation,
                _ => {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "from_arrays() got an unexpected keyword argument '{key}'"
                    )));
                }
            };
            *slot = (!value.is_none()).then_some(value);
        }
        let segmentation = segmentation
            .map(|obj| {
                obj.cast_into::<PyList>().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(
                        "from_arrays: segmentation must be a list of RLE or polygon segmentations",
                    )
                })
            })
            .transpose()?;
        let image_ids = convert::u64_vec(image_ids, "image_ids")?;
        let category_ids = convert::u64_vec(category_ids, "category_ids")?;
        let (flat, rows, cols) = convert::f64_matrix_arg(boxes, "boxes")?;
        // An empty nested list has no columns to count; `[]` is a valid empty
        // box column. Core checks the row count, as for every column.
        if cols != 4 && rows != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "from_arrays: boxes must have shape ({}, 4), got ({rows}, {cols})",
                image_ids.len()
            )));
        }
        let columns = hotcoco_core::AnnotationColumns {
            image_ids,
            category_ids,
            boxes: flat
                .chunks_exact(4)
                .map(|b| [b[0], b[1], b[2], b[3]])
                .collect(),
            ids: ids.map(|obj| convert::u64_vec(&obj, "ids")).transpose()?,
            area: area.map(|obj| convert::f64_vec(&obj, "area")).transpose()?,
            iscrowd: iscrowd
                .map(|obj| convert::flag_vec(&obj, "iscrowd"))
                .transpose()?,
            segmentation: segmentation
                .map(|segs| {
                    segs.iter()
                        .enumerate()
                        .map(|(i, seg)| convert::segmentation_at(&seg, i))
                        .collect::<PyResult<Vec<_>>>()
                })
                .transpose()?,
        };
        let coco = hotcoco_core::COCO::from_arrays(
            dict_list(images, "images", py_to_image)?,
            dict_list(categories, "categories", py_to_category)?,
            columns,
        )
        .map_err(to_pyerr)?;
        PyCOCO::indexed_without_image_dir(cls.py(), coco)
    }

    /// Convert an annotation's segmentation to RLE.
    ///
    /// Returns the same shape as ``mask.encode`` and pycocotools:
    /// ``{"size": [h, w], "counts": bytes}`` — so the result feeds straight
    /// into ``mask.decode`` / ``mask.area`` / ``mask.iou``.
    fn ann_to_rle(&mut self, py: Python<'_>, ann: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
        let inner = self.live.get(py)?;
        let annotation = py_to_annotation(ann)?;
        match inner.ann_to_rle(&annotation) {
            Some(rle) => rle_to_coco_py(py, &rle),
            None => Err(pyo3::exceptions::PyValueError::new_err(
                "Could not convert annotation to RLE (image not found?)",
            )),
        }
    }

    fn ann_to_mask<'py>(
        &mut self,
        py: Python<'py>,
        ann: &Bound<'py, PyDict>,
    ) -> PyResult<Py<PyArray2<u8>>> {
        let inner = self.live.get(py)?;
        let annotation = py_to_annotation(ann)?;
        let rle = inner.ann_to_rle(&annotation).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "Could not convert annotation to RLE (image not found?)",
            )
        })?;
        let row_major = hotcoco_core::mask::decode_rows(&rle);
        let flat = numpy::PyArray1::from_vec(py, row_major);
        let arr = flat.reshape([rle.h as usize, rle.w as usize])?;
        Ok(arr.unbind())
    }

    fn stats(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.live.get(py)?;
        let s = inner.stats();
        dataset_stats_to_py(py, &s)
    }

    /// Validate this dataset for structural errors, quality warnings, and
    /// distribution issues. If ``dt`` is provided, also checks GT/DT compatibility
    /// such as mismatched image or category IDs.
    ///
    /// Returns a dict with ``"errors"``, ``"warnings"``, and ``"summary"`` keys.
    #[pyo3(signature = (dt=None))]
    fn healthcheck(slf: &Bound<'_, Self>, dt: Option<&Bound<'_, PyCOCO>>) -> PyResult<Py<PyAny>> {
        // `dt` may be `slf` itself, so each is read back on its own borrow.
        let gt = Self::synced(slf)?;
        let report = match dt {
            Some(dt) => {
                let dt = Self::synced(dt)?;
                gt.healthcheck_compatibility(&dt)
            }
            None => gt.healthcheck(),
        };
        serde_to_py(slf.py(), &report)
    }

    /// Filter the dataset by category, by image, by annotation area, or by any combination.
    ///
    /// Returns a new `COCO` with matching annotations. Images with no matching
    /// annotations are dropped unless `drop_empty_images=False`.
    #[pyo3(signature = (cat_ids=None, img_ids=None, area_rng=None, drop_empty_images=true))]
    fn filter(
        &mut self,
        py: Python<'_>,
        cat_ids: Option<Vec<u64>>,
        img_ids: Option<Vec<u64>>,
        area_rng: Option<[f64; 2]>,
        drop_empty_images: bool,
    ) -> PyResult<PyCOCO> {
        let inner = self.live.get(py)?;
        let result = inner.filter(
            cat_ids.as_deref(),
            img_ids.as_deref(),
            area_rng,
            drop_empty_images,
        );
        Ok(self.derived_from(result))
    }

    /// Merge a list of `COCO` datasets into one.
    ///
    /// All datasets must share the same category taxonomy (same names and supercategories).
    /// Image and annotation IDs are remapped to be globally unique.
    /// Raises `ValueError` if the taxonomies differ.
    #[classmethod]
    fn merge(cls: &Bound<'_, PyType>, datasets: Vec<Bound<'_, PyCOCO>>) -> PyResult<PyCOCO> {
        // One object may be listed twice, so each is read back on its own borrow.
        let datasets = datasets
            .iter()
            .map(Self::synced)
            .collect::<PyResult<Vec<_>>>()?;
        let ds_refs: Vec<&hotcoco_core::Dataset> = datasets.iter().map(|c| &c.dataset).collect();
        let result = hotcoco_core::COCO::merge(&ds_refs).map_err(to_pyerr)?;
        PyCOCO::without_image_dir(cls.py(), result)
    }

    /// Split the dataset into train/val (or train/val/test) subsets.
    ///
    /// Returns a 2-tuple `(train, val)` or 3-tuple `(train, val, test)`.
    /// The shuffle is deterministic for the same `seed`. All splits share the full category list.
    #[pyo3(
        signature = (val_frac=0.2, test_frac=None, seed=None),
        text_signature = "($self, val_frac=0.2, test_frac=None, seed=42)"
    )]
    fn split(
        &mut self,
        py: Python<'_>,
        val_frac: f64,
        test_frac: Option<f64>,
        seed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let seed = seed.map_or(Ok(42), |seed| convert::count_arg(seed, "seed"))?;
        let inner = self.live.get(py)?;
        let (train_ds, val_ds, test_ds) =
            inner.split(val_frac, test_frac, seed).map_err(to_pyerr)?;
        let train_py = Py::new(py, self.derived_from(train_ds))?;
        let val_py = Py::new(py, self.derived_from(val_ds))?;
        if let Some(test_ds) = test_ds {
            let test_py = Py::new(py, self.derived_from(test_ds))?;
            Ok(PyTuple::new(py, [train_py, val_py, test_py])?
                .into_any()
                .unbind())
        } else {
            Ok(PyTuple::new(py, [train_py, val_py])?.into_any().unbind())
        }
    }

    /// Sample a random subset of images with their annotations.
    ///
    /// Provide `n` for an exact count or `frac` for a fraction of total images.
    /// The sample is deterministic for the same `seed`.
    #[pyo3(
        signature = (n=None, frac=None, seed=None),
        text_signature = "($self, n=None, frac=None, seed=42)"
    )]
    fn sample(
        &mut self,
        py: Python<'_>,
        n: Option<&Bound<'_, PyAny>>,
        frac: Option<f64>,
        seed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyCOCO> {
        let n = n.map(|n| convert::count_arg(n, "n")).transpose()?;
        let seed = seed.map_or(Ok(42), |seed| convert::count_arg(seed, "seed"))?;
        let inner = self.live.get(py)?;
        let result = inner.sample(n, frac, seed).map_err(to_pyerr)?;
        Ok(self.derived_from(result))
    }

    /// Serialize the dataset to a COCO-format JSON file.
    fn save(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let inner = self.live.get(py)?;
        hotcoco_core::report::save_json(&inner.dataset, Path::new(path)).map_err(to_pyerr)
    }

    // camelCase aliases for pycocotools compatibility. The *parameter* names
    // are camelCase too — `getAnnIds(imgIds=…)` is pycocotools' canonical
    // keyword form (Detectron2 spells it that way), and PyO3 exposes Rust
    // parameter names as Python keywords, so these aliases must spell them
    // the way pycocotools does. non_snake_case is a rustc style lint, not a
    // clippy correctness one; the allow is scoped to exactly these aliases.
    #[allow(non_snake_case)]
    #[pyo3(name = "getAnnIds")]
    #[pyo3(signature = (imgIds=IdList::default(), catIds=IdList::default(), areaRng=None, iscrowd=None))]
    fn get_ann_ids_camel(
        &mut self,
        py: Python<'_>,
        imgIds: IdList,
        catIds: IdList,
        areaRng: Option<AreaRng>,
        iscrowd: Option<Flag>,
    ) -> PyResult<Vec<u64>> {
        // pycocotools' spellings, accepted here and not on `get_ann_ids`:
        // `areaRng=[]` for no filter, `iscrowd=0`/`1` for the flag.
        self.get_ann_ids(
            py,
            Some(imgIds),
            Some(catIds),
            areaRng.and_then(|r| r.0),
            iscrowd.map(|f| f.0),
        )
    }

    #[allow(non_snake_case)]
    #[pyo3(name = "getCatIds")]
    #[pyo3(signature = (catNms=NameList::default(), supNms=NameList::default(), catIds=IdList::default()))]
    fn get_cat_ids_camel(
        &mut self,
        py: Python<'_>,
        catNms: NameList,
        supNms: NameList,
        catIds: IdList,
    ) -> PyResult<Vec<u64>> {
        self.get_cat_ids(py, catNms, supNms, Some(catIds))
    }

    #[allow(non_snake_case)]
    #[pyo3(name = "getImgIds")]
    #[pyo3(signature = (imgIds=IdList::default(), catIds=IdList::default()))]
    fn get_img_ids_camel(
        &mut self,
        py: Python<'_>,
        imgIds: IdList,
        catIds: IdList,
    ) -> PyResult<Vec<u64>> {
        self.get_img_ids(py, Some(imgIds), Some(catIds))
    }

    #[pyo3(name = "loadAnns")]
    fn load_anns_camel(&mut self, py: Python<'_>, ids: IdList) -> PyResult<Py<PyAny>> {
        self.load_anns(py, Some(ids))
    }

    #[pyo3(name = "loadCats")]
    fn load_cats_camel(&mut self, py: Python<'_>, ids: IdList) -> PyResult<Py<PyAny>> {
        self.load_cats(py, Some(ids))
    }

    #[pyo3(name = "loadImgs")]
    fn load_imgs_camel(&mut self, py: Python<'_>, ids: IdList) -> PyResult<Py<PyAny>> {
        self.load_imgs(py, Some(ids))
    }

    #[pyo3(name = "loadRes", signature = (res, *, segmentation=None))]
    fn load_res_camel(
        &mut self,
        py: Python<'_>,
        res: &Bound<'_, PyAny>,
        segmentation: Option<&Bound<'_, PyList>>,
    ) -> PyResult<PyCOCO> {
        self.load_res(py, res, segmentation)
    }

    #[pyo3(name = "annToRLE")]
    fn ann_to_rle_camel(&mut self, py: Python<'_>, ann: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
        self.ann_to_rle(py, ann)
    }

    #[pyo3(name = "annToMask")]
    fn ann_to_mask_camel<'py>(
        &mut self,
        py: Python<'py>,
        ann: &Bound<'py, PyDict>,
    ) -> PyResult<Py<PyArray2<u8>>> {
        self.ann_to_mask(py, ann)
    }

    /// Convert this dataset to YOLO label format.
    ///
    /// Writes one ``.txt`` label file per image into ``output_dir`` (named by
    /// the image filename stem: ``000042.jpg`` → ``000042.txt``), plus a
    /// ``data.yaml`` file listing the categories.
    ///
    /// Each label line: ``class_idx cx cy w h`` with coordinates normalized to
    /// ``[0, 1]`` by image dimensions. Categories are sorted by COCO ID and
    /// assigned 0-indexed class IDs. Crowd annotations and annotations without
    /// a bounding box are skipped. Images with no annotations produce an empty
    /// ``.txt`` file (standard YOLO convention).
    ///
    /// Parameters
    /// ----------
    /// output_dir : str
    ///     Directory to write label files and ``data.yaml``. Created if it does
    ///     not exist.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{"images": int, "annotations": int, "skipped_crowd": int, "skipped_no_bbox": int}``
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If any image has ``width == 0`` or ``height == 0`` (normalization
    ///     requires valid dimensions), or two images share a file stem.
    /// IOError
    ///     If the output directory cannot be written.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO("instances_val2017.json")
    /// >>> stats = coco.to_yolo("labels/val2017/")
    /// >>> print(stats)
    /// {'images': 5000, 'annotations': 36781, 'skipped_crowd': 12, 'skipped_no_bbox': 0}
    fn to_yolo(slf: &Bound<'_, Self>, output_dir: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let inner = Self::synced(slf)?;
        let stats = hotcoco_core::convert::coco_to_yolo(&inner.dataset, Path::new(output_dir))
            .map_err(|e| to_pyerr(e.into()))?;
        let dict = PyDict::new(py);
        dict.set_item("images", stats.images)?;
        dict.set_item("annotations", stats.annotations)?;
        dict.set_item("skipped_crowd", stats.skipped_crowd)?;
        dict.set_item("skipped_no_bbox", stats.skipped_no_bbox)?;
        Ok(dict.into_any().unbind())
    }

    /// Load a YOLO label directory as a COCO dataset.
    ///
    /// Reads ``data.yaml`` from ``yolo_dir`` for the category list, then parses
    /// every ``.txt`` label file in the directory. Returns a ``COCO`` object with
    /// sequential image and annotation IDs starting at 1.
    ///
    /// Parameters
    /// ----------
    /// yolo_dir : str
    ///     Directory containing ``.txt`` label files and ``data.yaml``.
    /// images_dir : str, optional
    ///     Directory of source images, matched to label files by file stem.
    ///     Each image's ``width`` and ``height`` are read from its file header,
    ///     as Pillow reads them. YOLO boxes are normalized, so a label file
    ///     with no image of known size raises ``ValueError``.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A new ``COCO`` object containing the parsed dataset.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``data.yaml`` is missing, a label file cannot be parsed, or an
    ///     image's size is unknown or cannot be read from its header.
    /// OSError
    ///     If a directory or file cannot be read.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO.from_yolo("labels/val2017/", images_dir="images/val2017/")
    /// >>> coco.save("reconstructed.json")
    #[classmethod]
    #[pyo3(signature = (yolo_dir, images_dir=None))]
    fn from_yolo(
        cls: &Bound<'_, PyType>,
        yolo_dir: &str,
        images_dir: Option<&str>,
    ) -> PyResult<PyCOCO> {
        let image_dims = match images_dir {
            Some(dir) => read_image_dims(cls.py(), dir)?,
            None => HashMap::new(),
        };

        hotcoco_core::convert::yolo_to_coco(Path::new(yolo_dir), &image_dims)
            .map_err(|e| to_pyerr(e.into()))
            .and_then(|d| PyCOCO::without_image_dir(cls.py(), d))
    }

    /// Export the dataset to Pascal VOC annotation format.
    ///
    /// Writes one XML file per image into ``output_dir/Annotations/``, plus a
    /// ``labels.txt`` file listing category names sorted by COCO ID.
    ///
    /// Parameters
    /// ----------
    /// output_dir : str
    ///     Directory to write the VOC annotations into.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{'images': int, 'annotations': int, 'crowd_as_difficult': int, 'skipped_no_bbox': int}``
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO("instances_val2017.json")
    /// >>> stats = coco.to_voc("voc_output/")
    /// >>> print(stats)
    /// {'images': 5000, 'annotations': 36781, 'crowd_as_difficult': 12, 'skipped_no_bbox': 0}
    fn to_voc(slf: &Bound<'_, Self>, output_dir: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let inner = Self::synced(slf)?;
        let stats = hotcoco_core::convert::coco_to_voc(&inner.dataset, Path::new(output_dir))
            .map_err(|e| to_pyerr(e.into()))?;
        let dict = PyDict::new(py);
        dict.set_item("images", stats.images)?;
        dict.set_item("annotations", stats.annotations)?;
        dict.set_item("crowd_as_difficult", stats.crowd_as_difficult)?;
        dict.set_item("skipped_no_bbox", stats.skipped_no_bbox)?;
        Ok(dict.into_any().unbind())
    }

    /// Load a Pascal VOC annotation directory as a COCO dataset.
    ///
    /// Scans for ``*.xml`` files in ``voc_dir/Annotations/`` (falls back to
    /// ``voc_dir/`` directly). Image dimensions are read from each XML's
    /// ``<size>`` element.
    ///
    /// If ``labels.txt`` exists in ``voc_dir``, it determines category ordering;
    /// otherwise categories are sorted alphabetically.
    ///
    /// Parameters
    /// ----------
    /// voc_dir : str
    ///     Directory containing an ``Annotations/`` subdirectory with ``.xml``
    ///     files, or a flat directory of ``.xml`` files.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A new ``COCO`` object containing the parsed dataset.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If XML files cannot be parsed or required elements are missing.
    /// IOError
    ///     If the directory cannot be read.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO.from_voc("VOCdevkit/VOC2012/")
    /// >>> print(len(coco.dataset['images']))
    /// 5717
    /// >>> coco.save("voc2012_as_coco.json")
    #[classmethod]
    fn from_voc(cls: &Bound<'_, PyType>, voc_dir: &str) -> PyResult<PyCOCO> {
        hotcoco_core::convert::voc_to_coco(Path::new(voc_dir))
            .map_err(|e| to_pyerr(e.into()))
            .and_then(|d| PyCOCO::without_image_dir(cls.py(), d))
    }

    /// Export the dataset to CVAT for Images 1.1 XML format.
    ///
    /// Writes a single XML file at ``output_path`` containing all images and
    /// annotations. Bounding boxes become ``<box>`` elements; polygon
    /// segmentations become ``<polygon>`` elements.
    ///
    /// Parameters
    /// ----------
    /// output_path : str
    ///     Path to the output XML file.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{'images': int, 'boxes': int, 'polygons': int, 'skipped_no_geometry': int,
    ///     'skipped_degenerate': int}``
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO("instances_val2017.json")
    /// >>> stats = coco.to_cvat("annotations.xml")
    /// >>> print(stats)
    /// {'images': 5000, 'boxes': 36781, 'polygons': 0, 'skipped_no_geometry': 0, 'skipped_degenerate': 0}
    fn to_cvat(slf: &Bound<'_, Self>, output_path: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let inner = Self::synced(slf)?;
        let stats = hotcoco_core::convert::coco_to_cvat(&inner.dataset, Path::new(output_path))
            .map_err(|e| to_pyerr(e.into()))?;
        let dict = PyDict::new(py);
        dict.set_item("images", stats.images)?;
        dict.set_item("boxes", stats.boxes)?;
        dict.set_item("polygons", stats.polygons)?;
        dict.set_item("skipped_no_geometry", stats.skipped_no_geometry)?;
        dict.set_item("skipped_degenerate", stats.skipped_degenerate)?;
        Ok(dict.into_any().unbind())
    }

    /// Load a CVAT for Images 1.1 XML file as a COCO dataset.
    ///
    /// Reads a single XML file. Category ordering comes from the
    /// ``<meta><task><labels>`` block. Supports ``<box>`` and ``<polygon>``
    /// elements; ``<polyline>``, ``<points>``, and ``<cuboid>`` are skipped.
    ///
    /// Parameters
    /// ----------
    /// cvat_path : str
    ///     Path to the CVAT XML file.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A new ``COCO`` object containing the parsed dataset.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the XML file cannot be parsed or required attributes are missing.
    /// IOError
    ///     If the file cannot be read.
    ///
    /// Warns
    /// -----
    /// ConversionWarning
    ///     When shapes were skipped — kinds COCO cannot express (``<polyline>``,
    ///     ``<points>``, ``<cuboid>``) or polygons with fewer than 3 points —
    ///     so a partial import is visible rather than silent.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO.from_cvat("annotations.xml")
    /// >>> print(len(coco.dataset['images']))
    /// 5000
    /// >>> coco.save("cvat_as_coco.json")
    #[classmethod]
    fn from_cvat(cls: &Bound<'_, PyType>, cvat_path: &str) -> PyResult<PyCOCO> {
        let (dataset, stats) = hotcoco_core::convert::cvat_to_coco(Path::new(cvat_path))
            .map_err(|e| to_pyerr(e.into()))?;
        if stats.skipped_unsupported > 0 || stats.skipped_degenerate > 0 {
            warn::<ConversionWarning>(
                cls.py(),
                &format!(
                    "CVAT import of {cvat_path} skipped {} unsupported shape(s) \
                     and {} degenerate polygon(s)",
                    stats.skipped_unsupported, stats.skipped_degenerate
                ),
            )?;
        }
        PyCOCO::without_image_dir(cls.py(), dataset)
    }

    /// Export the dataset to DOTA oriented-bounding-box format.
    ///
    /// Writes one ``.txt`` file per image into ``output_dir``. Each line holds the
    /// four corner points of the rotated box, the category name, and a difficulty
    /// flag (1 for crowd annotations, 0 otherwise).
    ///
    /// Only annotations carrying an ``obb`` field are written — axis-aligned boxes
    /// have no rotation to record and are counted in ``skipped_no_obb``.
    ///
    /// Parameters
    /// ----------
    /// output_dir : str
    ///     Directory to write the DOTA label files into.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{'images': int, 'annotations': int, 'skipped_no_obb': int}``
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO("aerial_annotations.json")
    /// >>> stats = coco.to_dota("labelTxt/")
    /// >>> print(stats)
    /// {'images': 458, 'annotations': 18211, 'skipped_no_obb': 0}
    fn to_dota(slf: &Bound<'_, Self>, output_dir: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let inner = Self::synced(slf)?;
        let stats = hotcoco_core::convert::coco_to_dota(&inner.dataset, Path::new(output_dir))
            .map_err(|e| to_pyerr(e.into()))?;
        let dict = PyDict::new(py);
        dict.set_item("images", stats.images)?;
        dict.set_item("annotations", stats.annotations)?;
        dict.set_item("skipped_no_obb", stats.skipped_no_obb)?;
        Ok(dict.into_any().unbind())
    }

    /// Load a DOTA label directory as a COCO dataset with oriented boxes.
    ///
    /// Parses every ``.txt`` file in ``label_dir`` as
    /// ``x1 y1 x2 y2 x3 y3 x4 y4 category difficulty``. Each annotation gets both
    /// an ``obb`` (the rotated box) and a ``bbox`` (its axis-aligned envelope), so
    /// the result evaluates under either ``iou_type``.
    ///
    /// Parameters
    /// ----------
    /// label_dir : str
    ///     Directory containing DOTA ``.txt`` label files.
    /// images_dir : str, optional
    ///     Directory of source images. DOTA labels are in absolute pixels, so this
    ///     only populates ``width``/``height`` on the image records, read from
    ///     each image's file header; box coordinates are unaffected.
    /// categories : list of str, optional
    ///     Category names in the order they should be numbered. Without this,
    ///     categories are discovered from the label files and sorted, which means
    ///     two splits of the same dataset can disagree on IDs if one split is
    ///     missing a class.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A new ``COCO`` object containing the parsed dataset.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO.from_dota("labelTxt/", images_dir="images/")
    /// >>> ev = COCOeval(coco, preds, "obb")
    #[classmethod]
    #[pyo3(signature = (label_dir, images_dir=None, categories=None))]
    fn from_dota(
        cls: &Bound<'_, PyType>,
        label_dir: &str,
        images_dir: Option<&str>,
        categories: Option<Vec<String>>,
    ) -> PyResult<PyCOCO> {
        let image_dims = match images_dir {
            Some(dir) => read_image_dims(cls.py(), dir)?,
            None => HashMap::new(),
        };

        hotcoco_core::convert::dota_to_coco(Path::new(label_dir), categories, &image_dims)
            .map_err(|e| to_pyerr(e.into()))
            .and_then(|d| PyCOCO::without_image_dir(cls.py(), d))
    }

    /// Export the dataset to Open Images challenge CSV format.
    ///
    /// Writes ``ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf`` with coordinates
    /// normalized back to ``[0, 1]``. Note the column order — Open Images puts
    /// ``XMax`` before ``YMin``. When any annotation carries a score, a ``Score``
    /// column is inserted so detection files round-trip too.
    ///
    /// ``LabelName`` is written as the COCO category name. A dataset that was
    /// imported with ``class_descriptions`` therefore exports display names
    /// ("Beer") rather than the MIDs it came from ("/m/0cmf2").
    ///
    /// Parameters
    /// ----------
    /// output_csv : str
    ///     Path of the CSV file to write.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{'images': int, 'annotations': int, 'group_of': int, 'skipped_no_bbox': int}``
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If an image has zero or unknown dimensions — coordinates cannot be
    ///     normalized back to ``[0, 1]`` without them.
    ///
    /// Examples
    /// --------
    /// >>> coco = COCO("instances_val2017.json")
    /// >>> stats = coco.to_oid("boxes.csv")
    fn to_oid(slf: &Bound<'_, Self>, output_csv: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let inner = Self::synced(slf)?;
        let stats = hotcoco_core::convert::coco_to_oid(&inner.dataset, Path::new(output_csv))
            .map_err(|e| to_pyerr(e.into()))?;
        let dict = PyDict::new(py);
        dict.set_item("images", stats.images)?;
        dict.set_item("annotations", stats.annotations)?;
        dict.set_item("group_of", stats.group_of)?;
        dict.set_item("skipped_no_bbox", stats.skipped_no_bbox)?;
        Ok(dict.into_any().unbind())
    }

    /// Load an Open Images annotation CSV as a COCO dataset.
    ///
    /// Reads the full V6 layout and the challenge subset alike — columns are
    /// resolved by name, not position. ``IsGroupOf`` becomes the ``is_group_of``
    /// annotation field, which Open Images evaluation matches with IoA rather than
    /// IoU.
    ///
    /// Parameters
    /// ----------
    /// csv_path : str
    ///     Path to the annotations CSV (for example
    ///     ``challenge-2019-validation-detection-bbox.csv``).
    /// class_descriptions : str, optional
    ///     Path to ``class-descriptions-boxable.csv``. Resolves ``LabelName`` MIDs
    ///     such as ``/m/0cmf2`` to readable names such as ``Beer``. Without it,
    ///     category names remain MIDs.
    /// images_dir : str, optional
    ///     Directory of source images, used to denormalize coordinates into
    ///     pixels. Each image's size is read from its file header.
    ///
    /// Notes
    /// -----
    /// Open Images coordinates are normalized and the CSV does not record image
    /// sizes. Without ``images_dir``, boxes stay in ``[0, 1]`` against a 1x1 image.
    /// IoU and IoA are ratios of areas scaled identically on both axes, so Open
    /// Images AP is unchanged — but absolute areas, and therefore the
    /// small/medium/large ranges, are not meaningful in that mode.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A new ``COCO`` object containing the parsed dataset.
    ///
    /// Examples
    /// --------
    /// >>> gt = COCO.from_oid(
    /// ...     "challenge-2019-validation-detection-bbox.csv",
    /// ...     class_descriptions="class-descriptions-boxable.csv",
    /// ... )
    /// >>> dt = gt.load_res_oid("predictions.csv")
    /// >>> ev = COCOeval(gt, dt, "bbox", oid_style=True)
    /// >>> ev.run()
    #[classmethod]
    #[pyo3(signature = (csv_path, class_descriptions=None, images_dir=None))]
    fn from_oid(
        cls: &Bound<'_, PyType>,
        csv_path: &str,
        class_descriptions: Option<&str>,
        images_dir: Option<&str>,
    ) -> PyResult<PyCOCO> {
        let image_dims = match images_dir {
            Some(dir) => read_image_dims(cls.py(), dir)?,
            None => HashMap::new(),
        };

        hotcoco_core::convert::oid_to_coco(
            Path::new(csv_path),
            class_descriptions.map(Path::new),
            &image_dims,
        )
        .map_err(|e| to_pyerr(e.into()))
        .and_then(|d| PyCOCO::without_image_dir(cls.py(), d))
    }

    /// Load Open Images detections as a result ``COCO``, aligned to this dataset.
    ///
    /// The Open Images equivalent of :meth:`load_res`. Detections must land on the
    /// same image and category IDs as the ground truth, so ``ImageID`` is matched
    /// against image file-name stems and ``LabelName`` against category names —
    /// pass the same ``class_descriptions`` used to load the ground truth.
    ///
    /// A detection referencing an unknown image or category raises rather than
    /// being dropped: silently discarding detections moves recall, which is
    /// invisible once the metrics come out.
    ///
    /// Parameters
    /// ----------
    /// csv_path : str
    ///     Detection CSV with a ``Score`` column.
    /// class_descriptions : str, optional
    ///     Same file passed to :meth:`from_oid`, if any.
    ///
    /// Returns
    /// -------
    /// COCO
    ///     A result object suitable as the ``coco_dt`` argument to ``COCOeval``.
    ///
    /// Examples
    /// --------
    /// >>> gt = COCO.from_oid("boxes.csv")
    /// >>> dt = gt.load_res_oid("predictions.csv")
    #[pyo3(signature = (csv_path, class_descriptions=None))]
    fn load_res_oid(
        &mut self,
        py: Python<'_>,
        csv_path: &str,
        class_descriptions: Option<&str>,
    ) -> PyResult<PyCOCO> {
        let inner = self.live.get(py)?;
        let anns = hotcoco_core::convert::oid_results_to_anns(
            &inner.dataset,
            Path::new(csv_path),
            class_descriptions.map(Path::new),
        )
        .map_err(|e| to_pyerr(e.into()))?;

        inner
            .load_res_anns(anns)
            .map(PyCOCO::shared)
            .map_err(to_pyerr)
    }

    // pycocotools builds COCO objects by assignment — `coco = COCO();
    // coco.dataset = d; coco.createIndex()` — and torchmetrics' pycocotools
    // backend uses exactly that flow. `d` becomes the dict `dataset` returns,
    // so `coco.dataset is d` holds as it does there; `LiveDataset::assign` says
    // why it is not parsed here. A plain comment: PyO3 shows a setter's doc as
    // the property's, over the getter's.
    #[setter]
    fn set_dataset(&mut self, dataset: &Bound<'_, PyDict>) {
        self.live.assign(dataset);
    }

    /// Rebuild the index from ``dataset``, as pycocotools does.
    ///
    /// Every method reads an edit to ``dataset`` back on its own, so this is
    /// needed only for an edit made through a reference kept from before the
    /// last call. Raises ``ValueError`` naming the record and the field for a
    /// dict that cannot be read.
    fn create_index(&mut self, py: Python<'_>) -> PyResult<()> {
        self.live.reindex(py)
    }

    #[pyo3(name = "createIndex")]
    fn create_index_camel(&mut self, py: Python<'_>) -> PyResult<()> {
        self.create_index(py)
    }

    /// Edit annotations that are already loaded, matched by ``id``, keeping
    /// the indices current.
    ///
    /// Each dict is merged into the annotation with the same ``id``: the keys
    /// you pass are set, every other field keeps its value, and a key outside
    /// the COCO schema is a custom key. The targeted form of editing
    /// ``coco.dataset`` in place, which is the way to add or remove
    /// annotations or to drop a key and costs a read-back of the whole dict.
    /// An evaluator built before the edit keeps the annotations it was built
    /// with. The API reference for ``update_anns`` has the full contract.
    ///
    /// Parameters
    /// ----------
    /// anns : list of dict
    ///     Partial or whole annotation dicts, each with an ``id`` that is
    ///     already in the dataset.
    /// ids, area : array-like, keyword-only
    ///     The column form: ``area[i]`` is written to annotation ``ids[i]``, with no
    ///     dict per annotation. Pass either ``anns`` or ``ids``, not both.
    /// create : bool, keyword-only, default False
    ///     Allow a dict's schema-unknown key to create a new custom key on
    ///     an annotation that does not have it yet. Only with ``anns``.
    ///
    /// Raises
    /// ------
    /// KeyError
    ///     For a dict without an ``id``, ids the dataset does not have, or a
    ///     key that is neither a COCO field nor a custom key already on that
    ///     annotation when ``create`` is False — a misspelled schema field
    ///     (``"Area"``, ``"iscrowed"``) raises here instead of quietly
    ///     landing beside the field you meant to change. Nothing is written
    ///     in any of those cases.
    ///     ``TypeError`` and ``ValueError`` as the ``dataset`` setter raises.
    ///     ``TypeError`` for a mix of the two forms, and ``ValueError`` for
    ///     ``ids`` and ``area`` of different lengths or an id that is negative
    ///     or fractional.
    ///
    /// Examples
    /// --------
    /// >>> coco.update_anns([{"id": ann["id"], "area": mask.area(coco.ann_to_rle(ann))}
    /// ...                   for ann in coco.dataset["annotations"]])
    #[pyo3(signature = (anns=None, *, create=false, ids=None, area=None))]
    fn update_anns(
        &mut self,
        py: Python<'_>,
        anns: Option<&Bound<'_, PyList>>,
        create: bool,
        ids: Option<&Bound<'_, PyAny>>,
        area: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        match (anns, ids) {
            (Some(_), Some(_)) => Err(pyo3::exceptions::PyTypeError::new_err(
                "update_anns: pass either a list of dicts or ids= with columns, not both",
            )),
            (None, None) => Err(pyo3::exceptions::PyTypeError::new_err(
                "update_anns: pass a list of dicts, or ids= with a column such as area=",
            )),
            (Some(anns), None) => {
                if area.is_some() {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "update_anns: area= goes with ids=, not with a list of dicts",
                    ));
                }
                self.live.edit(py, |inner| {
                    let updated = Self::merged_from_dicts(inner, anns, create)?;
                    // A shared dataset is copied on its first edit; an empty edit is none.
                    if updated.is_empty() {
                        return Ok(Vec::new());
                    }
                    let ids = updated.iter().map(|ann| ann.id).collect();
                    Arc::make_mut(inner)
                        .update_anns(updated)
                        .map_err(to_pyerr)?;
                    Ok(ids)
                })
            }
            (None, Some(ids)) => {
                if create {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "update_anns: create= goes with a list of dicts, not with ids=",
                    ));
                }
                let (ids, area) = area_column(ids, area)?;
                self.live.edit(py, |inner| {
                    // A shared dataset is checked before `make_mut` copies it, so
                    // it is not copied just to fail.
                    if Arc::get_mut(inner).is_none() {
                        inner.check_ann_ids(&ids).map_err(to_pyerr)?;
                    }
                    if ids.is_empty() {
                        return Ok(Vec::new());
                    }
                    Arc::make_mut(inner)
                        .update_ann_areas(&ids, &area)
                        .map_err(to_pyerr)?;
                    Ok(ids)
                })
            }
        }
    }

    /// Warnings collected while loading and indexing this dataset.
    ///
    /// Each entry was also printed to stderr at the moment it arose; this
    /// property exists for notebooks and servers where stderr is invisible.
    /// An empty list means the load was clean.
    #[getter]
    fn load_warnings(&mut self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.live.load_warnings(py)
    }

    /// The dataset as plain dicts: ``{"images": [...], "annotations": [...],
    /// "categories": [...]}`` — the same dict on every access, as in
    /// pycocotools, and the one assigned to ``dataset`` if there was one.
    ///
    /// Edit it in place as pycocotools code does: append an annotation, change
    /// a field, delete an image. The next call that needs the data —
    /// ``getAnnIds``, ``COCOeval(...)``, ``save`` — reads the dict back first,
    /// and ``createIndex()`` reads it back at once, which an edit made through
    /// a reference kept from before the last call needs. The read-back costs
    /// one parse of the dict; a bad edit raises there what assigning the dict
    /// raises. For a field edit by id, :meth:`update_anns` skips the parse.
    #[getter]
    fn dataset(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.live.dict(py)
    }

    /// Image id to its dict, as pycocotools' attribute. Built on the first
    /// read and the same object until the dataset changes, as the other index
    /// maps are; an edit to it is not read back.
    #[getter]
    fn imgs(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.live.index_map(py, live::IndexMap::Imgs, |inner| {
            let dict = PyDict::new(py);
            for img in &inner.dataset.images {
                dict.set_item(img.id, image_to_py(py, img)?)?;
            }
            Ok(dict.into_any().unbind())
        })
    }

    /// Annotation id to its dict, as pycocotools' attribute. Built on the
    /// first read and the same object until the dataset changes, as the other
    /// index maps are; an edit to it is not read back.
    #[getter]
    fn anns(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.live.index_map(py, live::IndexMap::Anns, |inner| {
            let dict = PyDict::new(py);
            for ann in &inner.dataset.annotations {
                dict.set_item(ann.id, annotation_to_py(py, ann)?)?;
            }
            Ok(dict.into_any().unbind())
        })
    }

    /// The index maps pycocotools and lvis-api build beside ``anns``:
    ///
    /// - ``imgToAnns`` (lvis-api: ``img_ann_map``): image id to that image's
    ///   annotation dicts, in dataset order. Every image has an entry, so one
    ///   with no annotations reads as ``[]``.
    /// - ``catToImgs`` (lvis-api: ``cat_img_map``): category id to the image
    ///   id of each of its annotations, in dataset order, so an image appears
    ///   once per annotation.
    ///
    /// Both are a ``defaultdict(list)``, built on the first read and kept
    /// until the dataset changes: an edit to ``dataset``, ``update_anns``, or
    /// ``createIndex()`` drops them, and the next read builds new ones.
    ///
    /// They are looked up here, after ordinary attribute lookup fails, and not
    /// declared as properties, because MMDetection's ``COCO`` subclass assigns
    /// ``self.img_ann_map = self.imgToAnns`` and a read-only property would
    /// refuse that.
    fn __getattr__(&mut self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let which = match name {
            "imgToAnns" | "img_ann_map" => live::IndexMap::ImageToAnns,
            "catToImgs" | "cat_img_map" => live::IndexMap::CategoryToImages,
            _ => {
                return Err(pyo3::exceptions::PyAttributeError::new_err(format!(
                    "'COCO' object has no attribute '{name}'"
                )));
            }
        };
        self.live.index_map(py, which, |inner| {
            let map = default_list_dict(py)?;
            if matches!(which, live::IndexMap::ImageToAnns) {
                for img in &inner.dataset.images {
                    map.set_item(img.id, PyList::empty(py))?;
                }
                for ann in &inner.dataset.annotations {
                    map.get_item(ann.image_id)?
                        .call_method1("append", (annotation_to_py(py, ann)?,))?;
                }
            } else {
                for ann in &inner.dataset.annotations {
                    map.get_item(ann.category_id)?
                        .call_method1("append", (ann.image_id,))?;
                }
            }
            Ok(map.unbind())
        })
    }

    /// Takes and ignores the constructor's arguments, which ``__new__`` has
    /// already read: a subclass that overrides ``__init__`` and calls
    /// ``super().__init__(annotation_file=...)``, as MMDetection's wrapper
    /// does, would otherwise reach ``object.__init__``, which refuses them.
    #[pyo3(signature = (*_args, **_kwargs))]
    fn __init__(
        _slf: &Bound<'_, Self>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) {
    }

    /// Pickle and ``copy.deepcopy``: an empty object of the same class, then
    /// the dataset as a plain dict, read back the way ``COCO(dict)`` reads it.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let (dataset, capped, image_dir) = {
            let mut this = slf.borrow_mut();
            let inner = this.live.get(py)?;
            (
                live::dataset_to_py(py, &inner.dataset)?,
                inner.is_per_image_capped(),
                this.image_dir.clone(),
            )
        };
        // What a Python subclass stored on the instance; the base class has
        // no `__dict__`.
        let attrs = slf.getattr("__dict__").ok();
        let newobj = py.import("copyreg")?.getattr("__newobj__")?;
        Ok((
            newobj,
            (slf.get_type(),),
            (dataset, capped, image_dir, attrs),
        )
            .into_pyobject(py)?
            .into_any())
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        type State<'py> = (
            Bound<'py, PyDict>,
            bool,
            Option<String>,
            Option<Bound<'py, PyDict>>,
        );
        let (dataset, capped, image_dir, attrs): State<'_> = state.extract()?;
        let mut inner = Arc::new(hotcoco_core::COCO::from_dataset(py_to_dataset(&dataset)?));
        if capped {
            inner = inner.cap_detections_per_image_shared(None);
        }
        {
            let mut this = slf.borrow_mut();
            this.live = live::LiveDataset::new(inner);
            this.image_dir = image_dir;
        }
        if let Some(attrs) = attrs {
            slf.getattr("__dict__")?.call_method1("update", (attrs,))?;
        }
        Ok(())
    }

    /// Category id to its dict, as pycocotools' attribute. Built on the first
    /// read and the same object until the dataset changes, as the other index
    /// maps are; an edit to it is not read back.
    #[getter]
    fn cats(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.live.index_map(py, live::IndexMap::Cats, |inner| {
            let dict = PyDict::new(py);
            for cat in &inner.dataset.categories {
                dict.set_item(cat.id, category_to_py(py, cat)?)?;
            }
            Ok(dict.into_any().unbind())
        })
    }

    /// Launch an interactive dataset browser.
    ///
    /// Defined here rather than on a Python subclass so that every ``COCO``
    /// this class hands back — ``load_res``, ``filter``, ``split``, ``sample``,
    /// ``merge`` — carries the full API. A Python-side subclass could not
    /// survive those methods: PyO3 constructs the base class.
    ///
    /// Parameters
    /// ----------
    /// image_dir : str, optional
    ///     Root directory for image files. Overrides ``self.image_dir``.
    /// dt : COCO or str, optional
    ///     Detection results to overlay. Pass a COCO object (from
    ///     ``self.load_res()``) or a path string (auto-loaded).
    /// iou_type : str
    ///     Evaluation type: ``"bbox"``, ``"segm"``, or ``"keypoints"``
    ///     (default ``"bbox"``). Only used when ``dt`` is provided.
    /// iou_thr : float
    ///     Initial IoU threshold for TP/FP classification (default 0.5).
    ///     Sets the starting position of the browser's IoU slider, which
    ///     snaps it to the slider's 0.50-0.95 range in steps of 0.05.
    /// eval : COCOeval, optional
    ///     Pre-computed COCOeval (must have ``evaluate()`` called).
    ///     When provided, ``iou_type`` is ignored.
    /// slices : dict or str, optional
    ///     Image subsets for sliced browsing. Pass a dict mapping slice
    ///     names to image ID lists, or a path to a JSON file.
    /// batch_size : int
    ///     Number of images loaded per batch (default 12).
    /// port : int
    ///     Local server port (default 7860).
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``image_dir`` is ``None`` and ``self.image_dir`` is also ``None``.
    /// ImportError
    ///     If browse dependencies are not installed
    ///     (``pip install hotcoco[browse]``).
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(self, image_dir=None, dt=None, iou_type='bbox', iou_thr=0.5, \
                          eval=None, slices=None, batch_size=12, port=7860)"
    )]
    fn browse(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        // The implementation lives in Python (`hotcoco.browse.browse_coco`):
        // it drives a web server, Jupyter display, and matplotlib — Python's
        // half of the project. Arguments pass through verbatim, so the
        // signature above is documentation and the Python function is the
        // arbiter (it raises `TypeError` for anything unexpected).
        let py = slf.py();
        let func = py.import("hotcoco.browse")?.getattr("browse_coco")?;
        let mut all_args: Vec<Py<PyAny>> = vec![slf.as_any().clone().unbind()];
        all_args.extend(args.iter().map(pyo3::Bound::unbind));
        func.call(PyTuple::new(py, all_args)?, kwargs)?;
        Ok(())
    }
}

/// `update_anns`'s dict form, kept out of `#[pymethods]`.
impl PyCOCO {
    /// The annotations `anns` edits, each merged into a copy of the stored
    /// one, so a bad value further down the list leaves the dataset
    /// untouched; every unknown id is raised at once, as the core reports them.
    fn merged_from_dicts(
        inner: &hotcoco_core::COCO,
        anns: &Bound<'_, PyList>,
        create: bool,
    ) -> PyResult<Vec<Annotation>> {
        // An unknown id is collected, not raised, so all of them are named.
        let edits = dict_list(anns, "anns", |dict| {
            let py = dict.py();
            let Some(id) = dict.get_item(pyo3::intern!(py, "id"))? else {
                return Err(pyo3::exceptions::PyKeyError::new_err(
                    "every annotation passed to update_anns() needs an 'id'",
                ));
            };
            let id: u64 =
                convert::extract_int(&id).map_err(|e| convert::field_error(py, "field 'id'", e))?;
            let Some(mut ann) = inner.get_ann(id).cloned() else {
                return Ok(Err(id));
            };
            merge_ann_dict_checked(&mut ann, dict, create)?;
            Ok(Ok(ann))
        })?;
        let mut updated = Vec::with_capacity(edits.len());
        let mut missing = Vec::new();
        for edit in edits {
            match edit {
                Ok(ann) => updated.push(ann),
                Err(id) => missing.push(id),
            }
        }
        if !missing.is_empty() {
            return Err(to_pyerr(hotcoco_core::Error::UnknownAnnIds(missing)));
        }
        Ok(updated)
    }
}

/// The `ids=` / `area=` columns of `update_anns`, read and checked to be the
/// same length.
fn area_column(
    ids: &Bound<'_, PyAny>,
    area: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<u64>, Vec<f64>)> {
    let ids = convert::u64_vec(ids, "ids")?;
    let Some(area) = area else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "update_anns: ids= needs a column to write, such as area=",
        ));
    };
    let area = convert::f64_vec(area, "area")?;
    if area.len() != ids.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "update_anns: area has {} entries but ids has {}",
            area.len(),
            ids.len()
        )));
    }
    Ok((ids, area))
}

/// The `TypeError` for `segmentation=` with detections that are not an array:
/// a file or a list of dicts carries its own masks.
fn segmentation_needs_array(what: &str) -> PyErr {
    pyo3::exceptions::PyTypeError::new_err(format!(
        "{what}: segmentation goes with a detection array; dicts carry their own"
    ))
}

/// Detections from the array `load_res` accepts: any integer or float dtype
/// ([`convert::NUMERIC_KINDS`]), `float32` as detectors emit it included,
/// shape `(N, 6)` or `(N, 7)`, columns
/// `[image_id, x, y, w, h, score[, category_id]]` — the pycocotools
/// `loadNumpyAnnotations` convention. A six-column array has no category
/// column, so every row gets category 1, as in pycocotools. `segmentation`,
/// when given, holds one entry per row and is set on it. `None` when `obj`
/// is not such an array, so the caller names what it accepts instead.
/// An `(N, 6)` or `(N, 7)` array of boxes as the columns `load_res` keeps,
/// refused as [`anns_from_array`] then `load_res_anns` refuse it: the same
/// checks in the same order, raising the same errors. `None` when `obj` is
/// not an array.
fn columns_from_array(
    gt: &Arc<hotcoco_core::COCO>,
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<Option<hotcoco_core::DetectionColumns>> {
    let Some(arr) =
        convert::contiguous_array::<f64, numpy::Ix2>(obj, what, convert::NUMERIC_KINDS)?
    else {
        return Ok(None);
    };
    let ncols = arr.shape()[1];
    let rows = arr.as_slice();
    // The rows are numpy's memory, read under the GIL, as `anns_from_rows`.
    hotcoco_core::DetectionColumns::check_rows(rows, ncols)
        .map_err(|e| convert::with_context(obj.py(), what, to_pyerr(e)))?;
    hotcoco_core::DetectionColumns::from_checked_rows(Arc::clone(gt), rows, ncols)
        .map(Some)
        .map_err(to_pyerr)
}

/// The one owner of the array form as records: `load_res` and
/// `StreamingEval.update` both read it here. [`columns_from_array`] reads it
/// as columns, with the same checks.
fn anns_from_array(
    obj: &Bound<'_, PyAny>,
    what: &str,
    segmentation: Option<&Bound<'_, PyList>>,
) -> PyResult<Option<Vec<Annotation>>> {
    // Contiguous, so the rows are one slice for the core to read.
    let Some(arr) =
        convert::contiguous_array::<f64, numpy::Ix2>(obj, what, convert::NUMERIC_KINDS)?
    else {
        return Ok(None);
    };
    let ncols = arr.shape()[1];
    anns_from_rows(obj.py(), arr.as_slice(), ncols, what, segmentation).map(Some)
}

/// `rows` is the table flattened row-major, `ncols` wide.
fn anns_from_rows(
    py: Python<'_>,
    rows: &[f64],
    ncols: usize,
    what: &str,
    segmentation: Option<&Bound<'_, PyList>>,
) -> PyResult<Vec<Annotation>> {
    // The rows are numpy's memory, so they are read under the GIL — see the
    // GIL rule in `mask.rs`. The conversion is parallel on the thread pool
    // either way; only this thread holds the GIL.
    let mut anns = hotcoco_core::COCO::detections_from_rows(rows, ncols)
        .map_err(|e| convert::with_context(py, what, to_pyerr(e)))?;
    if let Some(segs) = segmentation {
        if segs.len() != anns.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{what}: segmentation has {} entries for {} rows",
                segs.len(),
                anns.len()
            )));
        }
        for (i, (ann, seg)) in anns.iter_mut().zip(segs).enumerate() {
            ann.segmentation = Some(convert::segmentation_at(&seg, i)?);
        }
    }
    Ok(anns)
}

// ---------------------------------------------------------------------------
// Params
// ---------------------------------------------------------------------------

#[doc = "Evaluation parameters controlling IoU thresholds, area ranges, and max detections.

Attribute reads return **copies**: ``p.max_dets.append(200)`` appends to a
temporary list and is a silent no-op. Assign the whole attribute instead —
``p.max_dets = [1, 10, 100, 200]`` — the same way for every list-valued field
and its camelCase alias (``p.maxDets``, ``p.iouThrs``, ...). ``ev.params``
itself is a live object: assigning to its attributes configures the run."]
#[pyclass(name = "Params", module = "hotcoco", from_py_object)]
#[derive(Clone)]
struct PyParams {
    inner: hotcoco_core::Params,
}

#[pymethods]
impl PyParams {
    #[new]
    #[pyo3(signature = (iou_type="bbox"))]
    fn new(iou_type: &str) -> PyResult<Self> {
        let iou = parse_iou_type(iou_type)?;
        Ok(PyParams {
            inner: hotcoco_core::Params::new(iou),
        })
    }

    /// Pickle and ``copy.deepcopy``, which torchvision's and Detectron2's
    /// evaluators run on ``params``: a default object for the same
    /// ``iou_type``, then every field.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.borrow();
        let p = &this.inner;
        let state = PyDict::new(py);
        state.set_item("img_ids", &p.img_ids)?;
        state.set_item("cat_ids", &p.cat_ids)?;
        state.set_item("iou_thrs", &p.iou_thrs)?;
        state.set_item("rec_thrs", &p.rec_thrs)?;
        state.set_item("max_dets", &p.max_dets)?;
        let ranges: Vec<(&str, [f64; 2])> = p
            .area_ranges
            .iter()
            .map(|ar| (ar.label.as_str(), ar.range))
            .collect();
        state.set_item("area_ranges", ranges)?;
        state.set_item("use_cats", p.use_cats)?;
        state.set_item("kpt_oks_sigmas", &p.kpt_oks_sigmas)?;
        state.set_item("expand_dt", p.expand_dt)?;
        Ok((slf.get_type(), (p.iou_type.to_string(),), state)
            .into_pyobject(py)?
            .into_any())
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        /// A field of the pickled state; a pickle from a build without the
        /// field leaves the default.
        fn field<'py, T: FromPyObjectOwned<'py>>(
            state: &Bound<'py, PyDict>,
            key: &str,
            slot: &mut T,
        ) -> PyResult<()> {
            if let Some(value) = state.get_item(key)? {
                *slot = value.extract().map_err(Into::into)?;
            }
            Ok(())
        }
        let p = &mut self.inner;
        field(state, "img_ids", &mut p.img_ids)?;
        field(state, "cat_ids", &mut p.cat_ids)?;
        field(state, "iou_thrs", &mut p.iou_thrs)?;
        field(state, "rec_thrs", &mut p.rec_thrs)?;
        field(state, "max_dets", &mut p.max_dets)?;
        field(state, "use_cats", &mut p.use_cats)?;
        field(state, "kpt_oks_sigmas", &mut p.kpt_oks_sigmas)?;
        field(state, "expand_dt", &mut p.expand_dt)?;
        let mut ranges: Vec<(String, [f64; 2])> = Vec::new();
        if state.contains("area_ranges")? {
            field(state, "area_ranges", &mut ranges)?;
            p.area_ranges = ranges
                .into_iter()
                .map(|(label, range)| hotcoco_core::AreaRange { label, range })
                .collect();
        }
        Ok(())
    }

    #[getter]
    fn iou_type(&self) -> String {
        self.inner.iou_type.to_string()
    }

    #[setter]
    fn set_iou_type(&mut self, val: &str) -> PyResult<()> {
        self.inner.iou_type = parse_iou_type(val)?;
        Ok(())
    }

    #[getter]
    fn img_ids(&self) -> Vec<u64> {
        self.inner.img_ids.clone()
    }
    #[setter]
    fn set_img_ids(&mut self, val: Vec<u64>) {
        self.inner.img_ids = val;
    }
    #[getter]
    fn cat_ids(&self) -> Vec<u64> {
        self.inner.cat_ids.clone()
    }
    #[setter]
    fn set_cat_ids(&mut self, val: Vec<u64>) {
        self.inner.cat_ids = val;
    }
    #[getter]
    fn iou_thrs(&self) -> Vec<f64> {
        self.inner.iou_thrs.clone()
    }
    #[setter]
    fn set_iou_thrs(&mut self, val: Vec<f64>) {
        self.inner.iou_thrs = val;
    }
    #[getter]
    fn rec_thrs(&self) -> Vec<f64> {
        self.inner.rec_thrs.clone()
    }
    #[setter]
    fn set_rec_thrs(&mut self, val: Vec<f64>) {
        self.inner.rec_thrs = val;
    }
    #[getter]
    fn max_dets(&self) -> Vec<usize> {
        self.inner.max_dets.clone()
    }
    #[setter]
    fn set_max_dets(&mut self, val: Vec<usize>) {
        self.inner.max_dets = val;
    }
    #[getter]
    fn area_rng(&self) -> Vec<[f64; 2]> {
        self.inner.area_ranges.iter().map(|ar| ar.range).collect()
    }
    #[setter]
    fn set_area_rng(&mut self, val: Vec<[f64; 2]>) {
        // Preserve existing labels when lengths match; otherwise use empty string labels.
        let existing: Vec<String> = self
            .inner
            .area_ranges
            .iter()
            .map(|ar| ar.label.clone())
            .collect();
        self.inner.area_ranges = val
            .into_iter()
            .enumerate()
            .map(|(i, range)| hotcoco_core::AreaRange {
                label: existing.get(i).cloned().unwrap_or_default(),
                range,
            })
            .collect();
    }
    #[getter]
    fn area_rng_lbl(&self) -> Vec<String> {
        self.inner
            .area_ranges
            .iter()
            .map(|ar| ar.label.clone())
            .collect()
    }
    #[setter]
    fn set_area_rng_lbl(&mut self, val: Vec<String>) {
        // Preserve existing ranges when lengths match; otherwise use zero ranges.
        let existing: Vec<[f64; 2]> = self.inner.area_ranges.iter().map(|ar| ar.range).collect();
        self.inner.area_ranges = val
            .into_iter()
            .enumerate()
            .map(|(i, label)| hotcoco_core::AreaRange {
                label,
                range: existing.get(i).copied().unwrap_or([0.0, 0.0]),
            })
            .collect();
    }
    #[getter]
    fn use_cats(&self) -> bool {
        self.inner.use_cats
    }
    #[setter]
    fn set_use_cats(&mut self, val: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.use_cats = convert::extract_flag(val)?;
        Ok(())
    }
    #[getter]
    fn expand_dt(&self) -> bool {
        self.inner.expand_dt
    }
    #[setter]
    fn set_expand_dt(&mut self, val: bool) {
        self.inner.expand_dt = val;
    }
    #[getter]
    fn kpt_oks_sigmas(&self) -> Vec<f64> {
        self.inner.kpt_oks_sigmas.clone()
    }
    #[setter]
    fn set_kpt_oks_sigmas(&mut self, val: Vec<f64>) {
        self.inner.kpt_oks_sigmas = val;
    }

    // ---- camelCase aliases for pycocotools compatibility ----
    // PyO3 doesn't support macros or multiple #[getter] attrs on one method,
    // so each alias forwards manually.
    #[getter(iouType)]
    fn iou_type_camel(&self) -> String {
        self.iou_type()
    }
    #[setter(iouType)]
    fn set_iou_type_camel(&mut self, val: &str) -> PyResult<()> {
        self.set_iou_type(val)
    }
    #[getter(imgIds)]
    fn img_ids_camel(&self) -> Vec<u64> {
        self.img_ids()
    }
    #[setter(imgIds)]
    fn set_img_ids_camel(&mut self, val: Vec<u64>) {
        self.set_img_ids(val);
    }
    #[getter(catIds)]
    fn cat_ids_camel(&self) -> Vec<u64> {
        self.cat_ids()
    }
    #[setter(catIds)]
    fn set_cat_ids_camel(&mut self, val: Vec<u64>) {
        self.set_cat_ids(val);
    }
    /// pycocotools' name and type: a numpy ``float64`` array, so
    /// ``np.where(0.5 == params.iouThrs)`` works. ``iou_thrs`` is the list.
    /// Read-only, since it is a copy: an edit in place would change nothing.
    #[getter(iouThrs)]
    fn iou_thrs_camel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        read_only_array(py, &self.inner.iou_thrs)
    }
    #[setter(iouThrs)]
    fn set_iou_thrs_camel(&mut self, val: Vec<f64>) {
        self.set_iou_thrs(val);
    }
    /// pycocotools' name and type: a numpy ``float64`` array. ``rec_thrs`` is
    /// the list. Read-only, as ``iouThrs`` is.
    #[getter(recThrs)]
    fn rec_thrs_camel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        read_only_array(py, &self.inner.rec_thrs)
    }
    #[setter(recThrs)]
    fn set_rec_thrs_camel(&mut self, val: Vec<f64>) {
        self.set_rec_thrs(val);
    }
    #[getter(maxDets)]
    fn max_dets_camel(&self) -> Vec<usize> {
        self.max_dets()
    }
    #[setter(maxDets)]
    fn set_max_dets_camel(&mut self, val: Vec<usize>) {
        self.set_max_dets(val);
    }
    #[getter(areaRng)]
    fn area_rng_camel(&self) -> Vec<[f64; 2]> {
        self.area_rng()
    }
    #[setter(areaRng)]
    fn set_area_rng_camel(&mut self, val: Vec<[f64; 2]>) {
        self.set_area_rng(val);
    }
    #[getter(areaRngLbl)]
    fn area_rng_lbl_camel(&self) -> Vec<String> {
        self.area_rng_lbl()
    }
    #[setter(areaRngLbl)]
    fn set_area_rng_lbl_camel(&mut self, val: Vec<String>) {
        self.set_area_rng_lbl(val);
    }
    #[getter(useCats)]
    fn use_cats_camel(&self) -> bool {
        self.use_cats()
    }
    #[setter(useCats)]
    fn set_use_cats_camel(&mut self, val: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_use_cats(val)
    }
}

/// A `float64` copy of `values` that refuses an edit in place. `params`
/// hands out copies, so `params.iouThrs[0] = 0.4` changed nothing and said
/// nothing; read-only, it raises numpy's `ValueError`.
fn read_only_array<'py>(
    py: Python<'py>,
    values: &[f64],
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let array = numpy::PyArray1::from_slice(py, values);
    // `setflags(write=False)`, positionally.
    array.call_method1(pyo3::intern!(py, "setflags"), (false,))?;
    Ok(array)
}

pub(crate) fn parse_iou_type(s: &str) -> PyResult<hotcoco_core::IouType> {
    s.parse::<hotcoco_core::IouType>()
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

// ---------------------------------------------------------------------------
// Hierarchy
// ---------------------------------------------------------------------------

#[doc = "Category hierarchy for Open Images evaluation.

Supports three construction methods:

- ``Hierarchy.from_parent_map({child_id: parent_id, ...})`` — explicit parent→child mapping.
- ``Hierarchy.from_file(\"hierarchy.json\", label_to_id={...})`` — parse OID hierarchy JSON.
- ``Hierarchy.from_dict(tree_dict, label_to_id={...})`` — from a Python dict (OID format).

Example::

    from hotcoco import COCO, COCOeval, Hierarchy

    label_to_id = {cat[\"name\"]: cat[\"id\"] for cat in coco_gt.dataset[\"categories\"]}
    h = Hierarchy.from_file(\"bbox_labels_600_hierarchy.json\", label_to_id=label_to_id)
    ev = COCOeval(coco_gt, coco_dt, \"bbox\", oid_style=True, hierarchy=h)
    ev.run()
"]
#[pyclass(name = "Hierarchy", from_py_object)]
#[derive(Clone)]
struct PyHierarchy {
    inner: hotcoco_core::Hierarchy,
}

#[pymethods]
impl PyHierarchy {
    /// Build from a parent map: ``{child_id: parent_id, ...}``
    #[staticmethod]
    fn from_parent_map(parent_map: HashMap<u64, u64>) -> Self {
        Self {
            inner: hotcoco_core::Hierarchy::from_parent_map(parent_map),
        }
    }

    /// Parse an Open Images hierarchy JSON file.
    ///
    /// A class listed under several parents has all of them. The outermost
    /// node, "Entity" in the files Open Images ships, only holds the classes
    /// together: it is an ancestor only when ``label_to_id`` names it.
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path to the OID hierarchy JSON file (``LabelName``/``Subcategory`` format).
    /// label_to_id : dict, optional
    ///     Maps OID label strings such as ``"/m/dog"`` to category IDs.
    ///     If ``None``, all labels get virtual node IDs.
    #[staticmethod]
    #[pyo3(signature = (path, label_to_id=None))]
    fn from_file(path: &str, label_to_id: Option<HashMap<String, u64>>) -> PyResult<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| {
            to_pyerr(hotcoco_core::Error::io(
                e,
                format_args!("cannot read {path}"),
            ))
        })?;
        let map = label_to_id.unwrap_or_default();
        let inner = hotcoco_core::Hierarchy::from_oid_json(&json, &map).map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Build from a Python dict representing the OID hierarchy tree.
    ///
    /// Parameters
    /// ----------
    /// tree_dict : dict
    ///     Dict with ``"LabelName"`` and ``"Subcategory"`` keys (the OID format).
    /// label_to_id : dict, optional
    ///     Maps OID label strings to category IDs.
    #[staticmethod]
    #[pyo3(signature = (tree_dict, label_to_id=None))]
    fn from_dict(
        py: Python<'_>,
        tree_dict: &Bound<'_, PyDict>,
        label_to_id: Option<HashMap<String, u64>>,
    ) -> PyResult<Self> {
        let json_mod = py.import("json")?;
        let json_str = json_mod
            .call_method1("dumps", (tree_dict,))?
            .cast_into::<PyString>()?;
        let map = label_to_id.unwrap_or_default();
        let inner =
            hotcoco_core::Hierarchy::from_oid_json(json_str.to_str()?, &map).map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Get ancestors of a category (inclusive of self).
    fn ancestors(&self, cat_id: u64) -> Vec<u64> {
        self.inner.ancestors(cat_id).to_vec()
    }

    /// Get direct children of a category.
    fn children(&self, cat_id: u64) -> Vec<u64> {
        self.inner.children(cat_id).to_vec()
    }

    /// Get the parent of a category, or ``None`` if root. For a category with
    /// several, the first: ``ancestors`` has them all.
    fn parent(&self, cat_id: u64) -> Option<u64> {
        self.inner.parent(cat_id)
    }
}

// ---------------------------------------------------------------------------
// COCOeval
// ---------------------------------------------------------------------------

#[doc = "COCO evaluation engine.

Computes AP and AR metrics for bbox, segmentation, and keypoint predictions.
Also supports LVIS federated evaluation via ``lvis_style=True`` and
Open Images evaluation via ``oid_style=True``.

Standard COCO workflow::

    ev = COCOeval(coco_gt, coco_dt, \"bbox\")
    ev.evaluate()    # per-image IoU matching
    ev.accumulate()  # aggregate into precision/recall curves
    ev.summarize()   # print + store the 12 summary metrics in ev.stats

LVIS workflow::

    ev = COCOeval(coco_gt, coco_dt, \"segm\", lvis_style=True)
    ev.run()                    # evaluate + accumulate + summarize in one call
    results = ev.get_results()  # dict with 13 metrics: AP, APr, APc, APf, AR@300, ...

Open Images workflow::

    ev = COCOeval(coco_gt, coco_dt, \"bbox\", oid_style=True, hierarchy=h)
    ev.run()
    results = ev.results(per_class=True)  # dict with AP + per-class AP
"]
#[pyclass(name = "COCOeval", module = "hotcoco", subclass)]
struct PyCOCOeval {
    inner: hotcoco_core::COCOeval,
    /// The `params` object handed to Python, held so every access returns the
    /// *same* object — `E.params.imgIds = [...]` (pycocotools' canonical idiom,
    /// used in its own demo) must configure the run, not mutate a temporary.
    /// `with_params` copies this object's state into `inner` before evaluation.
    params: Py<PyParams>,
    /// Cache for the `.eval` dict built by `get_eval` — pycocotools exposes
    /// `.eval` as an O(1) plain-attribute read, so rebuilding it (cloning the
    /// precision/recall/scores arrays, ~7.8MB each on val2017) on every access
    /// would be needlessly expensive. Invalidated by `evaluate()`,
    /// `accumulate()`, and `run()` — the only methods that change what
    /// `self.inner.accumulated()` returns.
    eval_cache: Option<Py<PyAny>>,
    /// The `params` object in force when `accumulate()` last ran — what
    /// `eval['params']` holds, by reference, the way pycocotools stores
    /// `self.params` into `self.eval`.
    eval_params: Option<Py<PyParams>>,
    /// A value assigned to `stats`, which pycocotools keeps as a plain
    /// attribute: Detectron2's `COCOevalMaxDets.summarize` computes its own
    /// summary and stores it there. Dropped by the next `evaluate()`,
    /// `accumulate()`, or `summarize()`, whose results replace it.
    assigned_stats: Option<Py<PyAny>>,
}

impl PyCOCOeval {
    /// Wrap a core evaluator: a fresh `params` object mirroring its state and
    /// no cached `.eval`. The one place the cache-reset invariant is spelled.
    fn from_inner(py: Python<'_>, inner: hotcoco_core::COCOeval) -> PyResult<Self> {
        let params = Py::new(
            py,
            PyParams {
                inner: inner.params.clone(),
            },
        )?;
        Ok(PyCOCOeval {
            inner,
            params,
            eval_cache: None,
            assigned_stats: None,
            eval_params: None,
        })
    }

    /// Run `f` against the evaluator with `ev.params` reconciled on both sides:
    /// pull the Python-visible `Params` in, run, push the result back.
    ///
    /// **Every method that reads `params` — drivers, provenance, results, and
    /// the standalone analysis methods alike — must go through here**; a method
    /// that skips the sync silently ignores `ev.params` mutations. The push-back
    /// matters too: `evaluate()` resolves empty `img_ids`/`cat_ids` to the whole
    /// dataset and sorts them, and pycocotools likewise leaves the resolved
    /// lists on `params`, so a caller reading `ev.params.imgIds` afterwards sees
    /// what actually ran.
    fn with_params<R>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut hotcoco_core::COCOeval) -> R,
    ) -> R {
        self.inner.params.clone_from(&self.params.borrow(py).inner);
        let out = f(&mut self.inner);
        self.params
            .borrow_mut(py)
            .inner
            .clone_from(&self.inner.params);
        out
    }

    /// Why the last `accumulate()` does not describe the current run, when
    /// there is one and it does not: core's `check_accumulated()` reason, for
    /// the warning `summarize()` and `summary_lines()` give before reporting
    /// it anyway, as pycocotools does.
    fn retired_reason(&mut self, py: Python<'_>) -> Option<String> {
        self.inner.accumulated()?;
        self.with_params(py, |ev| ev.check_accumulated())
            .err()
            .map(|e| e.to_string())
    }
}

#[pymethods]
impl PyCOCOeval {
    #[new]
    #[pyo3(signature = (coco_gt=None, coco_dt=None, iou_type=None, lvis_style=false, oid_style=false, hierarchy=None, **kwargs))]
    fn new(
        coco_gt: Option<Bound<'_, PyCOCO>>,
        coco_dt: Option<Bound<'_, PyCOCO>>,
        iou_type: Option<String>,
        lvis_style: bool,
        oid_style: bool,
        hierarchy: Option<&PyHierarchy>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        // pycocotools spells the constructor keywords `cocoGt` / `cocoDt` /
        // `iouType`, and consumers pass them that way — torchmetrics' backend
        // calls `COCOeval(gt, dt, iouType=...)`; found by the 1.0
        // third-party-consumer smoke test. Accept either spelling, reject
        // anything else.
        let mut coco_gt = coco_gt;
        let mut coco_dt = coco_dt;
        let mut iou_type = iou_type;
        if let Some(kw) = kwargs {
            for (key, value) in kw.iter() {
                let key: String = key.extract()?;
                match key.as_str() {
                    "cocoGt" if coco_gt.is_none() => coco_gt = Some(value.extract()?),
                    "cocoDt" if coco_dt.is_none() => coco_dt = Some(value.extract()?),
                    "iouType" if iou_type.is_none() => iou_type = Some(value.extract()?),
                    "cocoGt" | "cocoDt" | "iouType" => {
                        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                            "COCOeval() got '{key}' and its snake_case form — pass one"
                        )));
                    }
                    _ => {
                        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                            "COCOeval() got an unexpected keyword argument '{key}'"
                        )));
                    }
                }
            }
        }
        let (coco_gt, coco_dt) = match (coco_gt, coco_dt) {
            (Some(gt), Some(dt)) => (gt, dt),
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "COCOeval() requires ground truth and detections (coco_gt/cocoGt, coco_dt/cocoDt)",
                ));
            }
        };
        let iou_type = iou_type.ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(
                "COCOeval() requires iou_type (or pycocotools' iouType)",
            )
        })?;

        if oid_style && lvis_style {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot use both oid_style and lvis_style",
            ));
        }

        let iou = parse_iou_type(&iou_type)?;
        // Each dataset is read back on its own borrow: `COCOeval(coco, coco)` is
        // one object twice.
        let gt = PyCOCO::synced(&coco_gt)?;
        // A COCO-mode evaluation of a results set `load_res` kept as columns
        // reads the columns, and builds the records only if something other
        // than a box evaluation reads them.
        if !oid_style && !lvis_style {
            if let Some(columns) = PyCOCO::pending_columns(&coco_dt) {
                let inner = hotcoco_core::COCOeval::new_columns(gt, columns, iou);
                return Python::attach(|py| Self::from_inner(py, inner));
            }
        }
        let dt = PyCOCO::synced(&coco_dt)?;

        let inner = if oid_style {
            if iou != hotcoco_core::IouType::Bbox {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "OID evaluation only supports bbox IoU type",
                ));
            }
            hotcoco_core::COCOeval::new_oid(gt, dt, hierarchy.map(|h| h.inner.clone()))
        } else if lvis_style {
            hotcoco_core::COCOeval::new_lvis(gt, dt, iou)
        } else {
            hotcoco_core::COCOeval::new(gt, dt, iou)
        };
        Python::attach(|py| Self::from_inner(py, inner))
    }

    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        // Checked here, not in the constructor: `params.iouType` can change
        // in between, and only this sees the configuration that runs. A
        // configuration that cannot be evaluated is bad input, a `ValueError`
        // (pycocotools raises `KeyError` at the same point).
        self.with_params(py, |ev| py.detach(|| ev.evaluate()))
            .map_err(to_pyerr)?;
        self.eval_cache = None;
        self.assigned_stats = None;
        Ok(())
    }

    /// Takes and ignores the constructor's arguments, as ``COCO.__init__``
    /// does, so a subclass may override ``__init__`` and call up to it.
    /// Detectron2 and MMDetection both define ``COCOeval`` subclasses when
    /// their evaluation modules are imported.
    #[pyo3(signature = (*_args, **_kwargs))]
    fn __init__(
        _slf: &Bound<'_, Self>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) {
    }

    fn accumulate(&mut self, py: Python<'_>) -> PyResult<()> {
        if !self.inner.evaluated() {
            warn::<CallOrderWarning>(
                py,
                "accumulate() called before evaluate(). \
                 Call evaluate() first or the results will be empty.",
            )?;
        }
        let unevaluated = self.with_params(py, |ev| {
            py.detach(|| {
                ev.accumulate();
                ev.unevaluated_params()
            })
        });
        if !unevaluated.is_empty() {
            warn::<CallOrderWarning>(
                py,
                &format!(
                    "accumulate() was asked for params.{}, which evaluate() did not run. \
                     Those results are -1, and a larger max_dets reads the detections \
                     evaluate() kept. Call evaluate() again to compute them.",
                    unevaluated.join("; params.")
                ),
            )?;
        }
        self.eval_cache = None;
        self.assigned_stats = None;
        self.eval_params = Some(self.params.clone_ref(py));
        Ok(())
    }

    #[doc = "Compute and print the standard COCO metrics, populating ``stats``.

Emits a ``ReferenceDeviationWarning`` for each way the configuration departs
from the reference, and a ``CallOrderWarning`` when the last ``accumulate()``
does not describe the current run (a later ``evaluate()``, or ``params``
edited since). It still prints that accumulation, as pycocotools does."]
    fn summarize(&mut self, py: Python<'_>) -> PyResult<()> {
        self.assigned_stats = None;
        if self.inner.accumulated().is_none() {
            warn::<CallOrderWarning>(
                py,
                "summarize() called before accumulate(). \
                 Call evaluate() then accumulate() first.",
            )?;
        } else if let Some(reason) = self.retired_reason(py) {
            warn::<CallOrderWarning>(
                py,
                &format!(
                    "summarize() reports the last accumulate(), which does not describe \
                     the current run: {reason}."
                ),
            )?;
        }

        // The comparability warnings are real Python warnings, not the Rust
        // `summarize()`'s `eprintln!` — fd 2 bypasses `sys.stderr`, so that copy
        // is invisible in a Jupyter cell and uncatchable by
        // `warnings.catch_warnings`. Emitting here makes filters, -W flags, and
        // pytest.warns all work. `summary_deviations`, not `reference_deviations`:
        // the warnings describe the params the table below was accumulated under,
        // which a params edit after `accumulate()` does not move.
        let deviations = self.with_params(py, |ev| ev.summary_deviations());
        for w in &deviations {
            warn::<ReferenceDeviationWarning>(py, w)?;
        }

        // Through Python's `print` — see `print_lines`.
        let lines = self.with_params(py, hotcoco_core::COCOeval::summarize_lines);
        print_lines(py, &lines)
    }

    #[doc = "Return summary metric lines as a list of strings without printing.

Computes stats (populating ``ev.stats``) and returns each formatted line.
Use this instead of ``summarize()`` when you need to capture or restyle the output.

>>> lines = ev.summary_lines()
>>> for line in lines:
...     print(line)
"]
    fn summary_lines(&mut self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.assigned_stats = None;
        if self.inner.accumulated().is_none() {
            warn::<CallOrderWarning>(
                py,
                "summary_lines() called before accumulate(). \
                 Call evaluate() then accumulate() first.",
            )?;
        } else if let Some(reason) = self.retired_reason(py) {
            warn::<CallOrderWarning>(
                py,
                &format!(
                    "summary_lines() reports the last accumulate(), which does not describe \
                     the current run: {reason}."
                ),
            )?;
        }
        Ok(self.with_params(py, hotcoco_core::COCOeval::summarize_lines))
    }

    #[doc = "Run the full evaluation pipeline: evaluate → accumulate → summarize.

Equivalent to calling the three methods in sequence. Primarily used with
LVIS pipelines (Detectron2, MMDetection) that expect a single ``run()`` call."]
    fn run(slf: &Bound<'_, Self>) -> PyResult<()> {
        // The binding's own three steps, not the core `run()`, which prints
        // with `println!` — see `print_lines`. Looked up on the object, so a
        // subclass's override of a step runs, as it does under lvis-api's
        // `run()`.
        slf.call_method0("evaluate")?;
        slf.call_method0("accumulate")?;
        slf.call_method0("summarize")?;
        Ok(())
    }

    #[getter]
    #[doc = "Category names added by hierarchy expansion (not in the original taxonomy).

Returns an empty list when not in OID mode or before ``evaluate()`` is called.
Use this to distinguish expanded ancestor categories from the model's native classes."]
    fn virtual_cat_names(&self) -> Vec<String> {
        self.inner
            .hierarchy
            .as_ref()
            .map(|h| h.virtual_names.values().cloned().collect())
            .unwrap_or_default()
    }

    #[doc = "Metric key names in canonical display order for this evaluation mode.

Returns the ordered list that drives ``summarize()`` and ``get_results()``.
Standard COCO bbox/segm returns 12 keys, keypoints 10, LVIS 13.

>>> ev.metric_keys()
['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']
"]
    fn metric_keys(&mut self, py: Python<'_>) -> Vec<String> {
        self.with_params(py, |ev| {
            ev.metric_keys().into_iter().map(String::from).collect()
        })
    }

    #[doc = "The definition behind every metric key, in the same order as ``metric_keys()``.

Each dict describes one row of the summary table:

- ``name``: ``str`` — the key in ``get_results()``, such as ``'AP50'`` or ``'ARs'``.
- ``ap``: ``bool`` — ``True`` for Average Precision, ``False`` for Average Recall.
- ``iou_thr``: ``float | None`` — a single IoU threshold, or ``None`` when the
  metric averages over the whole sweep.
- ``area``: ``str`` — area-range label, such as ``'all'`` or ``'small'``.
- ``max_det``: ``int`` — detections per image this metric allows.
- ``freq_group``: ``str | None`` — ``'rare'``, ``'common'`` or ``'frequent'`` for
  the LVIS frequency-bucket APs, ``None`` otherwise. When set, the other axes
  are unused: the value is a mean per-category AP over that bucket.

This exists so a renderer never has to parse a metric name. ``'AP50'`` is not a
grammar — ``'AR1'`` is a max-det, ``'APs'`` an area range, ``'APr'`` an LVIS
frequency bucket, and a regex that gets one right gets the next one wrong. Ask
for the axes instead.

>>> next(d for d in ev.metric_defs() if d['name'] == 'AP50')
{'name': 'AP50', 'ap': True, 'iou_thr': 0.5, 'area': 'all', 'max_det': 100, 'freq_group': None}

Returns
-------
list of dict
    One dict per metric key, in canonical display order."]
    fn metric_defs(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let defs = self.with_params(py, |ev| ev.metric_defs());
        let list = PyList::empty(py);
        for d in defs {
            let entry = PyDict::new(py);
            entry.set_item("name", d.name)?;
            entry.set_item("ap", d.ap)?;
            entry.set_item("iou_thr", d.iou_thr)?;
            entry.set_item("area", d.area_lbl)?;
            entry.set_item("max_det", d.max_det)?;
            entry.set_item("freq_group", d.freq_group.map(freq_group_name))?;
            list.append(entry)?;
        }
        Ok(list.into_any().unbind())
    }

    #[doc = "Return summary metrics as a dict.

Must be called after ``summarize()`` (or ``run()``). Returns an empty dict,
with a ``CallOrderWarning``, until ``summarize()`` has run since the last
``evaluate()`` and ``accumulate()`` with ``params`` unchanged since.

Parameters
----------
prefix : str or None
    If given, each key is prefixed as ``\"{prefix}/{metric}\"``.
per_class : bool
    If True, include per-category AP values keyed as ``\"AP/{cat_name}\"``
    (or ``\"{prefix}/AP/{cat_name}\"`` with a prefix)."]
    #[pyo3(signature = (prefix=None, per_class=false))]
    fn get_results(
        &mut self,
        py: Python<'_>,
        prefix: Option<&str>,
        per_class: bool,
    ) -> PyResult<Py<PyAny>> {
        let (results, refused) = self.with_params(py, |ev| {
            (
                ev.get_results(prefix, per_class),
                ev.check_summarized().err(),
            )
        });
        if let Some(reason) = refused {
            warn::<CallOrderWarning>(
                py,
                &format!(
                    "get_results() called before summarize() on the current run: {reason}. \
                     Returning empty dict."
                ),
            )?;
        }
        Ok(map_to_dict(py, results)?.into_any().unbind())
    }

    #[doc = "Print a formatted results table to stdout.

For LVIS it is lvis-api's ``print_results()`` table, line for line; otherwise one
``KEY = value`` line per metric. Must be called after ``summarize()`` (or
``run()``)."]
    fn print_results(&mut self, py: Python<'_>) -> PyResult<()> {
        // Through Python's `print`, not the core `print_results` — see `print_lines`.
        // Through `with_params`, so a params edit since `accumulate()` retires
        // the summary here as it does in `get_results()`.
        let (lines, refused) = self.with_params(py, |ev| {
            (ev.print_results_lines(), ev.check_summarized().err())
        });
        if let Some(reason) = refused {
            return warn::<CallOrderWarning>(py, &format!("No results to print: {reason}."));
        }
        print_lines(py, &lines)
    }

    #[doc = "Return a full evaluation report as a dict.

Must be called after ``summarize()`` (or ``run()``). This is the shape every
hotcoco metric family reports in, so code that renders a detection report will
render a panoptic or tracking one unchanged. Raises ``RuntimeError`` until the
current run is summarized: a later ``evaluate()`` or ``accumulate()``, or a
change to ``params``, retires the last summary, and the error names the steps
to run again.

Returns a dict with:

- ``task``: ``'detection'``
- ``provenance``: ``'parity_verified'`` only when this exact run is comparable to a
  reference implementation — bbox/segm/keypoints against pycocotools, or LVIS
  against lvis-api, **at reference parameters**. Everything else is
  ``'extension'``: oriented boxes (no reference protocol exists), Open Images
  (checked against the TensorFlow reference for group-of handling and AP, but
  missing the challenge's image-level-label rule), and any run with non-default
  ``iou_thrs``, ``rec_thrs``, ``max_dets``, area-range labels or bounds,
  ``use_cats=False``, or custom ``kpt_oks_sigmas``.
  Check this before presenting numbers as comparable to a published leaderboard.
- ``metrics``: summary metrics (AP, AP50, AP75, ...)
- ``per_class``: ``{class_name: {metric: value}}``
- ``per_group``: ``{group_name: {metric: value}}`` — LVIS frequency buckets in
  LVIS mode, empty otherwise
- ``curves``: ``{name: [values]}`` — one aggregate precision-recall curve per IoU
  threshold (``'pr@0.50'`` ...) plus the shared ``'rec_thrs'`` x-axis
- ``params``: the evaluation parameters used

The curves are the aggregate slice a chart draws, averaged over categories at
``area='all'`` and the largest ``max_dets``. For the full per-category arrays use
``.eval['precision']``, which is ~1M floats on COCO.

Examples
--------
>>> ev = COCOeval(gt, dt, 'bbox')
>>> ev.run()
>>> report = ev.report()
>>> report['provenance']
'parity_verified'
>>> plt.plot(report['curves']['rec_thrs'], report['curves']['pr@0.50'])

Returns
-------
dict
    Metrics, breakdowns, curves, provenance, and parameters."]
    fn report(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let report = self.with_params(py, |ev| ev.report()).map_err(to_pyerr)?;
        serde_to_py(py, &report.legacy_value().map_err(to_pyerr)?)
    }

    #[doc = "Return this run's provenance without building a full report.

Identical to ``report()['provenance']`` and ``results()['provenance']`` —
``'parity_verified'`` or ``'extension'`` — but reads only the configuration, so
unlike those two it works **before** evaluating. Check it ahead of a long run
rather than discovering afterwards that the numbers cannot be published.

Never re-derive this from ``iou_type`` or the eval mode: parity is a property of
the whole configuration, so a run with custom ``iou_thrs`` is an extension even
in plain COCO bbox mode.

Treat anything other than ``'parity_verified'`` as not leaderboard-comparable.
Use ``reference_deviations()`` for the reasons.

Returns
-------
str
    ``'parity_verified'`` or ``'extension'``."]
    fn provenance(&mut self, py: Python<'_>) -> PyResult<String> {
        // Through `with_params`, so `ev.params.iouThrs = [...]` is visible here.
        // Reading `self.inner` directly returned `parity_verified` for a run that
        // was about to be an extension — the same defect `with_params` was
        // written to close, one call site later.
        provenance_str(self.with_params(py, |ev| ev.provenance()))
    }

    #[doc = "Whether these numbers can be presented as leaderboard-comparable.

The predicate behind ``provenance()``, exposed so renderers do not re-derive it
with a string compare. Default-deny: only a parity-verified configuration
qualifies, so a provenance variant added later reads as *needs a caveat* until
a renderer is taught what it means.

Returns
-------
bool
    ``True`` only when ``provenance()`` is ``'parity_verified'``."]
    fn is_benchmark_standard(&mut self, py: Python<'_>) -> bool {
        // Through `with_params` for the same reason as `provenance()`.
        self.with_params(py, |ev| ev.provenance().is_benchmark_standard())
    }

    #[doc = "Ways this run's parameters depart from the reference configuration.

Empty when the numbers are directly comparable to the reference implementation's
published output — pycocotools for COCO bbox/segm/keypoints, lvis-api for LVIS —
and non-empty otherwise, with one human-readable sentence per reason.

This is the same predicate that drives ``provenance()`` and the warnings
``summarize()`` writes to stderr, so a report cannot claim parity while the
warnings say otherwise.

Returns
-------
list of str
    One sentence per deviation; empty if the run is reference-comparable.

Examples
--------
>>> ev = COCOeval(gt, dt, 'bbox')
>>> ev.params.iou_thrs = [0.5]
>>> ev.run()
>>> ev.reference_deviations()
['iou_thrs differ from default (0.50:0.05:0.95). ...']"]
    fn reference_deviations(&mut self, py: Python<'_>) -> Vec<String> {
        self.with_params(py, |ev| ev.reference_deviations())
    }

    #[doc = "Return evaluation results as a dict.

Must be called after ``summarize()`` (or ``run()``), and raises ``RuntimeError``
when ``report()`` does. Returns a dict with:

- ``hotcoco_version``: hotcoco version string that produced these results.
- ``provenance``: ``'parity_verified'`` or ``'extension'``, as ``provenance()`` returns.
- ``reference_deviations``: why not, as ``reference_deviations()`` returns; empty
  when the run is comparable to the reference.
- ``params``: evaluation parameters (iou_type, iou_thresholds, area_ranges, max_dets)
- ``metrics``: summary metrics (AP, AP50, AP75, and the rest)
- ``per_class``: per-category AP values (only if ``per_class=True``)

Parameters
----------
per_class : bool, optional
    If True, include per-category AP values. Default False.

Returns
-------
dict
    Serializable evaluation results."]
    #[pyo3(signature = (per_class=false))]
    fn results(&mut self, py: Python<'_>, per_class: bool) -> PyResult<Py<PyAny>> {
        let results = self
            .with_params(py, |ev| ev.results(per_class))
            .map_err(to_pyerr)?;
        serde_to_py(py, &results)
    }

    #[doc = "Save evaluation results to a JSON file.

Must be called after ``summarize()`` (or ``run()``).

Parameters
----------
path : str
    Output file path for the JSON results.
per_class : bool, optional
    If True, include per-category AP values. Default False.

Example
-------
::

    ev = COCOeval(coco_gt, coco_dt, \"bbox\")
    ev.run()
    ev.save_results(\"results.json\", per_class=True)
"]
    #[pyo3(signature = (path, per_class=false))]
    fn save_results(&mut self, py: Python<'_>, path: &str, per_class: bool) -> PyResult<()> {
        let results = self
            .with_params(py, |ev| ev.results(per_class))
            .map_err(to_pyerr)?;
        results.save(std::path::Path::new(path)).map_err(to_pyerr)?;
        Ok(())
    }

    #[doc = "Compute F-beta scores. Must be called after ``accumulate()`` (or ``run()``).

Returns three metrics analogous to AP/AP50/AP75, but based on the maximum
achievable F-beta score across confidence thresholds for each category.

Parameters
----------
beta : float, optional
    Trade-off between precision and recall. ``beta=1.0`` (default) gives
    equal weight (F1). ``beta<1`` weights precision more; ``beta>1`` weights
    recall more.

Returns
-------
dict[str, float]
    For ``beta=1.0``: ``{\"F1\": ..., \"F1_50\": ..., \"F1_75\": ...}``.
    For other beta values: ``{\"F<beta>\": ..., \"F<beta>_50\": ..., \"F<beta>_75\": ...}``
    — for example ``F0.5``, ``F0.5_50``, ``F0.5_75``.
    Returns an empty dict, with a ``CallOrderWarning``, until ``accumulate()``
    has run since the last ``evaluate()`` with ``params`` unchanged since.

Examples
--------
>>> ev = COCOeval(gt, dt, \"bbox\")
>>> ev.run()
>>> ev.f_scores()
{'F1': 0.523, 'F1_50': 0.712, 'F1_75': 0.581}
>>> ev.f_scores(beta=0.5)   # precision-weighted
>>> ev.f_scores(beta=2.0)   # recall-weighted"]
    #[pyo3(signature = (beta = 1.0))]
    fn f_scores(&mut self, py: Python<'_>, beta: f64) -> PyResult<Py<PyAny>> {
        // NaN, zero, a negative, and infinity would each come back as a
        // score under a key like `FNaN` or `F-1`.
        if !(beta.is_finite() && beta > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "beta must be a positive number, got {beta}"
            )));
        }
        let (scores, refused) =
            self.with_params(py, |ev| (ev.f_scores(beta), ev.check_accumulated().err()));
        if let Some(reason) = refused {
            warn::<CallOrderWarning>(
                py,
                &format!(
                    "f_scores() called before accumulate() on the current run: {reason}. \
                     Returning empty dict."
                ),
            )?;
        }
        Ok(map_to_dict(py, scores)?.into_any().unbind())
    }

    /// The ground-truth dataset this evaluator was built from.
    ///
    /// Each access returns a new object that shares the evaluator's data
    /// without copying it. Assigning to its ``dataset`` or calling its
    /// ``update_anns`` never reaches the evaluator; to evaluate against
    /// different ground truth, construct a new ``COCOeval``.
    #[getter]
    fn coco_gt(&self) -> PyCOCO {
        PyCOCO::shared(Arc::clone(self.inner.coco_gt()))
    }

    #[getter(cocoGt)]
    fn coco_gt_camel(&self) -> PyCOCO {
        self.coco_gt()
    }

    /// The detection dataset this evaluator was built from.
    ///
    /// Each access returns a new object sharing the evaluator's data — see
    /// ``coco_gt``.
    #[getter]
    fn coco_dt(&self) -> PyCOCO {
        PyCOCO::shared(Arc::clone(self.inner.coco_dt()))
    }

    #[getter(cocoDt)]
    fn coco_dt_camel(&self) -> PyCOCO {
        self.coco_dt()
    }

    /// Pickle and ``copy.deepcopy``: the datasets and the ``params`` each step
    /// ran under, not the match results. Restoring builds an evaluator on the
    /// datasets and repeats the steps the current run had reached, which is
    /// faster and smaller than storing the per-image records.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.borrow();
        let replay = this.inner.replay().ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(
                "cannot pickle or copy the evaluator StreamingEval's finalize() returns: \
                 it holds match results and no datasets to repeat the run on",
            )
        })?;
        let params_obj = |p: hotcoco_core::Params| Py::new(py, PyParams { inner: p });
        let state = PyDict::new(py);
        state.set_item(
            "mode",
            match this.inner.eval_mode {
                hotcoco_core::EvalMode::Coco => "coco",
                hotcoco_core::EvalMode::Lvis => "lvis",
                hotcoco_core::EvalMode::OpenImages => "oid",
            },
        )?;
        if let Some(h) = &this.inner.hierarchy {
            let parents: HashMap<u64, &[u64]> = (h.all_ids().into_iter())
                .map(|id| (id, h.parents(id)))
                .collect();
            state.set_item("hierarchy", (parents, &h.virtual_names))?;
        }
        if let Some(p) = replay.evaluated {
            state.set_item("evaluated", params_obj(p)?)?;
        }
        if let Some(p) = replay.accumulated {
            state.set_item("accumulated", params_obj(p)?)?;
        }
        state.set_item("summarized", replay.summarized)?;
        state.set_item("params", this.params.clone_ref(py))?;
        if let Some(stats) = &this.assigned_stats {
            state.set_item("stats", stats.clone_ref(py))?;
        }
        // What a Python subclass stored on the instance; the base class has
        // no `__dict__`.
        if let Ok(attrs) = slf.getattr("__dict__") {
            state.set_item("attrs", attrs)?;
        }
        let iou_type = this.params.borrow(py).inner.iou_type.to_string();
        let newobj = py.import("copyreg")?.getattr("__newobj__")?;
        Ok((
            newobj,
            (
                slf.get_type(),
                PyCOCO::shared(replay.coco_gt),
                PyCOCO::shared(replay.coco_dt),
                iou_type,
            ),
            state,
        )
            .into_pyobject(py)?
            .into_any())
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &Bound<'_, PyDict>) -> PyResult<()> {
        type Edges = (HashMap<u64, Vec<u64>>, HashMap<u64, String>);
        type OneParent = (HashMap<u64, u64>, HashMap<u64, String>);
        let py = slf.py();
        let params_at = |key: &str| -> PyResult<Option<hotcoco_core::Params>> {
            match state.get_item(key)? {
                Some(p) => Ok(Some(p.cast::<PyParams>()?.borrow().inner.clone())),
                None => Ok(None),
            }
        };
        {
            let mut this = slf.borrow_mut();
            let this = &mut *this;
            // `__new__` built a COCO-mode evaluator on the datasets; the mode
            // is state, so rebuild in it.
            let gt = Arc::clone(this.inner.coco_gt());
            let dt = Arc::clone(this.inner.coco_dt());
            let iou = this.inner.params.iou_type;
            let mode: String = match state.get_item("mode")? {
                Some(mode) => mode.extract()?,
                None => "coco".to_string(),
            };
            match mode.as_str() {
                "lvis" => this.inner = hotcoco_core::COCOeval::new_lvis(gt, dt, iou),
                "oid" => {
                    let hierarchy = match state.get_item("hierarchy")? {
                        Some(edges) => {
                            // Before 1.8 a class had one parent, and the
                            // state named it alone.
                            let (parents, names): Edges = match edges.extract() {
                                Ok(edges) => edges,
                                Err(_) => {
                                    let (parent, names): OneParent = edges.extract()?;
                                    let parents = parent.into_iter().map(|(c, p)| (c, vec![p]));
                                    (parents.collect(), names)
                                }
                            };
                            let mut h = hotcoco_core::Hierarchy::from_parents(parents);
                            h.virtual_names = names;
                            Some(h)
                        }
                        None => None,
                    };
                    this.inner = hotcoco_core::COCOeval::new_oid(gt, dt, hierarchy);
                }
                _ => {}
            }
            // The core steps, not the binding's: a copy prints no summary and
            // repeats no warning the original already gave.
            let inner = &mut this.inner;
            if let Some(p) = params_at("evaluated")? {
                inner.params = p;
                py.detach(|| inner.evaluate()).map_err(to_pyerr)?;
            }
            let accumulated = params_at("accumulated")?;
            if let Some(p) = accumulated.clone() {
                inner.params = p;
                py.detach(|| inner.accumulate());
                if matches!(state.get_item("summarized")?, Some(s) if s.is_truthy()?) {
                    inner.summarize_lines();
                }
            }
            if let Some(current) = params_at("params")? {
                inner.params.clone_from(&current);
                this.params.borrow_mut(py).inner = current;
            }
            this.eval_cache = None;
            this.eval_params = accumulated.map(|_| this.params.clone_ref(py));
            this.assigned_stats = state.get_item("stats")?.map(Bound::unbind);
        }
        if let Some(attrs) = state.get_item("attrs")? {
            slf.getattr("__dict__")?.call_method1("update", (attrs,))?;
        }
        Ok(())
    }

    /// The evaluation parameters — the **same live object** on every access.
    ///
    /// Assigning to its attributes (``ev.params.imgIds = [...]``) configures
    /// the run; the evaluator re-reads them on every call. But attribute
    /// *reads* return copies, so ``ev.params.maxDets.append(200)`` mutates a
    /// temporary — assign the whole list instead. See ``Params``.
    #[getter]
    fn params(&self, py: Python<'_>) -> Py<PyParams> {
        self.params.clone_ref(py)
    }

    /// Replace the evaluation parameters.
    ///
    /// **Assignment stores a copy** of ``value`` — mutating the original object
    /// afterwards does not reach the evaluator. Either finish configuring
    /// before assigning, or mutate ``ev.params`` attributes after (that object
    /// is live: the evaluator re-reads it on every call).
    #[setter]
    fn set_params(&mut self, py: Python<'_>, params: &PyParams) -> PyResult<()> {
        self.inner.params = params.inner.clone();
        self.params = Py::new(
            py,
            PyParams {
                inner: params.inner.clone(),
            },
        )?;
        // Deliberately does not invalidate `eval_cache`: `eval['params']` holds
        // the object `accumulate()` ran with (`eval_params`), as pycocotools
        // does, so a reassigned `params` only takes effect on the next
        // evaluate()/accumulate().
        Ok(())
    }

    /// Summary metrics — pycocotools semantics.
    ///
    /// An empty list before ``summarize()`` has run, then a numpy ``float64``
    /// array (12 values for bbox/segm, 10 for keypoints, 13 for LVIS).
    ///
    /// Assignable, as the attribute is in pycocotools, for a subclass whose
    /// ``summarize()`` computes its own values. An assigned value is what
    /// ``stats`` returns until the next ``evaluate()``, ``accumulate()``, or
    /// ``summarize()``; ``results()`` never reads it.
    #[getter]
    fn stats(&self, py: Python<'_>) -> Py<PyAny> {
        if let Some(assigned) = &self.assigned_stats {
            return assigned.clone_ref(py);
        }
        match self.inner.stats() {
            Some(s) => numpy::PyArray1::from_slice(py, s).into_any().unbind(),
            None => PyList::empty(py).into_any().unbind(),
        }
    }
    #[setter]
    fn set_stats(&mut self, value: Py<PyAny>) {
        self.assigned_stats = Some(value);
    }

    /// The per-image match records of the last ``evaluate()``: one dict per
    /// image, category and area range that has a ground truth or a detection.
    /// ``evalImgs`` holds the same dicts in pycocotools' layout.
    #[getter]
    fn eval_imgs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        eval_imgs_to_py(py, self.inner.eval_imgs().iter().map(Option::as_ref))
    }

    /// pycocotools' ``evalImgs``: a list of ``K * A * I`` entries, category by
    /// area range by image, ``None`` where an image has neither a ground
    /// truth nor a detection of the category, so
    /// ``np.asarray(ev.evalImgs).reshape(K, A, I)`` works as it does there.
    /// Nearly all of it is ``None`` on a dataset with many categories;
    /// iterate ``eval_imgs`` instead, which leaves the empty slots out.
    #[getter(evalImgs)]
    fn eval_imgs_camel(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        eval_imgs_to_py(py, self.inner.eval_imgs_grid().into_iter())
    }

    /// pycocotools' ``ious``: ``{(image_id, category_id): matrix}`` for every
    /// image and category ``evaluate()`` ran over, fixed at that call as
    /// pycocotools' attribute is. A matrix is a ``(D, G)`` float64 array of the
    /// cell's detections in score order, cut at the last ``maxDets``, against
    /// its ground truths, or ``[]`` where either side is empty. ``{}`` before
    /// ``evaluate()``; with ``useCats`` off the category key is ``-1``. Built
    /// on each access, so hold a reference rather than reading it in a loop.
    #[getter]
    fn ious(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for ((img_id, cat_id), matrix) in self.inner.iou_matrices() {
            let key = (
                img_id,
                if cat_id == hotcoco_core::POOLED_CAT {
                    -1
                } else {
                    cat_id as i64
                },
            );
            let value = match matrix {
                Some(m) => {
                    let shape = [m.rows(), m.cols()];
                    shaped_array(py, m.into_values(), shape)?
                }
                None => PyList::empty(py).into_any().unbind(),
            };
            dict.set_item(key, value)?;
        }
        Ok(dict.into_any().unbind())
    }

    /// The accumulated results — pycocotools semantics: a plain dict attribute,
    /// so the same object comes back on every access and in-place edits
    /// persist across reads. ``summarize()``, ``stats``, and ``results()``
    /// read the evaluator's own arrays, not this dict, so an edit here does
    /// not change the reported metrics. ``eval['params']`` is the ``params``
    /// object ``accumulate()`` ran with, held by reference as pycocotools
    /// holds ``self.params``. Rebuilt (and any prior in-place edits discarded)
    /// by ``evaluate()``, ``accumulate()``, and ``run()``.
    #[getter(eval)]
    fn get_eval(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(cached) = &self.eval_cache {
            return Ok(cached.clone_ref(py));
        }
        let accumulated = self.inner.accumulated();
        let params = match (&self.eval_params, accumulated) {
            (Some(p), _) => p.clone_ref(py),
            // `accumulate()` and `run()` always set `eval_params`; this only
            // covers a future mutation path that forgets to, with the params
            // the accumulation recorded.
            (None, Some(eval)) => Py::new(
                py,
                PyParams {
                    inner: eval.params.clone(),
                },
            )?,
            // Nothing accumulated: `accumulated_eval_to_py` returns `None`.
            (None, None) => self.params.clone_ref(py),
        };
        let built = accumulated_eval_to_py(py, accumulated, params)?;
        self.eval_cache = Some(built.clone_ref(py));
        Ok(built)
    }

    #[doc = "Compute a per-category confusion matrix across all images.

Unlike ``evaluate()``, this method compares **all** detections in an image against
**all** ground truth boxes regardless of category, enabling cross-category confusion
analysis — the model keeps predicting ``dog`` on ``cat`` ground truth, say.

This method is standalone — no ``evaluate()`` call is needed first.

Returns a dict with:

- ``matrix``: ``np.ndarray`` of shape ``(K+1, K+1)``, dtype ``uint64``.  Rows = GT
  category, cols = predicted category.  Index ``K`` is the background row/column
  (unmatched GTs = false negatives end up in the background column; unmatched DTs =
  false positives end up in the background row).
- ``normalized``: ``np.ndarray`` of shape ``(K+1, K+1)``, dtype ``float64``.
  Each row is divided by its row sum (zero rows stay zero).
- ``cat_ids``: ``list[int]`` — category IDs for rows/cols ``0..K-1``.
- ``cat_names``: ``list[str]`` — category names for rows/cols ``0..K-1``, same order as ``cat_ids``.
- ``num_cats``: ``int`` — number of categories (``K``).
- ``iou_thr``: ``float`` — IoU threshold used for matching.

Parameters
----------
iou_thr : float, optional
    IoU threshold for a DT↔GT match.  Default ``0.5``.
max_det : int or None, optional
    Max detections per image (by score, highest first).  ``None`` uses the last
    value of ``params.max_dets``.
min_score : float or None, optional
    Discard detections below this confidence before the ``max_det`` truncation.
    ``None`` keeps all detections.

Example
-------
::

    ev = COCOeval(coco_gt, coco_dt, \"bbox\")
    cm = ev.confusion_matrix(iou_thr=0.5, max_det=100)
    print(cm['matrix'].shape)   # (K+1, K+1)
    print(cm['cat_ids'])        # list of category IDs
"]
    #[pyo3(signature = (iou_thr=0.5, max_det=None, min_score=None))]
    fn confusion_matrix(
        &mut self,
        py: Python<'_>,
        iou_thr: f64,
        max_det: Option<usize>,
        min_score: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        // No IoU is at or above NaN, so every pair read as unmatched.
        if iou_thr.is_nan() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "iou_thr must be a number, got nan",
            ));
        }
        let cm = self
            .with_params(py, |ev| {
                py.detach(|| ev.confusion_matrix(iou_thr, max_det, min_score))
            })
            .map_err(to_pyerr)?;
        let k = cm.num_cats + 1;

        // normalized: Vec<f64> → numpy float64, reshaped to (k, k)
        let norm_arr = shaped_array(py, cm.normalized(), [k, k])?;

        let matrix_arr = confusion_counts_to_py(py, cm.matrix, k)?;

        let dict = PyDict::new(py);
        dict.set_item("matrix", matrix_arr)?;
        dict.set_item("normalized", norm_arr)?;
        dict.set_item("cat_ids", cm.cat_ids)?;
        dict.set_item("cat_names", cm.cat_names)?;
        dict.set_item("num_cats", cm.num_cats)?;
        dict.set_item("iou_thr", cm.iou_thr)?;

        Ok(dict.into_any().unbind())
    }

    #[doc = "Decompose detection errors into TIDE error types.\n\
\n\
Requires :meth:`evaluate` to have been called first.\n\
\n\
Returns a dict with keys:\n\
\n\
- ``delta_ap``: dict mapping error type → ΔAP (how much AP improves if fixed).\n\
  Keys: ``'Cls'``, ``'Loc'``, ``'Both'``, ``'Dupe'``, ``'Bkg'``, ``'Miss'``, ``'FP'``, ``'FN'``.\n\
  ``'FP'`` and ``'FN'`` are tidecv's special oracles: ``'FP'`` suppresses every\n\
  false positive (perfect precision, recall untouched); ``'FN'`` drops every\n\
  missed ground truth from the denominator (perfect recall, precision\n\
  untouched — a superset of ``'Miss'``).\n\
- ``counts``: dict mapping error type → count across all categories.\n\
  Keys: ``'Cls'``, ``'Loc'``, ``'Both'``, ``'Dupe'``, ``'Bkg'``, ``'Miss'``.\n\
- ``ap_base``: float — baseline AP at ``pos_thr`` (mean over categories with GT).\n\
- ``pos_thr``: float — IoU threshold used for TP/FP classification.\n\
- ``bg_thr``: float — background IoU threshold used for Loc/Both/Bkg discrimination.\n\
\n\
Parameters\n\
----------\n\
pos_thr : float, optional\n\
    IoU threshold for a match.  Default ``0.5``.\n\
bg_thr : float, optional\n\
    Minimum IoU to consider any GT overlap (below = pure background).  Default ``0.1``.\n\
\n\
Example\n\
-------\n\
::\n\
\n\
    ev = COCOeval(coco_gt, coco_dt, \"bbox\")\n\
    ev.evaluate()\n\
    result = ev.tide_errors(pos_thr=0.5, bg_thr=0.1)\n\
    print(result['delta_ap'])\n\
    print(result['counts'])\n\
"]
    #[pyo3(signature = (pos_thr=0.5, bg_thr=0.1))]
    fn tide_errors(&mut self, py: Python<'_>, pos_thr: f64, bg_thr: f64) -> PyResult<Py<PyAny>> {
        let te = self
            .with_params(py, |ev| py.detach(|| ev.tide_errors(pos_thr, bg_thr)))
            .map_err(to_pyerr)?;

        // `TideErrors` uses `BTreeMap`, so iteration is already key-ordered and
        // the dict comes out byte-stable without sorting here.
        let delta_ap = map_to_dict(py, &te.delta_ap)?;
        let counts = map_to_dict(py, &te.counts)?;

        let dict = PyDict::new(py);
        dict.set_item("delta_ap", delta_ap)?;
        dict.set_item("counts", counts)?;
        dict.set_item("ap_base", te.ap_base)?;
        dict.set_item("pos_thr", te.pos_thr)?;
        dict.set_item("bg_thr", te.bg_thr)?;

        Ok(dict.into_any().unbind())
    }

    #[doc = "Compute confidence calibration metrics.\n\
\n\
Measures how well confidence scores predict actual detection accuracy.\n\
Requires :meth:`evaluate` to have been called first.\n\
\n\
Returns a dict with keys:\n\
\n\
- ``ece``: float — Expected Calibration Error (weighted mean of per-bin gaps).\n\
- ``mce``: float — Maximum Calibration Error (worst per-bin gap).\n\
- ``bins``: list of dicts, each with ``bin_lower``, ``bin_upper``,\n\
  ``avg_confidence``, ``avg_accuracy``, ``count``.\n\
- ``per_category``: dict mapping category name → ECE for that category.\n\
- ``iou_threshold``: float — IoU threshold used to define correctness.\n\
- ``n_bins``: int — number of bins.\n\
- ``num_detections``: int — total detections analyzed.\n\
\n\
Parameters\n\
----------\n\
n_bins : int, optional\n\
    Number of equal-width confidence bins. Default ``10``.\n\
iou_threshold : float, optional\n\
    IoU threshold for TP/FP classification. Default ``0.5``.\n\
    Must match one of the thresholds in ``params.iouThrs``.\n\
\n\
Example\n\
-------\n\
::\n\
\n\
    ev = COCOeval(coco_gt, coco_dt, \"bbox\")\n\
    ev.evaluate()\n\
    cal = ev.calibration(n_bins=10, iou_threshold=0.5)\n\
    print(f\"ECE: {cal['ece']:.4f}\")\n\
    print(f\"MCE: {cal['mce']:.4f}\")\n\
"]
    #[pyo3(signature = (n_bins=10, iou_threshold=0.5))]
    fn calibration(
        &mut self,
        py: Python<'_>,
        n_bins: usize,
        iou_threshold: f64,
    ) -> PyResult<Py<PyAny>> {
        let cal = self
            .with_params(py, |ev| py.detach(|| ev.calibration(n_bins, iou_threshold)))
            .map_err(to_pyerr)?;

        let bins_list = PyList::empty(py);
        for b in &cal.bins {
            bins_list.append(convert::calibration_bin_to_py(py, b)?)?;
        }

        // Map category IDs to names for per_category. Through `COCO::cat_name`,
        // so an id the ground truth does not carry gets the same fallback name
        // here as in `image_diagnostics` and the confusion matrix.
        let per_cat = map_to_dict(
            py,
            cal.per_category
                .iter()
                .map(|(&cat_id, &ece)| (self.inner.coco_gt().cat_name(cat_id), ece)),
        )?;

        let dict = PyDict::new(py);
        dict.set_item("ece", cal.ece)?;
        dict.set_item("mce", cal.mce)?;
        dict.set_item("bins", bins_list)?;
        dict.set_item("per_category", per_cat)?;
        dict.set_item("iou_threshold", cal.iou_threshold)?;
        dict.set_item("n_bins", cal.n_bins)?;
        dict.set_item("num_detections", cal.num_detections)?;

        Ok(dict.into_any().unbind())
    }

    /// Re-accumulate metrics for named image subsets without recomputing IoU.
    ///
    /// ``slices`` is either a dict of ``{name: [img_ids]}`` or a callable that
    /// takes an image dict and returns a slice name (or ``None`` to skip).
    /// Returns a dict with one entry per slice plus ``"_overall"``.
    #[pyo3(signature = (slices))]
    fn slice_by(&mut self, py: Python<'_>, slices: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        use std::collections::HashMap;

        // If slices is callable, group images by return value
        let slice_map: HashMap<String, Vec<u64>> = if slices.is_callable() {
            let gt_images = &self.inner.coco_gt().dataset.images;
            let mut groups: HashMap<String, Vec<u64>> = HashMap::new();
            for img in gt_images {
                // The callable sees the *full* image dict — every standard
                // field plus any custom keys — so slicing on user metadata
                // (`img["weather"]`, `img["camera"]`) works.
                let img_dict = image_to_py(py, img)?;
                let result = slices.call1((img_dict,))?;
                if result.is_none() {
                    continue;
                }
                let name: String = result.extract()?;
                groups.entry(name).or_default().push(img.id);
            }
            groups
        } else {
            let dict = slices.cast::<PyDict>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err("slices must be a dict or callable")
            })?;
            let mut map = HashMap::new();
            for (k, v) in dict {
                let name: String = k.extract()?;
                let ids: Vec<u64> = v.extract().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(
                        "slice values must be sequences of image IDs",
                    )
                })?;
                map.insert(name, ids);
            }
            map
        };

        let results = self
            .with_params(py, |ev| py.detach(|| ev.slice_by(slice_map)))
            .map_err(to_pyerr)?;

        let out = PyDict::new(py);

        let to_dict = |sr: &hotcoco_core::SliceResult, py: Python<'_>| -> PyResult<Py<PyAny>> {
            let d = map_to_dict(py, &sr.metrics)?;
            d.set_item("num_images", sr.num_images)?;
            d.set_item("delta", map_to_dict(py, &sr.delta)?)?;
            Ok(d.into_any().unbind())
        };

        out.set_item("_overall", to_dict(&results.overall, py)?)?;
        for sr in &results.slices {
            out.set_item(&sr.name, to_dict(sr, py)?)?;
        }

        Ok(out.into_any().unbind())
    }

    /// Per-image diagnostics: annotation TP/FP/FN index, per-image F1 and AP scores,
    /// error profiles, and label error candidates.
    ///
    /// Requires ``evaluate()`` to have been called first.
    ///
    /// Parameters
    /// ----------
    /// iou_thr : float, default 0.5
    ///     IoU threshold for TP/FP classification (snapped to nearest in params).
    /// score_thr : float, default 0.5
    ///     Minimum detection confidence for label error candidates.
    ///
    /// Returns
    /// -------
    /// dict
    ///     Keys: ``dt_status``, ``gt_status``, ``dt_match``, ``gt_match``,
    ///     ``img_summary``, ``label_errors``, ``iou_thr``.
    #[pyo3(signature = (iou_thr=0.5, score_thr=0.5))]
    fn image_diagnostics(
        &mut self,
        py: Python<'_>,
        iou_thr: f64,
        score_thr: f64,
    ) -> PyResult<Py<PyAny>> {
        let diag = self
            .with_params(py, |ev| {
                py.detach(|| ev.image_diagnostics(iou_thr, score_thr))
            })
            .map_err(to_pyerr)?;

        // dt_status: {ann_id: "tp" | "fp"}
        let dt_status = PyDict::new(py);
        for (&id, status) in &diag.annotations.dt_status {
            let s = match status {
                hotcoco_core::DtStatus::Tp => "tp",
                hotcoco_core::DtStatus::Fp => "fp",
            };
            dt_status.set_item(id, s)?;
        }

        // gt_status: {ann_id: "matched" | "fn"}
        let gt_status = PyDict::new(py);
        for (&id, status) in &diag.annotations.gt_status {
            let s = match status {
                hotcoco_core::GtStatus::Matched => "matched",
                hotcoco_core::GtStatus::Fn => "fn",
            };
            gt_status.set_item(id, s)?;
        }

        // dt_match / gt_match: {id: id}
        let dt_match = PyDict::new(py);
        for (&dt_id, &gt_id) in &diag.annotations.dt_match {
            dt_match.set_item(dt_id, gt_id)?;
        }
        let gt_match = PyDict::new(py);
        for (&gt_id, &dt_id) in &diag.annotations.gt_match {
            gt_match.set_item(gt_id, dt_id)?;
        }

        // img_summary: {img_id: {tp, fp, fn, f1, ap, error_profile}}
        let img_summary = PyDict::new(py);
        for (&img_id, summary) in &diag.images {
            let d = PyDict::new(py);
            d.set_item("tp", summary.tp)?;
            d.set_item("fp", summary.fp)?;
            d.set_item("fn", summary.fn_count)?;
            d.set_item("f1", summary.f1)?;
            d.set_item("ap", summary.ap)?;
            let profile = match summary.error_profile {
                hotcoco_core::ErrorProfile::Perfect => "perfect",
                hotcoco_core::ErrorProfile::FpHeavy => "fp_heavy",
                hotcoco_core::ErrorProfile::FnHeavy => "fn_heavy",
                hotcoco_core::ErrorProfile::Mixed => "mixed",
            };
            d.set_item("error_profile", profile)?;
            img_summary.set_item(img_id, d)?;
        }

        // label_errors: [{image_id, dt_id, dt_score, dt_category, gt_id, gt_category, iou, type}]
        let label_errors = PyList::empty(py);
        for le in &diag.label_errors {
            let d = PyDict::new(py);
            d.set_item("image_id", le.image_id)?;
            d.set_item("dt_id", le.dt_id)?;
            d.set_item("dt_score", le.dt_score)?;

            // Category names for display, through the one owner of the
            // unknown-id fallback so every surface spells it the same way.
            d.set_item(
                "dt_category",
                self.inner.coco_gt().cat_name(le.dt_category_id),
            )?;
            d.set_item("dt_category_id", le.dt_category_id)?;

            match le.gt_id {
                Some(gt_id) => {
                    d.set_item("gt_id", gt_id)?;
                    let gt_cat_name = le
                        .gt_category_id
                        .map(|cid| self.inner.coco_gt().cat_name(cid));
                    d.set_item("gt_category", gt_cat_name)?;
                    d.set_item("gt_category_id", le.gt_category_id)?;
                }
                None => {
                    d.set_item("gt_id", py.None())?;
                    d.set_item("gt_category", py.None())?;
                    d.set_item("gt_category_id", py.None())?;
                }
            }

            d.set_item("iou", le.iou)?;
            let error_type = match le.error_type {
                hotcoco_core::LabelErrorType::WrongLabel => "wrong_label",
                hotcoco_core::LabelErrorType::MissingAnnotation => "missing_annotation",
            };
            d.set_item("type", error_type)?;
            label_errors.append(d)?;
        }

        let result = PyDict::new(py);
        result.set_item("dt_status", dt_status)?;
        result.set_item("gt_status", gt_status)?;
        result.set_item("dt_match", dt_match)?;
        result.set_item("gt_match", gt_match)?;
        result.set_item("img_summary", img_summary)?;
        result.set_item("label_errors", label_errors)?;
        result.set_item("iou_thr", diag.iou_thr)?;
        result.set_item("score_thr", score_thr)?;

        Ok(result.into_any().unbind())
    }
}

// ---------------------------------------------------------------------------
// StreamingEval
// ---------------------------------------------------------------------------

#[doc = "Incremental evaluation: feed detector batches as they come, get a ``COCOeval`` back.

Each ``update()`` call matches a batch of images' ground truth against
their detections right away, so the matching runs as detections are
produced instead of at the end of the epoch. ``finalize()`` returns an
ordinary ``COCOeval`` ready for ``accumulate()``, ``summarize()``, and
``report()``, with numbers identical to a batch run over the same
annotations. The API reference has the full contract: what the returned
evaluator supports, and the restrictions.

>>> se = StreamingEval(categories, iou_type='bbox')
>>> for images, gt_anns, dt_anns in batches:
...     se.update(images, gt_anns, dt_anns)
>>> ev = se.finalize()
>>> ev.accumulate()
>>> ev.summarize()
"]
#[pyclass(name = "StreamingEval", module = "hotcoco")]
struct PyStreamingEval {
    /// `None` once `finalize()` has consumed it; `update`/`finalize` then
    /// raise [`spent`] instead of panicking.
    inner: Option<hotcoco_core::StreamingEval>,
}

/// The error for a `StreamingEval` used after `finalize()` consumed it.
fn spent() -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(
        "this StreamingEval is spent: finalize() has already been called",
    )
}

#[pymethods]
impl PyStreamingEval {
    #[new]
    #[pyo3(signature = (categories, iou_type=None, lvis_style=false, params=None))]
    fn new(
        categories: &Bound<'_, PyList>,
        iou_type: Option<&str>,
        lvis_style: bool,
        params: Option<&PyParams>,
    ) -> PyResult<Self> {
        // `params` carries an IoU type of its own, and it is the one the run
        // uses. An `iou_type` that names another is a conflict, not a value
        // to drop: box AP would come back from `iou_type="segm"`.
        let iou = match (iou_type.map(parse_iou_type).transpose()?, params) {
            (Some(iou), Some(p)) if iou != p.inner.iou_type => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "iou_type={:?} but params is for {:?}; build it as Params({:?})",
                    iou_type.unwrap_or_default(),
                    p.inner.iou_type.to_string(),
                    iou_type.unwrap_or_default(),
                )));
            }
            (Some(iou), _) => iou,
            (None, Some(p)) => p.inner.iou_type,
            (None, None) => hotcoco_core::params::IouType::Bbox,
        };
        let categories = dict_list(categories, "categories", py_to_category)?;

        let eval_mode = if lvis_style {
            hotcoco_core::EvalMode::Lvis
        } else {
            hotcoco_core::EvalMode::Coco
        };
        let params = match params {
            Some(p) => p.inner.clone(),
            None => eval_mode.default_params(iou),
        };

        let inner =
            hotcoco_core::StreamingEval::new(params, eval_mode, categories).map_err(to_pyerr)?;
        Ok(PyStreamingEval { inner: Some(inner) })
    }

    #[doc = "Match a batch of images' ground truth against their detections now.

``images``: the batch's image dicts, each with at least ``id``.
``gt_anns``: their annotations, in the shape ``COCO(dict)`` accepts.
``dt_anns``: their raw predictions, in the shape ``load_res()`` accepts and
loaded the same way: a list of dicts, or a numpy array of shape ``(N, 7)``
with columns ``[image_id, x, y, w, h, score, category_id]`` (an ``(N, 6)``
array has no category column and puts every row in category 1, as
``load_res()`` does). The array skips building a dict per detection.
``segmentation``: with an array, a list of ``N`` RLE or polygon entries, one
per row, for segm evaluation. Each row's ``area`` is its box's, as
``load_res()`` gives a result that has a ``bbox``; for mask area, pass dicts
with ``segmentation`` and no ``bbox``. Pass the detector's whole batch; a
batch of one works.

Raises ``KeyError`` naming every category id in the batch that ``categories``
does not list, ground truth or detection, and leaves the evaluator as it was.
Raises the error ``load_res()`` raises for a NaN score, and ``RuntimeError``
after ``finalize()``."]
    #[pyo3(signature = (images, gt_anns, dt_anns, *, segmentation=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        images: &Bound<'_, PyList>,
        gt_anns: &Bound<'_, PyList>,
        dt_anns: &Bound<'_, PyAny>,
        segmentation: Option<&Bound<'_, PyList>>,
    ) -> PyResult<()> {
        let images = dict_list(images, "images", py_to_image)?;
        let gt = dict_list(gt_anns, "gt_anns", py_to_record)?;
        let dt = if let Ok(list) = dt_anns.cast::<PyList>() {
            if segmentation.is_some() {
                return Err(segmentation_needs_array("update"));
            }
            dict_list(list, "dt_anns", py_to_record)?
        } else if let Some(anns) = anns_from_array(dt_anns, "update", segmentation)? {
            anns
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "update expects dt_anns as a list of dicts or a numpy array \
                 of shape (N, 6) or (N, 7)",
            ));
        };

        let inner = self.inner.as_mut().ok_or_else(spent)?;
        py.detach(|| inner.update(images, gt, dt)).map_err(to_pyerr)
    }

    #[classmethod]
    #[doc = "A new ``StreamingEval`` holding every image the given evaluators have
seen, as if one evaluator had received all their ``update()`` calls. The use is
a run split across processes: each rank streams its shard, and one rank merges
them all. No matching is redone.

``evaluators`` is any iterable. Each is read and released before the next, so
a generator such as ``StreamingEval.from_bytes(s) for s in states`` keeps one
shard in memory at a time beside the merged result. An image seen by more than
one keeps the result of the last. The evaluators are left unchanged and
usable. All must have been built with the same ``categories``, ``iou_type``,
``lvis_style``, and ``params``; otherwise ``ValueError`` names the first that
differs and the field it differs in. Raises ``ValueError`` when there is none,
``TypeError`` for a single ``StreamingEval`` rather than an iterable of them,
and ``RuntimeError`` if any has been finalized."]
    fn merge(cls: &Bound<'_, PyType>, evaluators: &Bound<'_, PyAny>) -> PyResult<PyStreamingEval> {
        if evaluators.is_instance(cls)? {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "merge takes an iterable of StreamingEvals and returns a new one: \
                 StreamingEval.merge([a, b])",
            ));
        }
        let py = cls.py();
        let mut merged: Option<hotcoco_core::StreamingEval> = None;
        for (i, item) in evaluators.try_iter()?.enumerate() {
            let state = item?
                .cast::<PyStreamingEval>()
                .map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "evaluators[{i}] is not a StreamingEval"
                    ))
                })?
                .borrow()
                .inner
                .clone()
                .ok_or_else(spent)?;
            match merged.as_mut() {
                None => merged = Some(state),
                Some(merged) => py.detach(|| merged.merge(state)).map_err(|e| {
                    convert::with_context(py, format_args!("evaluators[{i}]"), to_pyerr(e))
                })?,
            }
        }
        let merged = merged.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("merge needs at least one StreamingEval")
        })?;
        Ok(PyStreamingEval {
            inner: Some(merged),
        })
    }

    #[doc = "The evaluator's state as ``bytes``, for ``StreamingEval.from_bytes`` to
restore in this or another process, for example after ``all_gather`` across
ranks. Pickling, ``copy.copy``, and ``copy.deepcopy`` use the same state. The
format is versioned and is not a stable interchange format across hotcoco
versions that change it. Raises ``RuntimeError`` after ``finalize()``."]
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.inner.as_ref().ok_or_else(spent)?;
        Ok(PyBytes::new(py, &py.detach(|| inner.to_bytes())))
    }

    #[staticmethod]
    #[doc = "Restore an evaluator from ``to_bytes()`` output. Raises ``ValueError``
for bytes that are truncated, damaged, or from an incompatible format version."]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        hotcoco_core::StreamingEval::from_bytes(data)
            .map(|inner| PyStreamingEval { inner: Some(inner) })
            .map_err(to_pyerr)
    }

    /// Pickle and `copy.deepcopy`: rebuild an empty evaluator, then restore the
    /// state onto it. A bare `from_bytes` reference would not pickle — a
    /// static method has no importable name.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let state = slf.borrow().to_bytes(py)?;
        Ok((slf.get_type(), (PyList::empty(py),), state)
            .into_pyobject(py)?
            .into_any())
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::from_bytes(state)?;
        Ok(())
    }

    #[doc = "Assemble every image seen so far into a ``COCOeval``, ready for
``accumulate()`` → ``summarize()`` → ``report()``.

Consumes this ``StreamingEval``: ``update()`` or ``finalize()`` afterwards
raises ``RuntimeError``."]
    fn finalize(&mut self, py: Python<'_>) -> PyResult<PyCOCOeval> {
        let inner = self.inner.take().ok_or_else(spent)?;
        PyCOCOeval::from_inner(py, inner.finalize())
    }
}

// ---------------------------------------------------------------------------
// EvalImg / AccumulatedEval → Python converters
// ---------------------------------------------------------------------------

fn eval_imgs_to_py<'a>(
    py: Python<'_>,
    eval_imgs: impl Iterator<Item = Option<&'a hotcoco_core::EvalImg>>,
) -> PyResult<Py<PyAny>> {
    let list = PyList::new(
        py,
        eval_imgs
            .map(|opt| match opt {
                None => Ok(py.None()),
                Some(e) => eval_img_to_py(py, e),
            })
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    Ok(list.into_any().unbind())
}

/// Per-threshold rows of a [`hotcoco_core::ThreshMatrix`] as a vec of row
/// slices — `set_item` converts this to a Python list of lists directly, with
/// no owned copy on the Rust side.
fn matrix_rows<T>(m: &hotcoco_core::ThreshMatrix<T>) -> Vec<&[T]> {
    m.iter_rows().collect()
}

fn eval_img_to_py(py: Python<'_>, e: &hotcoco_core::EvalImg) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("image_id", e.image_id)?;
    // The pooled category of a `useCats`-off run is `-1`, as in pycocotools'
    // records and in `ious`.
    if e.category_id == hotcoco_core::POOLED_CAT {
        dict.set_item("category_id", -1)?;
    } else {
        dict.set_item("category_id", e.category_id)?;
    }
    dict.set_item("aRng", e.area_rng.to_vec())?;
    dict.set_item("maxDet", e.max_det)?;
    dict.set_item("dtIds", e.dt_ids.clone())?;
    dict.set_item("gtIds", e.gt_ids.clone())?;
    // The ThreshMatrix fields are [T x D] / [T x G]; each row becomes one Python
    // list, so the shape Python sees is the same list-of-lists as before the
    // flat-storage change.
    dict.set_item("dtMatches", matrix_rows(&e.dt_matches))?;
    dict.set_item("gtMatches", matrix_rows(&e.gt_matches))?;
    dict.set_item("dtMatched", matrix_rows(&e.dt_matched))?;
    dict.set_item("gtMatched", matrix_rows(&e.gt_matched))?;
    dict.set_item("dtScores", e.dt_scores.clone())?;
    dict.set_item("dtIgnore", matrix_rows(&e.dt_ignore))?;
    dict.set_item("gtIgnore", e.gt_ignore.clone())?;
    dict.set_item("gtInDenominator", e.gt_in_denominator.clone())?;
    Ok(dict.into_any().unbind())
}

fn accumulated_eval_to_py(
    py: Python<'_>,
    eval: Option<&hotcoco_core::AccumulatedEval>,
    params: Py<PyParams>,
) -> PyResult<Py<PyAny>> {
    match eval {
        None => Ok(py.None()),
        Some(e) => {
            let dict = PyDict::new(py);

            // Key order mirrors pycocotools' COCOeval.eval dict for drop-in fidelity:
            // params, counts, date, precision, recall, scores.

            // `params`: the Params object the evaluator ran with, by reference —
            // pycocotools stores `self.params` here, not a copy, so
            // `ev.eval['params'] is ev.params` and attribute edits show through.
            dict.set_item("params", params)?;

            let counts = vec![e.shape.t, e.shape.r, e.shape.k, e.shape.a, e.shape.m];
            dict.set_item("counts", counts)?;

            // `date`: byte-for-byte the pycocotools format
            // (datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')). Non-deterministic
            // by construction, so the golden-fixture harness excludes it from comparison.
            let now = py
                .import("datetime")?
                .getattr("datetime")?
                .call_method0("now")?;
            let date_str: String = now
                .call_method1("strftime", ("%Y-%m-%d %H:%M:%S",))?
                .extract()?;
            dict.set_item("date", date_str)?;

            // precision / scores: flat Vec<f64> → numpy (T, R, K, A, M);
            // recall: flat Vec<f64> → numpy (T, K, A, M).
            let trkam = [e.shape.t, e.shape.r, e.shape.k, e.shape.a, e.shape.m];
            let tkam = [e.shape.t, e.shape.k, e.shape.a, e.shape.m];
            dict.set_item("precision", shaped_array(py, e.precision.clone(), trkam)?)?;
            dict.set_item("recall", shaped_array(py, e.recall.clone(), tkam)?)?;
            dict.set_item("scores", shaped_array(py, e.scores.clone(), trkam)?)?;

            Ok(dict.into_any().unbind())
        }
    }
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

/// Warn when a module of the real `library` is already loaded: whatever
/// imported it keeps it, since patching `sys.modules` reaches only imports
/// made after. hotcoco's own modules there, from an earlier call, are not the
/// real one; they are told apart by identity, since `mask`, a PyO3
/// submodule, is named `mask`.
fn warn_if_imported(py: Python<'_>, init: &str, library: &str) -> PyResult<()> {
    let modules = py.import("sys")?.getattr("modules")?;
    let hotcoco = py.import("hotcoco")?;
    let ours = [hotcoco.clone().into_any(), hotcoco.getattr("mask")?];
    let prefix = format!("{library}.");
    let mut real = Vec::new();
    for item in modules.call_method0("items")?.try_iter()? {
        let (name, module): (String, Bound<'_, PyAny>) = item?.extract()?;
        if name != library && !name.starts_with(&prefix) {
            continue;
        }
        let named_ours = module
            .getattr(pyo3::intern!(py, "__name__"))
            .ok()
            .and_then(|n| n.extract::<String>().ok())
            .is_some_and(|n| n.starts_with("hotcoco."));
        if !named_ours && !ours.iter().any(|m| m.is(&module)) {
            real.push(name);
        }
    }
    if real.is_empty() {
        return Ok(());
    }
    real.sort();
    warn::<DropInWarning>(
        py,
        &format!(
            "{init}() ran after {library} was imported ({}). A module that imported it \
             already keeps the real {library}; call {init}() before anything imports it.",
            real.join(", ")
        ),
    )
}

/// Patch `sys.modules` so that `from pycocotools.coco import COCO` and friends
/// transparently use hotcoco.
///
/// The submodule names are also set as *attributes* on the hotcoco module:
/// `import pycocotools.coco as pc` binds via `getattr(pycocotools, "coco")`,
/// not `sys.modules["pycocotools.coco"]`, so the sys.modules entries alone
/// cover the `from pycocotools.coco import COCO` form but not the `import
/// … as` form. (`mask` is already a real attribute.)
#[pyfunction]
fn init_as_pycocotools(py: Python<'_>) -> PyResult<()> {
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    let hotcoco = py.import("hotcoco")?;
    let mask_mod = hotcoco.getattr("mask")?;
    warn_if_imported(py, "init_as_pycocotools", "pycocotools")?;
    modules.set_item("pycocotools", &hotcoco)?;
    modules.set_item("pycocotools.coco", &hotcoco)?;
    modules.set_item("pycocotools.cocoeval", &hotcoco)?;
    modules.set_item("pycocotools.mask", &mask_mod)?;
    hotcoco.setattr("coco", &hotcoco)?;
    hotcoco.setattr("cocoeval", &hotcoco)?;
    // `pycocotools.coco` and `pycocotools.cocoeval` both do `from . import mask
    // as maskUtils`, and Detectron2 imports the name from `cocoeval`.
    hotcoco.setattr("maskUtils", &mask_mod)?;
    Ok(())
}

/// Patch `sys.modules` so that `from lvis import LVIS, LVISEval, LVISResults`
/// transparently use hotcoco.
///
/// After calling this, existing Detectron2 / MMDetection LVIS pipelines work
/// without any other code changes:
///
/// ```python
/// from hotcoco import init_as_lvis
/// init_as_lvis()
///
/// from lvis import LVIS, LVISEval, LVISResults
/// lvis_results = LVISResults(lvis_gt, predictions, max_dets=300)
/// lvis_eval = LVISEval(lvis_gt, lvis_results, "bbox")
/// lvis_eval.run()
/// ```
#[pyfunction]
fn init_as_lvis(py: Python<'_>) -> PyResult<()> {
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    let hotcoco = py.import("hotcoco")?;
    warn_if_imported(py, "init_as_lvis", "lvis")?;
    modules.set_item("lvis", &hotcoco)?;
    modules.set_item("lvis.eval", &hotcoco)?;
    modules.set_item("lvis.coco", &hotcoco)?;
    modules.set_item("lvis.results", &hotcoco)?;
    // Attribute aliases for the `import lvis.eval as …` binding form — see
    // init_as_pycocotools.
    hotcoco.setattr("coco", &hotcoco)?;
    hotcoco.setattr("eval", &hotcoco)?;
    hotcoco.setattr("results", &hotcoco)?;
    Ok(())
}

/// Sync live Python `params` into `inner.params` for both evaluators before a
/// read-only comparison, handling `eval_a is eval_b` without a double borrow.
fn sync_eval_pair(py: Python<'_>, eval_a: &Bound<'_, PyCOCOeval>, eval_b: &Bound<'_, PyCOCOeval>) {
    {
        let mut a = eval_a.borrow_mut();
        let a_ref = &mut *a;
        a_ref
            .inner
            .params
            .clone_from(&a_ref.params.borrow(py).inner);
    }
    if !eval_a.is(eval_b) {
        let mut b = eval_b.borrow_mut();
        let b_ref = &mut *b;
        b_ref
            .inner
            .params
            .clone_from(&b_ref.params.borrow(py).inner);
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn tide_to_pydict(py: Python<'_>, te: &hotcoco_core::TideErrors) -> PyResult<Py<PyAny>> {
    let delta_ap = map_to_dict(py, &te.delta_ap)?;
    let counts = map_to_dict(py, &te.counts)?;
    let dict = PyDict::new(py);
    dict.set_item("delta_ap", delta_ap)?;
    dict.set_item("counts", counts)?;
    dict.set_item("ap_base", te.ap_base)?;
    dict.set_item("pos_thr", te.pos_thr)?;
    dict.set_item("bg_thr", te.bg_thr)?;
    Ok(dict.into_any().unbind())
}

fn img_summaries_to_pydict(
    py: Python<'_>,
    summaries: &std::collections::HashMap<u64, hotcoco_core::ImageSummary>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (&img_id, s) in summaries {
        let d = PyDict::new(py);
        d.set_item("tp", s.tp)?;
        d.set_item("fp", s.fp)?;
        d.set_item("fn", s.fn_count)?;
        d.set_item("f1", s.f1)?;
        d.set_item("ap", s.ap)?;
        out.set_item(img_id, d)?;
    }
    Ok(out.into_any().unbind())
}

#[pyfunction]
#[pyo3(
    signature = (eval_a, eval_b, include_crop_summaries=false, crop_iou_thr=0.5, crop_score_thr=0.5),
    text_signature = "(eval_a, eval_b, include_crop_summaries=False, crop_iou_thr=0.5, crop_score_thr=0.5)"
)]
fn _compare_html_extras(
    py: Python<'_>,
    eval_a: &Bound<'_, PyCOCOeval>,
    eval_b: &Bound<'_, PyCOCOeval>,
    include_crop_summaries: bool,
    crop_iou_thr: f64,
    crop_score_thr: f64,
) -> PyResult<Py<PyAny>> {
    sync_eval_pair(py, eval_a, eval_b);
    let a = eval_a.borrow();
    let b = eval_b.borrow();
    let a_inner = &a.inner;
    let b_inner = &b.inner;
    let extras = py
        .detach(|| {
            hotcoco_core::compare_html_extras(
                a_inner,
                b_inner,
                include_crop_summaries,
                crop_iou_thr,
                crop_score_thr,
            )
        })
        .map_err(to_pyerr)?;

    let prov_a = a.inner.provenance();
    let prov_b = b.inner.provenance();
    let devs_a = a.inner.reference_deviations();
    let devs_b = b.inner.reference_deviations();

    let curves = PyList::empty(py);
    for c in &extras.pr_curves {
        let d = PyDict::new(py);
        d.set_item("label", format!("IoU {:.2}", c.iou_thr))?;
        let rec: Vec<f64> = c.rec.iter().map(|&v| round4(v)).collect();
        let pa: Vec<Option<f64>> = c
            .prec_a
            .iter()
            .map(|opt| opt.filter(|v| v.is_finite()).map(round4))
            .collect();
        let pb: Vec<Option<f64>> = c
            .prec_b
            .iter()
            .map(|opt| opt.filter(|v| v.is_finite()).map(round4))
            .collect();
        d.set_item("rec", rec)?;
        d.set_item("a", pa)?;
        d.set_item("b", pb)?;
        curves.append(d)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("num_images", extras.num_images)?;
    dict.set_item("iou_type", extras.iou_type.to_string())?;
    dict.set_item("is_benchmark_standard_a", prov_a.is_benchmark_standard())?;
    dict.set_item("is_benchmark_standard_b", prov_b.is_benchmark_standard())?;
    dict.set_item("provenance_a", provenance_str(prov_a)?)?;
    dict.set_item("provenance_b", provenance_str(prov_b)?)?;
    dict.set_item("deviations_a", devs_a)?;
    dict.set_item("deviations_b", devs_b)?;
    dict.set_item("pr_curves", curves)?;
    dict.set_item(
        "tide_a",
        match &extras.tide_a {
            Some(te) => tide_to_pydict(py, te)?,
            None => py.None(),
        },
    )?;
    dict.set_item(
        "tide_b",
        match &extras.tide_b {
            Some(te) => tide_to_pydict(py, te)?,
            None => py.None(),
        },
    )?;
    dict.set_item("crop_iou_thr_a", extras.crop_iou_thr_a)?;
    dict.set_item("crop_iou_thr_b", extras.crop_iou_thr_b)?;
    dict.set_item(
        "img_summary_a",
        match &extras.img_summary_a {
            Some(s) => img_summaries_to_pydict(py, s)?,
            None => py.None(),
        },
    )?;
    dict.set_item(
        "img_summary_b",
        match &extras.img_summary_b {
            Some(s) => img_summaries_to_pydict(py, s)?,
            None => py.None(),
        },
    )?;
    Ok(dict.into_any().unbind())
}

fn statuses_to_pydicts(
    py: Python<'_>,
    st: &hotcoco_core::CropAnnotationStatuses,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let dt_dict = PyDict::new(py);
    for (&id, &status) in &st.dt_status {
        let s = match status {
            hotcoco_core::DtStatus::Tp => "tp",
            hotcoco_core::DtStatus::Fp => "fp",
        };
        dt_dict.set_item(id, s)?;
    }
    let gt_dict = PyDict::new(py);
    for (&id, &status) in &st.gt_status {
        let s = match status {
            hotcoco_core::GtStatus::Matched => "matched",
            hotcoco_core::GtStatus::Fn => "fn",
        };
        gt_dict.set_item(id, s)?;
    }
    Ok((dt_dict.into_any().unbind(), gt_dict.into_any().unbind()))
}

#[pyfunction]
#[pyo3(
    signature = (eval_a, eval_b, img_ids, crop_iou_thr=0.5, crop_score_thr=0.5),
    text_signature = "(eval_a, eval_b, img_ids, crop_iou_thr=0.5, crop_score_thr=0.5)"
)]
fn _crop_statuses(
    py: Python<'_>,
    eval_a: &Bound<'_, PyCOCOeval>,
    eval_b: &Bound<'_, PyCOCOeval>,
    img_ids: Vec<u64>,
    crop_iou_thr: f64,
    crop_score_thr: f64,
) -> PyResult<Py<PyAny>> {
    sync_eval_pair(py, eval_a, eval_b);
    let a = eval_a.borrow();
    let b = eval_b.borrow();
    let a_inner = &a.inner;
    let b_inner = &b.inner;
    let id_set: std::collections::HashSet<u64> = img_ids.into_iter().collect();
    let (sa, sb) = py
        .detach(|| -> hotcoco_core::error::Result<_> {
            let sa = a_inner.crop_annotation_statuses(crop_iou_thr, crop_score_thr, &id_set)?;
            let sb = b_inner.crop_annotation_statuses(crop_iou_thr, crop_score_thr, &id_set)?;
            Ok((sa, sb))
        })
        .map_err(to_pyerr)?;

    let (dt_a, gt_a) = statuses_to_pydicts(py, &sa)?;
    let (dt_b, gt_b) = statuses_to_pydicts(py, &sb)?;
    let dict = PyDict::new(py);
    dict.set_item("dt_status_a", dt_a)?;
    dict.set_item("gt_status_a", gt_a)?;
    dict.set_item("dt_status_b", dt_b)?;
    dict.set_item("gt_status_b", gt_b)?;
    Ok(dict.into_any().unbind())
}

/// Compare two model evaluations on the same dataset.
///
/// Both evaluators must have had ``evaluate()`` called. Returns a dict with
/// metric deltas, per-category AP deltas, and optional bootstrap confidence
/// intervals on the summary metric deltas.
///
/// Parameters
/// ----------
/// eval_a : COCOeval
///     First model evaluation (the "baseline").
/// eval_b : COCOeval
///     Second model evaluation (the "improved").
/// n_bootstrap : int
///     Number of bootstrap samples for confidence intervals (0 = disabled).
/// seed : int
///     Random seed for bootstrap reproducibility.
/// confidence : float
///     Confidence level for bootstrap intervals, for example 0.95 for a 95% CI.
///
/// Returns
/// -------
/// dict
///     Keys: ``metrics_a``, ``metrics_b``, ``deltas``, ``ci`` (None if
///     bootstrap disabled), ``per_category``, ``n_bootstrap``, ``num_images``.
#[pyfunction]
#[pyo3(
    signature = (eval_a, eval_b, n_bootstrap=0, seed=42, confidence=0.95),
    text_signature = "(eval_a, eval_b, n_bootstrap=0, seed=42, confidence=0.95)"
)]
fn compare(
    py: Python<'_>,
    eval_a: &Bound<'_, PyCOCOeval>,
    eval_b: &Bound<'_, PyCOCOeval>,
    n_bootstrap: usize,
    seed: u64,
    confidence: f64,
) -> PyResult<Py<PyAny>> {
    sync_eval_pair(py, eval_a, eval_b);
    let a = eval_a.borrow();
    let b = eval_b.borrow();
    let a_inner = &a.inner;
    let b_inner = &b.inner;
    let opts = hotcoco_core::CompareOpts {
        n_bootstrap,
        seed,
        confidence,
    };
    // Mismatched parameter catalogs (iou_thrs, rec_thrs, max_dets, area
    // ranges) are bad input, a `ValueError`; an input not yet evaluated is a
    // call made too early, a `RuntimeError`, as for `tide_errors()`.
    let result = py
        .detach(|| hotcoco_core::compare(a_inner, b_inner, &opts))
        .map_err(to_pyerr)?;

    let metrics_a = map_to_dict(py, &result.metrics_a)?;
    let metrics_b = map_to_dict(py, &result.metrics_b)?;
    let deltas = map_to_dict(py, &result.deltas)?;

    let ci = match &result.ci {
        Some(ci_map) => {
            let d = PyDict::new(py);
            for (k, ci) in ci_map {
                let ci_dict = PyDict::new(py);
                ci_dict.set_item("lower", ci.lower)?;
                ci_dict.set_item("upper", ci.upper)?;
                ci_dict.set_item("confidence", ci.confidence)?;
                ci_dict.set_item("prob_positive", ci.prob_positive)?;
                ci_dict.set_item("std_err", ci.std_err)?;
                d.set_item(k, ci_dict)?;
            }
            d.into_any().unbind()
        }
        None => py.None(),
    };

    let per_cat_list = PyList::empty(py);
    for cat in &result.per_category {
        let d = PyDict::new(py);
        d.set_item("cat_id", cat.cat_id)?;
        d.set_item("cat_name", &cat.cat_name)?;
        d.set_item("ap_a", cat.ap_a)?;
        d.set_item("ap_b", cat.ap_b)?;
        d.set_item("delta", cat.delta)?;
        per_cat_list.append(d)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("metric_keys", &result.metric_keys)?;
    dict.set_item("metrics_a", metrics_a)?;
    dict.set_item("metrics_b", metrics_b)?;
    dict.set_item("deltas", deltas)?;
    dict.set_item("ci", ci)?;
    dict.set_item("per_category", per_cat_list)?;
    dict.set_item("n_bootstrap", result.n_bootstrap)?;
    dict.set_item("num_images", result.num_images)?;

    Ok(dict.into_any().unbind())
}

#[pymodule]
fn hotcoco(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The version of the binary that is loaded, not of whatever metadata sits beside it.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCOCO>()?;
    m.add_class::<PyCOCOeval>()?;
    m.add_class::<PyStreamingEval>()?;
    m.add_class::<PyParams>()?;
    m.add_class::<PyHierarchy>()?;
    m.add_class::<report::PyReport>()?;
    m.add_class::<data::PyMasks>()?;
    m.add_class::<data::PyClass_>()?;
    m.add_class::<data::PyClasses>()?;
    m.add_class::<data::PyAnnotations>()?;
    m.add_class::<data::PyPredictions>()?;
    m.add_class::<data::PyImage>()?;
    m.add_class::<data::PyDataset>()?;
    m.add_class::<data::PySequence>()?;
    m.add_class::<native::PyDetectionEval>()?;
    m.add_function(wrap_pyfunction!(init_as_pycocotools, m)?)?;
    m.add_function(wrap_pyfunction!(init_as_lvis, m)?)?;
    m.add_function(wrap_pyfunction!(compare, m)?)?;
    m.add_function(wrap_pyfunction!(_compare_html_extras, m)?)?;
    m.add_function(wrap_pyfunction!(_crop_statuses, m)?)?;
    m.add("HotcocoWarning", py.get_type::<HotcocoWarning>())?;
    m.add(
        "ReferenceDeviationWarning",
        py.get_type::<ReferenceDeviationWarning>(),
    )?;
    m.add("CallOrderWarning", py.get_type::<CallOrderWarning>())?;
    m.add("ConversionWarning", py.get_type::<ConversionWarning>())?;
    m.add("DatasetWarning", py.get_type::<DatasetWarning>())?;
    m.add("DropInWarning", py.get_type::<DropInWarning>())?;

    // The functional layer — metric functions and matching kernels, callable
    // without a COCOeval. `__init__.py` also registers these in sys.modules so
    // `import hotcoco.metrics` works and not just `from hotcoco import metrics`;
    // add_submodule only sets an attribute.
    let metrics_mod = metrics::register(py)?;
    m.add_submodule(&metrics_mod)?;
    let primitives_mod = primitives::register(py)?;
    m.add_submodule(&primitives_mod)?;
    let panoptic_mod = panoptic::register(py)?;
    m.add_submodule(&panoptic_mod)?;
    let semantic_mod = semantic::register(py)?;
    m.add_submodule(&semantic_mod)?;
    let tracking_mod = tracking::register(py)?;
    m.add_submodule(&tracking_mod)?;
    let io_mod = io::register(py)?;
    m.add_submodule(&io_mod)?;

    // mask submodule — the pycocotools.mask mirror. `bbox_iou` is the
    // primitive object itself, not a second binding of the kernel.
    let mask_mod = PyModule::new(py, "mask")?;
    mask_mod.add("bbox_iou", primitives_mod.getattr("bbox_iou")?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::encode, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::decode, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::area, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::to_bbox, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::to_bbox_camel, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::merge, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::iou, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_poly, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_poly_camel, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_bbox, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_bbox_camel, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::rle_to_string, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::rle_from_string, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_py_objects, &mask_mod)?)?;
    mask_mod.add_function(wrap_pyfunction!(mask::fr_py_objects_snake, &mask_mod)?)?;
    m.add_submodule(&mask_mod)?;

    Ok(())
}
