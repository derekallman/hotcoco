//! Python bindings for the data model: `Masks`, `Class`, `Classes`,
//! `Annotations`, `Predictions`, `Image`, and `Dataset`.
//!
//! Each class is a thin shell over its core type in `hotcoco::data`. All of
//! them are immutable, so one can be shared by several evaluators and read
//! from several threads, and every method that narrows or reshapes one
//! returns a new object.
//!
//! The notation is the same on every class. An attribute reads. Brackets
//! take a position or a slice ([`rows_of`]). A condition goes through
//! `filter`. An array handed to Python is a new numpy array that owns its
//! memory.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyString, PyTuple};

use hotcoco_core::data::{
    Annotations, Class, ClassFilter, Classes, Column, Dataset, IdNames, Masks, ObjectColumns,
    ObjectFilter, Predictions, RecordKeys,
};
use hotcoco_core::{Annotation, BoxFormat, Error, GroundTruthColumns};

use crate::convert::{
    NameList, RleDict, as_array, bool_vec, boxes_arg, count_arg, dataset_stats_to_py, dict_list,
    extra_to_py, extract_int, f64_vec, field_error, flag_vec, is_bool, keypoints_arg, mask_stack,
    py_to_keyed_dataset, py_to_record_with, py_to_segmentation, record_list, record_to_py,
    shaped_array, type_name, with_context,
};
use crate::ids::{IdReader, PyId, id_column, id_py, ids_py, int_column, told};
use crate::{formats, serde_to_py, to_pyerr, warn_on_load};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// `value` as the JSON a pickle carries.
fn json_bytes<'py, T: serde::Serialize>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = serde_json::to_vec(value).map_err(|e| to_pyerr(Error::Json(e)))?;
    Ok(PyBytes::new(py, &bytes))
}

/// The value a pickle's JSON holds.
fn from_json<T: serde::de::DeserializeOwned>(data: &[u8]) -> PyResult<T> {
    serde_json::from_slice(data).map_err(|e| to_pyerr(Error::Json(e)))
}

/// What `__reduce__` returns: the class's `_from_json` and its arguments.
fn reduce<'py, T: pyo3::PyClass, A: IntoPyObject<'py>>(
    slf: &Bound<'py, T>,
    args: A,
) -> PyResult<Bound<'py, PyAny>> {
    let restore = slf.as_any().get_type().getattr("_from_json")?;
    (restore, args).into_pyobject(slf.py()).map(Bound::into_any)
}

/// Keyword-only arguments that arrive through `**kwargs`, as
/// `COCO.from_arrays` takes its columns: one Rust parameter per keyword
/// would pass clippy's argument limit, and `text_signature` keeps the names
/// visible to `help()` and `inspect.signature`. A `None` reads as not given.
pub(crate) struct Keywords<'py> {
    call: &'static str,
    given: Vec<(&'static str, Bound<'py, PyAny>)>,
}

impl<'py> Keywords<'py> {
    /// The keywords of `call`, each one of `names`. Any other is the
    /// `TypeError` Python raises for an unexpected keyword.
    pub(crate) fn read(
        call: &'static str,
        names: &[&'static str],
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let mut given = Vec::new();
        for (key, value) in kwargs.into_iter().flatten() {
            let key: String = key.extract()?;
            let Some(&name) = names.iter().find(|&&name| name == key) else {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{call}() got an unexpected keyword argument '{key}'"
                )));
            };
            if !value.is_none() {
                given.push((name, value));
            }
        }
        Ok(Keywords { call, given })
    }

    pub(crate) fn get(&self, name: &str) -> Option<&Bound<'py, PyAny>> {
        let found = self.given.iter().find(|(given, _)| *given == name);
        found.map(|(_, value)| value)
    }

    /// The keyword `name`, or the `TypeError` Python raises for a missing
    /// argument.
    fn required(&self, name: &str) -> PyResult<&Bound<'py, PyAny>> {
        self.get(name).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "{}() missing required keyword argument '{name}'",
                self.call
            ))
        })
    }
}

/// What brackets were given: one position, or the positions of a slice.
enum Rows {
    One(usize),
    Many(Vec<usize>),
}

impl Rows {
    fn into_vec(self) -> Vec<usize> {
        match self {
            Rows::One(row) => vec![row],
            Rows::Many(rows) => rows,
        }
    }
}

/// The rows `key` names among `len`: an int, counted from the end when
/// negative, or a slice. Anything else is a `TypeError`, a bool and a boolean
/// array included: a condition goes through `filter`.
fn rows_of(key: &Bound<'_, PyAny>, len: usize) -> PyResult<Rows> {
    if let Ok(slice) = key.cast::<PySlice>() {
        let span = slice.indices(len as isize)?;
        let mut rows = Vec::with_capacity(span.slicelength);
        let mut at = span.start;
        for _ in 0..span.slicelength {
            rows.push(at as usize);
            at += span.step;
        }
        return Ok(Rows::Many(rows));
    }
    if !is_bool(key)
        && key.is_instance_of::<pyo3::types::PyInt>()
        && key.extract::<isize>().is_err()
    {
        // An int no `isize` holds is still a position, and no list has it.
        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
            "index {key} is out of range for {len} rows"
        )));
    }
    if !is_bool(key)
        && let Ok(at) = key.extract::<isize>()
    {
        let row = if at < 0 { at + len as isize } else { at };
        return usize::try_from(row)
            .ok()
            .filter(|&row| row < len)
            .map(Rows::One)
            .ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!(
                    "index {at} is out of range for {len} rows"
                ))
            });
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "an index is a position or a slice, got {}; select by a condition with filter(...)",
        type_name(key)
    )))
}

/// The ids a `filter` keyword or a slice names: one id, or a list, an array, or any
/// other iterable of them, such as a set or a generator. With `classes`, a
/// `Classes` is taken too and means its labels. `ids` reads each.
pub(crate) fn ids_arg(
    obj: &Bound<'_, PyAny>,
    name: &str,
    classes: bool,
    ids: &IdReader,
) -> PyResult<Vec<u64>> {
    let named = |e: PyErr| with_context(obj.py(), name, e);
    if let Ok(given) = obj.cast::<PyClasses>() {
        if classes {
            let given = &given.get().inner;
            let labels = given.ids();
            ids.check(given.id_names(), &labels).map_err(named)?;
            return Ok(labels);
        }
        // A `Classes` iterates its labels, so it would read as a list of ids.
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} takes an id or a list of ids, got Classes; a Classes goes in labels="
        )));
    }
    let scalar = match obj.cast::<PyUntypedArray>() {
        Ok(array) => array.ndim() == 0,
        Err(_) => obj.is_instance_of::<PyString>() || obj.len().is_err(),
    };
    // A set, a generator, a range, a dict view: read as the list of what it
    // yields. A str, bytes, or dict iterates too, and is no list of ids.
    let listed = obj.is_instance_of::<PyList>()
        || obj.is_instance_of::<pyo3::types::PyTuple>()
        || obj.cast::<PyUntypedArray>().is_ok();
    let text = obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyDict>();
    if !listed
        && !text
        && let Ok(items) = obj.try_iter()
    {
        let items = PyList::new(obj.py(), items.collect::<PyResult<Vec<_>>>()?)?;
        return ids.column(items.as_any(), name);
    }
    if scalar {
        Ok(vec![ids.read(obj).map_err(named)?])
    } else {
        ids.column(obj, name)
    }
}

/// A label and its new label, or `None` to drop it, as core's `map_labels`
/// reads them.
type LabelMapping = Vec<(u64, Option<u64>)>;

/// The argument of a `map_labels`: a dict of a label to its new label, or to
/// `None`. `labels` are those of the data, whose kind the dict's keys have;
/// `names` has their texts. The new labels may be of either kind.
fn label_map(
    mapping: &Bound<'_, PyDict>,
    names: &IdNames,
    labels: Option<u64>,
) -> PyResult<(LabelMapping, IdNames)> {
    let py = mapping.py();
    let named = |e: PyErr| with_context(py, "map_labels()", e);
    let (old, new) = (IdReader::like(names, labels), IdReader::either());
    let mut map = LabelMapping::with_capacity(mapping.len());
    for (from, to) in mapping {
        let from = old.read(&from).map_err(named)?;
        let to = if to.is_none() {
            None
        } else {
            Some(new.read(&to).map_err(named)?)
        };
        map.push((from, to));
    }
    let mut names = old.into_names();
    names.join(&new.into_names()).map_err(to_pyerr)?;
    Ok((map, names))
}

/// The condition of a `filter` call as one flag per row: `condition` itself,
/// or what it returns when called with `rows`.
fn condition_rows(condition: &Bound<'_, PyAny>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    if condition.is_callable() {
        bool_vec(&condition.call1((rows,))?, "the filter function's result")
    } else {
        bool_vec(condition, "the filter condition")
    }
}

/// The `image_ids=` and `labels=` keywords of a `filter` call, each beside
/// the reader of its ids.
fn object_filter(
    image_ids: Option<(&Bound<'_, PyAny>, IdReader)>,
    labels: Option<(&Bound<'_, PyAny>, IdReader)>,
) -> PyResult<Option<ObjectFilter>> {
    if image_ids.is_none() && labels.is_none() {
        return Ok(None);
    }
    let mut filter = ObjectFilter::new();
    if let Some((given, ids)) = image_ids {
        filter = filter.image_ids(ids_arg(given, "image_ids", false, &ids)?);
    }
    if let Some((given, ids)) = labels {
        filter = filter.labels(ids_arg(given, "labels", true, &ids)?);
    }
    Ok(Some(filter))
}

// ---------------------------------------------------------------------------
// Masks
// ---------------------------------------------------------------------------

#[doc = "A batch of masks, checked once when made.

One mask is a batch of one. Make a batch by naming what you have, so no input
is guessed: ``Masks.from_arrays``, ``Masks.from_rle``, or
``Masks.from_polygons``. Read it back as ``to_arrays()`` or ``to_rle()``.
Masks in one batch can differ in size, as the masks of a whole dataset do.

Two batches are equal (``==``) when they hold the same masks: as many, each
the same size and the same pixels, whichever form each was given in.

Example
-------
::

    import numpy as np
    from hotcoco import Masks

    m = Masks.from_arrays(np.zeros((3, 480, 640), dtype=bool))
    len(m), m.area, m.xyxy
    m[0], m[1:]              # a position or a slice gives a Masks
    m.to_rle()               # COCO RLE dicts
"]
#[pyclass(name = "Masks", module = "hotcoco", frozen)]
pub(crate) struct PyMasks {
    pub(crate) inner: Masks,
}

/// The masks of a `masks=` argument: a `Masks`, or an array `mask_stack`
/// reads.
pub(crate) fn masks_arg(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Masks> {
    if let Ok(masks) = obj.cast::<PyMasks>() {
        return Ok(masks.get().inner.clone());
    }
    // The pixels are borrowed from numpy, so the GIL is held while they are
    // encoded.
    let stack = mask_stack(obj, name)?;
    Masks::from_rows(stack.as_slice(), stack.n, stack.h, stack.w).map_err(to_pyerr)
}

#[pymethods]
impl PyMasks {
    /// Masks from pixels: an array of shape ``(n, H, W)``, or ``(H, W)`` for
    /// one mask, of dtype bool or uint8, in any memory layout. A nonzero
    /// pixel is foreground.
    ///
    /// Raises ``TypeError`` naming the dtype for any other dtype, and
    /// ``ValueError`` for any other shape.
    #[staticmethod]
    fn from_arrays(masks: &Bound<'_, PyAny>) -> PyResult<Self> {
        if masks.is_instance_of::<PyMasks>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "masks must be a numpy array of dtype bool or uint8, got Masks",
            ));
        }
        masks_arg(masks, "masks").map(|inner| PyMasks { inner })
    }

    /// Masks from COCO RLE dicts, one per mask: ``{"size": [h, w],
    /// "counts": ...}`` with ``counts`` as ``str``, ``bytes``, or a list of
    /// run lengths.
    ///
    /// Raises ``ValueError`` naming the mask whose runs are longer than its
    /// size or whose ``counts`` do not decode.
    #[staticmethod]
    fn from_rle(rles: &Bound<'_, PyAny>) -> PyResult<Self> {
        let list = record_list(rles).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "from_rle() expects a list of RLE dicts, got {}",
                type_name(rles)
            ))
        })?;
        let rles = dict_list(&list, "rles", |dict| RleDict::read(dict)?.into_rle())?;
        let inner = Masks::from_rles(rles).map_err(to_pyerr)?;
        Ok(PyMasks { inner })
    }

    /// Masks from polygons. ``polygons`` has one entry per mask, each a list
    /// of polygons, each a flat ``[x, y, x, y, ...]`` list. Every mask is
    /// drawn on a ``height`` by ``width`` canvas.
    ///
    /// The polygons are kept as given and drawn when pixels are read.
    #[staticmethod]
    #[pyo3(signature = (polygons, *, height, width))]
    fn from_polygons(
        polygons: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let py = polygons.py();
        let list = record_list(polygons).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "from_polygons() expects a list with one list of polygons per mask, got {}",
                type_name(polygons)
            ))
        })?;
        let h: u32 = extract_int(height).map_err(|e| with_context(py, "height", e))?;
        let w: u32 = extract_int(width).map_err(|e| with_context(py, "width", e))?;
        let mut items = Vec::with_capacity(list.len());
        for (i, entry) in list.iter().enumerate() {
            let at = format_args!("polygons[{i}]").to_string();
            if entry.is_instance_of::<PyDict>() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{at}: expected a list of polygons, got a dict; RLE dicts go through \
                     Masks.from_rle"
                )));
            }
            let segmentation = py_to_segmentation(&entry).map_err(|e| field_error(py, &at, e))?;
            items.push((segmentation, h, w));
        }
        let inner = Masks::from_segmentations(items).map_err(to_pyerr)?;
        Ok(PyMasks { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = rows_of(key, self.inner.len())?.into_vec();
        let inner = self.inner.select(&rows).map_err(to_pyerr)?;
        Ok(PyMasks { inner })
    }

    /// The number of foreground pixels of each mask: an ``(n,)`` int64 array.
    #[getter]
    fn area(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        let areas = py.detach(|| inner.areas()).map_err(to_pyerr)?;
        int_column(py, &areas, "area")
    }

    /// The tight box around each mask's foreground, ``[x1, y1, x2, y2]``: an
    /// ``(n, 4)`` float64 array. A mask with no foreground gives four zeros.
    #[getter]
    fn xyxy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        let boxes = py.detach(|| inner.boxes_xywh()).map_err(to_pyerr)?;
        let flat: Vec<f64> = boxes
            .iter()
            .flat_map(|b| [b[0], b[1], b[0] + b[2], b[1] + b[3]])
            .collect();
        shaped_array(py, flat, [boxes.len(), 4])
    }

    /// The ``(height, width)`` of each mask: an ``(n, 2)`` int64 array.
    #[getter]
    fn sizes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sizes = self.inner.sizes();
        let flat: Vec<i64> = sizes
            .iter()
            .flat_map(|&(h, w)| [i64::from(h), i64::from(w)])
            .collect();
        shaped_array(py, flat, [sizes.len(), 2])
    }

    /// The masks as pixels: an ``(n, H, W)`` bool array, row-major. An empty
    /// batch gives shape ``(0, 0, 0)``.
    ///
    /// Raises ``ValueError`` when the masks are not all one size.
    fn to_arrays(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        let (pixels, h, w) = py
            .detach(|| {
                inner.to_rows().map(|(bytes, h, w)| {
                    let pixels: Vec<bool> = bytes.into_iter().map(|b| b != 0).collect();
                    (pixels, h, w)
                })
            })
            .map_err(to_pyerr)?;
        shaped_array(py, pixels, [self.inner.len(), h as usize, w as usize])
    }

    /// The masks as COCO RLE dicts: ``{"size": [h, w], "counts": str}``, the
    /// form a results file holds.
    fn to_rle(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let inner = &self.inner;
        let rles = py
            .detach(|| {
                inner.to_rles().map(|rles| {
                    rles.iter()
                        .map(|rle| (rle.h, rle.w, hotcoco_core::mask::rle_to_string(rle)))
                        .collect::<Vec<_>>()
                })
            })
            .map_err(to_pyerr)?;
        let list = PyList::empty(py);
        for (h, w, counts) in rles {
            let dict = PyDict::new(py);
            dict.set_item(pyo3::intern!(py, "size"), [h, w])?;
            dict.set_item(pyo3::intern!(py, "counts"), counts)?;
            list.append(dict)?;
        }
        Ok(list.unbind())
    }

    /// Whether ``other`` is a ``Masks`` of the same masks: as many, each the
    /// same size and the same pixels. The form a mask arrived in does not
    /// matter, so polygons equal the RLE of their pixels and every run list
    /// of one mask is equal. Defining ``==`` makes ``Masks`` unhashable.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let Ok(other) = other.cast::<PyMasks>() else {
            return py.NotImplemented();
        };
        let (a, b) = (&self.inner, &other.get().inner);
        // Polygons are rasterized to be compared.
        let equal = py.detach(|| a == b);
        pyo3::types::PyBool::new(py, equal)
            .to_owned()
            .into_any()
            .unbind()
    }

    fn __repr__(&self) -> String {
        format!("Masks({} masks)", self.inner.len())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = json_bytes(slf.py(), &slf.get().inner)?;
        reduce(slf, (bytes,))
    }

    /// Restore pickled masks.
    #[staticmethod]
    fn _from_json(data: &[u8]) -> PyResult<Self> {
        from_json(data).map(|inner| PyMasks { inner })
    }
}

// ---------------------------------------------------------------------------
// Class and Classes
// ---------------------------------------------------------------------------

#[doc = "One class of a dataset: its label, its name, and the facts the dataset
records about it.

Read one from a class list: ``gt.classes[1]``.

Example
-------
::

    person = gt.classes[1]
    person.label, person.name        # 1, \"person\"
    person.supercategory             # \"person\"
    person.parents, person.ancestors
"]
#[pyclass(name = "Class", module = "hotcoco", frozen)]
pub(crate) struct PyClass_ {
    classes: Arc<Classes>,
    id: u64,
}

impl PyClass_ {
    fn class(&self) -> PyResult<&Class> {
        self.classes
            .get(self.id)
            .ok_or_else(|| to_pyerr(Error::UnknownCategoryIds(vec![self.id])))
    }

    fn names(names: Vec<&str>) -> Vec<String> {
        names.into_iter().map(str::to_owned).collect()
    }
}

#[pymethods]
impl PyClass_ {
    /// Whether ``other`` is the same class: the same label, name,
    /// supercategory, and other keys of its record, from this list or
    /// another. Defining ``==`` makes ``Class`` unhashable.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let other = other.cast::<Self>().ok();
        let equal = other.map(|other| {
            let other = other.get();
            self.classes.get(self.id) == other.classes.get(other.id)
        });
        equality(py, equal)
    }

    /// The label: the ``int`` or ``str`` annotations and predictions carry. A
    /// COCO file calls it the category ``id``.
    #[getter]
    fn label(&self) -> PyId<'_> {
        id_py(self.classes.id_names(), self.id)
    }

    /// The display name. A class loaded without one is named ``cat_{label}``,
    /// or by its label when that is a string.
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(self.class()?.name().to_owned())
    }

    /// The COCO supercategory, such as ``"animal"``, or ``None``.
    #[getter]
    fn supercategory(&self) -> PyResult<Option<String>> {
        Ok(self.class()?.supercategory().map(str::to_owned))
    }

    /// The LVIS frequency bucket, ``"r"``, ``"c"``, or ``"f"``, or ``None``.
    #[getter]
    fn frequency(&self) -> PyResult<Option<String>> {
        Ok(self.class()?.frequency().map(str::to_owned))
    }

    /// Panoptic: ``True`` for a countable thing, ``False`` for stuff, and
    /// ``None`` when the dataset does not say.
    #[getter]
    fn isthing(&self) -> PyResult<Option<bool>> {
        Ok(self.class()?.isthing())
    }

    /// The keypoint names of a keypoint class, or ``None``.
    #[getter]
    fn keypoints(&self) -> PyResult<Option<Vec<String>>> {
        Ok(self.class()?.keypoints().map(<[String]>::to_vec))
    }

    /// The keypoint pairs that form the skeleton, or ``None``.
    #[getter]
    fn skeleton(&self) -> PyResult<Option<Vec<Vec<u32>>>> {
        Ok(self
            .class()?
            .skeleton()
            .map(|pairs| pairs.iter().map(|pair| pair.to_vec()).collect()))
    }

    /// The WordNet entry, such as ``"dog.n.01"``, or ``None``.
    #[getter]
    fn synset(&self) -> PyResult<Option<String>> {
        Ok(self.class()?.synset().map(str::to_owned))
    }

    /// The names of the class's direct parents: its supercategory, then the
    /// parents added with ``Classes.with_parents``.
    #[getter]
    fn parents(&self) -> PyResult<Vec<String>> {
        self.classes
            .parents(self.id)
            .map(Self::names)
            .map_err(to_pyerr)
    }

    /// Every name above the class in the hierarchy, nearest first.
    #[getter]
    fn ancestors(&self) -> PyResult<Vec<String>> {
        self.classes
            .ancestors(self.id)
            .map(Self::names)
            .map_err(to_pyerr)
    }

    /// The keys of the category record outside the COCO schema, as a new
    /// dict.
    #[getter]
    fn extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        extra_to_py(py, self.class()?.extra())
    }

    fn __repr__(&self) -> PyResult<String> {
        let label = self.classes.id_names().show(self.id);
        Ok(format!("Class({label}, {:?})", self.class()?.name()))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.get();
        // The class alone, with every edge of its list, so its parents and
        // ancestors read the same after.
        let alone = this.classes.filter(&ClassFilter::new().ids([this.id]));
        let bytes = json_bytes(slf.py(), &alone)?;
        reduce(slf, (bytes, this.id))
    }

    /// Restore a pickled class.
    #[staticmethod]
    fn _from_json(data: &[u8], id: u64) -> PyResult<Self> {
        let classes: Classes = from_json(data)?;
        let class = PyClass_ {
            classes: Arc::new(classes),
            id,
        };
        class.class()?;
        Ok(class)
    }
}

#[doc = "The class list of a dataset, keyed by label.

Reads like a dict: ``classes[1]`` is a ``Class``, ``len(classes)`` counts
them, ``1 in classes`` tests a label, and iterating gives the labels in file
order. ``filter`` selects classes by a fact they share or by a parent, and
the result goes wherever labels go.

Example
-------
::

    animals = gt.classes.filter(supercategory=\"animal\")
    gt.filter(labels=animals)
    pred.filter(labels=animals)
"]
#[pyclass(name = "Classes", module = "hotcoco", frozen)]
pub(crate) struct PyClasses {
    pub(crate) inner: Arc<Classes>,
}

impl PyClasses {
    fn class(&self, id: u64) -> PyClass_ {
        PyClass_ {
            classes: Arc::clone(&self.inner),
            id,
        }
    }

    /// The reader of a label to look up here.
    fn labels(&self) -> IdReader {
        IdReader::like(self.inner.id_names(), self.first())
    }

    fn first(&self) -> Option<u64> {
        self.inner.iter().next().map(Class::id)
    }

    /// Every label, in file order, as it was given.
    fn keys_py(&self) -> Vec<PyId<'_>> {
        ids_py(self.inner.id_names(), &self.inner.ids())
    }
}

/// The names a `Classes.filter` keyword gives: one name, or a list of them.
fn names_arg(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<String>>> {
    let Some(obj) = obj else { return Ok(None) };
    let NameList(names) = obj.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} must be a str or a list of str, got {}",
            type_name(obj)
        ))
    })?;
    Ok(Some(names))
}

#[pymethods]
impl PyClasses {
    /// Whether ``other`` is the same class list: the same classes in the
    /// same order, with the same parents. Defining ``==`` makes ``Classes``
    /// unhashable.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let other = other.cast::<Self>().ok();
        equality(py, other.map(|other| self.inner == other.get().inner))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, label: &Bound<'_, PyAny>) -> PyResult<PyClass_> {
        let py = label.py();
        let unknown = || -> PyResult<PyErr> {
            Ok(pyo3::exceptions::PyKeyError::new_err(format!(
                "no class has label {}",
                label.repr()?
            )))
        };
        match self.labels().read(label) {
            Ok(id) if self.inner.contains(id) => Ok(self.class(id)),
            Ok(_) => Err(unknown()?),
            // A number that is no label, such as -1, is a missing key.
            Err(e) if !e.is_instance_of::<pyo3::exceptions::PyTypeError>(py) => Err(unknown()?),
            Err(e) => Err(with_context(py, "a class is looked up by its label", e)),
        }
    }

    fn __contains__(&self, label: &Bound<'_, PyAny>) -> bool {
        (self.labels().read(label)).is_ok_and(|id| self.inner.contains(id))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
        PyList::new(py, self.keys_py())?.try_iter()
    }

    /// The labels, in file order.
    fn keys(&self) -> Vec<PyId<'_>> {
        self.keys_py()
    }

    /// The classes, in file order.
    fn values(&self) -> Vec<PyClass_> {
        self.inner.iter().map(|c| self.class(c.id())).collect()
    }

    /// ``(label, Class)`` pairs, in file order.
    fn items(&self) -> Vec<(PyId<'_>, PyClass_)> {
        (self.keys_py().into_iter()).zip(self.values()).collect()
    }

    /// The classes that meet every condition given, as a new ``Classes``.
    ///
    /// A keyword is a field's name. One value means equals and a list means
    /// any of them. ``parents`` matches a direct parent; ``ancestors``
    /// matches a name anywhere above the class, or the class's own name.
    /// ``labels`` takes labels or another ``Classes``. The one positional
    /// argument is a function that is called with each ``Class`` and returns
    /// ``True`` to keep it.
    #[pyo3(
        signature = (condition=None, /, **kwargs),
        text_signature = "($self, condition=None, /, *, labels=None, name=None, \
                          supercategory=None, frequency=None, isthing=None, synset=None, \
                          parents=None, ancestors=None)"
    )]
    fn filter(
        &self,
        condition: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        const FIELDS: [&str; 8] = [
            "labels",
            "name",
            "supercategory",
            "frequency",
            "isthing",
            "synset",
            "parents",
            "ancestors",
        ];
        let given = Keywords::read("filter", &FIELDS, kwargs)?;
        let names = |name: &str| names_arg(given.get(name), name);
        let mut filter = ClassFilter::new();
        filter.ids = (given.get("labels"))
            .map(|labels| ids_arg(labels, "labels", true, &self.labels()))
            .transpose()?;
        filter.names = names("name")?;
        filter.supercategory = names("supercategory")?;
        filter.frequency = names("frequency")?;
        filter.isthing = (given.get("isthing"))
            .map(|flag| {
                flag.extract::<bool>().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "isthing must be a bool, got {}",
                        type_name(flag)
                    ))
                })
            })
            .transpose()?;
        filter.synset = names("synset")?;
        filter.parents = names("parents")?;
        filter.ancestors = names("ancestors")?;
        let mut kept = self.inner.filter(&filter);
        if let Some(condition) = condition {
            if !condition.is_callable() {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "filter() takes a function of a Class, got {}; a field is a keyword, such \
                     as supercategory=\"animal\"",
                    type_name(condition)
                )));
            }
            let mut ids = Vec::new();
            for class in &kept {
                let keep = condition.call1((self.class(class.id()),))?;
                let keep = keep.extract::<bool>().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "the filter function must return a bool, got {}",
                        type_name(&keep)
                    ))
                })?;
                if keep {
                    ids.push(class.id());
                }
            }
            kept = kept.filter(&ClassFilter::new().ids(ids));
        }
        Ok(PyClasses {
            inner: Arc::new(kept),
        })
    }

    /// The class list with parents added: ``mapping`` gives a child's name
    /// its parent's name, or a list of them.
    ///
    /// A name need not be a class: a group such as ``"mammal"`` can be a
    /// parent and can have parents of its own.
    fn with_parents(&self, mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut edges: Vec<(String, String)> = Vec::new();
        for (child, parents) in mapping {
            let child: String = child.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "with_parents() maps a class name to its parents, got a {} key",
                    type_name(&child)
                ))
            })?;
            let parents = names_arg(Some(&parents), &format!("the parents of {child:?}"))?;
            for parent in parents.unwrap_or_default() {
                edges.push((child.clone(), parent));
            }
        }
        Ok(PyClasses {
            inner: Arc::new(self.inner.with_parents(edges)),
        })
    }

    /// The class list with the parents an Open Images hierarchy file gives,
    /// such as ``bbox_labels_600_hierarchy.json``. The Open Images protocol
    /// counts a box for every class above its own.
    ///
    /// The file names a class by its MID, such as ``/m/0jbk``, which is the
    /// label ``Dataset.from_oid`` gives it. For classes with other labels and
    /// display names, ``class_descriptions`` is the path of
    /// ``class-descriptions-boxable.csv``. A class listed under several
    /// parents has all of them. The outermost node, "Entity" in the files Open
    /// Images ships, is a parent only when the list has a class of its name.
    ///
    /// Raises ``ValueError`` when the file is not a hierarchy, and when it
    /// names no class of the list.
    #[pyo3(signature = (path, class_descriptions=None))]
    fn with_oid_hierarchy(
        &self,
        py: Python<'_>,
        path: PathBuf,
        class_descriptions: Option<PathBuf>,
    ) -> PyResult<Self> {
        formats::with_oid_hierarchy(py, &self.inner, &path, class_descriptions.as_deref()).map(
            |inner| PyClasses {
                inner: Arc::new(inner),
            },
        )
    }

    /// The class list with WordNet entries set: ``mapping`` gives a label its
    /// entry, such as ``{17: "cat.n.01"}``.
    ///
    /// Raises ``KeyError`` naming every label the list does not have.
    fn with_synsets(&self, mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let py = mapping.py();
        let labels = self.labels();
        let mut synsets: Vec<(u64, String)> = Vec::new();
        for (label, synset) in mapping {
            let id = (labels.read(&label)).map_err(|e| with_context(py, "with_synsets()", e))?;
            let synset: String = synset.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "with_synsets() maps a label to a str, got {} for label {}",
                    type_name(&synset),
                    labels.names().show(id)
                ))
            })?;
            synsets.push((id, synset));
        }
        let inner =
            (self.inner.with_synsets(synsets)).map_err(|e| told([&labels.into_names()], e))?;
        Ok(PyClasses {
            inner: Arc::new(inner),
        })
    }

    fn __repr__(&self) -> String {
        format!("Classes({} classes)", self.inner.len())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = json_bytes(slf.py(), slf.get().inner.as_ref())?;
        reduce(slf, (bytes,))
    }

    /// Restore a pickled class list.
    #[staticmethod]
    fn _from_json(data: &[u8]) -> PyResult<Self> {
        from_json(data).map(|inner| PyClasses {
            inner: Arc::new(inner),
        })
    }
}

// ---------------------------------------------------------------------------
// Annotations and Predictions
// ---------------------------------------------------------------------------

/// The column keywords `Annotations` and `Predictions` both take.
const COLUMNS: [&str; 9] = [
    "labels",
    "xyxy",
    "xywh",
    "cxcywh",
    "masks",
    "image_ids",
    "crowd",
    "area",
    "keypoints",
];

/// A column as its reader takes it: an array-like that is neither a numpy
/// array nor a sequence (a CPU tensor) read through `numpy.asarray`, as a
/// dict item's values are, and anything else as it is, so that a scalar or a
/// string stays the wrong kind of argument its reader says it is.
fn column_array<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if value.hasattr(pyo3::intern!(value.py(), "__array__"))? {
        as_array(value, name)
    } else {
        Ok(value.clone())
    }
}

/// The columns a constructor was given, checked for everything but their
/// lengths, which core compares and names.
fn object_columns(given: &Keywords<'_>) -> PyResult<ObjectColumns> {
    let layouts = [
        ("xyxy", BoxFormat::Xyxy),
        ("xywh", BoxFormat::Xywh),
        ("cxcywh", BoxFormat::Cxcywh),
    ];
    let mut boxes = layouts
        .iter()
        .filter_map(|&(name, format)| given.get(name).map(|value| (name, value, format)));
    let first = boxes.next();
    if let (Some((a, ..)), Some((b, ..))) = (first, boxes.next()) {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "got both {a}= and {b}=: the keyword names the layout of the one box array"
        )));
    }
    // A column is a list, a numpy array, or whatever `numpy.asarray` reads
    // (a CPU tensor), the rule a dict item's values follow.
    let column = |name: &str| {
        given
            .get(name)
            .map(|value| column_array(value, name))
            .transpose()
    };
    let labels = column_array(given.required("labels")?, "labels")?;
    let ids = IdReader::either();
    let mut columns = ObjectColumns::new(ids.stored_column(&labels, "labels")?);
    if let Some((name, value, format)) = first {
        columns = columns.boxes(boxes_arg(&column_array(value, name)?, name)?, format);
    }
    if let Some(masks) = given.get("masks") {
        columns = columns.masks(masks_arg(masks, "masks")?);
    }
    if let Some(image_ids) = column("image_ids")? {
        columns = columns.image_ids(ids.stored_column(&image_ids, "image_ids")?);
    }
    if let Some(crowd) = column("crowd")? {
        columns = columns.crowd(flag_vec(&crowd, "crowd")?);
    }
    if let Some(area) = column("area")? {
        columns = columns.areas(f64_vec(&area, "area")?);
    }
    if let Some(keypoints) = column("keypoints")? {
        columns = columns.keypoints(keypoints_arg(&keypoints, "keypoints")?);
    }
    Ok(columns.id_names(ids.into_names()))
}

/// A float column with NaN in the rows that have no value.
fn float_column(py: Python<'_>, column: Column<'_, f64>) -> Py<PyAny> {
    let values = (0..column.len())
        .map(|i| column.get(i).copied().unwrap_or(f64::NAN))
        .collect();
    PyArray1::from_vec(py, values).into_any().unbind()
}

/// `boxes` as an `(n, 4)` array, NaN in each row `stored` marks as having no
/// box.
fn boxes_py(
    py: Python<'_>,
    boxes: Option<Vec<[f64; 4]>>,
    stored: Option<Column<'_, [f64; 4]>>,
) -> PyResult<Option<Py<PyAny>>> {
    let (Some(boxes), Some(stored)) = (boxes, stored) else {
        return Ok(None);
    };
    let row = |(i, b): (usize, &[f64; 4])| {
        if stored.is_missing(i) {
            [f64::NAN; 4]
        } else {
            *b
        }
    };
    let flat: Vec<f64> = boxes.iter().enumerate().flat_map(row).collect();
    shaped_array(py, flat, [boxes.len(), 4]).map(Some)
}

/// The keypoints as `(n, K, 3)` when every row has the same `K`, else `None`.
fn keypoints_py(
    py: Python<'_>,
    column: Option<Column<'_, Vec<f64>>>,
) -> PyResult<Option<Py<PyAny>>> {
    let Some(column) = column else {
        return Ok(None);
    };
    let rows = column.values();
    let Some(len) = rows.first().map(Vec::len) else {
        return Ok(None);
    };
    if column.missing().is_some() || len % 3 != 0 || rows.iter().any(|row| row.len() != len) {
        return Ok(None);
    }
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    shaped_array(py, flat, [rows.len(), len / 3, 3]).map(Some)
}

/// Rows as COCO records, new dicts each call, each with the fields `keys`
/// names: core's rule for a written record, which `save` follows too. `names`
/// has the texts of their ids.
fn records_py(
    py: Python<'_>,
    records: Vec<Annotation>,
    keys: RecordKeys,
    names: &IdNames,
) -> PyResult<Py<PyList>> {
    let list = PyList::empty(py);
    for record in records {
        list.append(record_to_py(py, &record, keys, names)?)?;
    }
    Ok(list.unbind())
}

/// What `==` returns: a bool for two of one type, and `NotImplemented` when
/// `other` is another type, so Python answers `False`.
fn equality(py: Python<'_>, equal: Option<bool>) -> Py<PyAny> {
    match equal {
        Some(equal) => pyo3::types::PyBool::new(py, equal)
            .to_owned()
            .into_any()
            .unbind(),
        None => py.NotImplemented(),
    }
}

/// The Python methods `Annotations` and `Predictions` share, written once:
/// the columns, brackets, `filter`, `to_records`, and pickling. `$own` is
/// what only the one class has.
macro_rules! object_methods {
    ($class:ident, $name:literal, { $($own:tt)* }) => {
        #[pymethods]
        impl $class {
            $($own)*

            fn __len__(&self) -> usize {
                self.inner.len()
            }

            /// Whether ``other`` holds the same objects: every column the
            /// same, row for row. A mask equals the same pixels in any
            /// form, and a NaN equals nothing. Defining ``==`` makes the
            /// type unhashable.
            fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
                let other = other.cast::<Self>().ok().map(|other| Arc::clone(&other.get().inner));
                let inner = &self.inner;
                // Polygons are rasterized to be compared.
                equality(py, other.map(|other| py.detach(|| **inner == *other)))
            }

            fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
                let rows = rows_of(key, self.inner.len())?.into_vec();
                self.inner.select(&rows).map(Self::of).map_err(to_pyerr)
            }

            /// The class of each object: an ``(n,)`` int64 array, or an
            /// object array of ``str`` where the labels are strings.
            #[getter]
            fn labels(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                id_column(py, self.inner.labels(), self.inner.id_names(), "labels")
            }

            /// The image each object is on: an ``(n,)`` int64 array, or an
            /// object array of ``str`` where the ids are strings, or ``None``
            /// when the objects carry no image ids.
            #[getter]
            fn image_ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let names = self.inner.id_names();
                (self.inner.image_ids())
                    .map(|ids| id_column(py, ids, names, "image_ids"))
                    .transpose()
            }

            /// Each object's own id, in an array as ``image_ids`` is, or
            /// ``None`` when the objects have none.
            #[getter]
            fn ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let names = self.inner.id_names();
                (self.inner.ids())
                    .map(|ids| id_column(py, ids, names, "ids"))
                    .transpose()
            }

            /// The boxes as ``[x1, y1, x2, y2]``: an ``(n, 4)`` float64
            /// array, or ``None`` without boxes. A row with no box is NaN.
            #[getter]
            fn xyxy(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let boxes = self.inner.boxes(BoxFormat::Xyxy);
                boxes_py(py, boxes, self.inner.boxes_xywh())
            }

            /// The boxes as ``[x, y, width, height]``. See ``xyxy``.
            #[getter]
            fn xywh(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let boxes = self.inner.boxes(BoxFormat::Xywh);
                boxes_py(py, boxes, self.inner.boxes_xywh())
            }

            /// The boxes as ``[center x, center y, width, height]``. See
            /// ``xyxy``.
            #[getter]
            fn cxcywh(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let boxes = self.inner.boxes(BoxFormat::Cxcywh);
                boxes_py(py, boxes, self.inner.boxes_xywh())
            }

            /// The masks, one per row, as a ``Masks``, or ``None`` without
            /// masks. A row with no mask holds an empty mask of size 0 by 0.
            #[getter]
            fn masks(&self) -> Option<PyMasks> {
                let masks = self.inner.masks();
                masks.map(|masks| PyMasks { inner: masks.clone() })
            }

            /// Whether each object is a crowd region: an ``(n,)`` bool array.
            #[getter]
            fn crowd(&self, py: Python<'_>) -> Py<PyAny> {
                PyArray1::from_slice(py, self.inner.crowd())
                    .into_any()
                    .unbind()
            }

            /// The area of each object: an ``(n,)`` float64 array, NaN where
            /// a row has none, or ``None`` without areas.
            #[getter]
            fn area(&self, py: Python<'_>) -> Option<Py<PyAny>> {
                self.inner.areas().map(|column| float_column(py, column))
            }

            /// The keypoints as an ``(n, K, 3)`` float64 array when every
            /// row has the same number of them, else ``None``.
            #[getter]
            fn keypoints(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                keypoints_py(py, self.inner.keypoints())
            }

            /// The rows that meet every condition given, as the same type.
            ///
            /// A keyword is a column's name: one value means equals, a list
            /// means any of them, and ``labels`` also takes a ``Classes``.
            /// The one positional argument is a boolean array with one entry
            /// per row, or a function that is called with these rows and
            /// returns one. Given both, a row must pass both.
            #[pyo3(signature = (condition=None, /, *, image_ids=None, labels=None))]
            fn filter(
                slf: &Bound<'_, Self>,
                condition: Option<&Bound<'_, PyAny>>,
                image_ids: Option<&Bound<'_, PyAny>>,
                labels: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                let inner = &slf.get().inner;
                if image_ids.is_some() && inner.image_ids().is_none() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "image_ids= selects by the image_ids column, and these objects have none",
                    ));
                }
                let like = |ids: Option<&[u64]>| {
                    IdReader::like(inner.id_names(), ids.and_then(|ids| ids.first().copied()))
                };
                let filter = object_filter(
                    image_ids.map(|given| (given, like(inner.image_ids()))),
                    labels.map(|given| (given, like(Some(inner.labels())))),
                )?;
                let mut kept = None;
                if let Some(condition) = condition {
                    let keep = condition_rows(condition, slf.as_any())?;
                    kept = Some(inner.filter_rows(&keep).map_err(to_pyerr)?);
                }
                if let Some(filter) = filter {
                    kept = Some(kept.as_ref().unwrap_or(inner.as_ref()).filter(&filter));
                }
                Ok(match kept {
                    Some(kept) => Self::of(kept),
                    None => Self { inner: Arc::clone(inner) },
                })
            }

            /// The objects as COCO records, new dicts on every call. Boxes
            /// are ``[x, y, width, height]``.
            fn to_records(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
                let inner = &self.inner;
                let records = inner.to_records();
                records_py(py, records, inner.record_keys(), inner.id_names())
            }

            fn __repr__(&self) -> String {
                format!(concat!($name, "({} objects)"), self.inner.len())
            }

            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                let bytes = json_bytes(slf.py(), slf.get().inner.as_ref())?;
                reduce(slf, (bytes,))
            }

            /// Restore a pickled object. Nothing is warned about again.
            #[staticmethod]
            fn _from_json(data: &[u8]) -> PyResult<Self> {
                from_json(data).map(Self::of)
            }
        }
    };
}

#[doc = "Labeled objects, as equal-length columns: a whole dataset's, or one
image's.

Row ``i`` of every column describes object ``i``. Read a dataset's with
``gt.annotations`` and one image's with ``gt[0].annotations``, or make them
from arrays. The keyword names the box layout: ``xyxy=``, ``xywh=``, or
``cxcywh=``.

Parameters
----------
labels : array of int or str
    The class of each object. Required.
xyxy, xywh, cxcywh : array of shape (n, 4), optional
    The boxes. Give at most one.
masks : Masks or array of shape (n, H, W), optional
    One mask per object.
image_ids : array of int or str, optional
    The image each object is on.
crowd : array of bool, optional
    Whether each object is a crowd region. Default: none is.
area : array of float, optional
    The area of each object.
keypoints : array of shape (n, K, 3), optional
    The keypoints of each object, ``[x, y, visibility]`` each.
group_of : array of bool, optional
    Whether each object is an Open Images group-of box, one box around
    several instances. Default: none is.

Example
-------
::

    from hotcoco import Annotations

    a = Annotations(xyxy=boxes, labels=labels)
    a.xywh, a.labels, len(a)
    a.filter(labels=[1, 3])
    a.filter(lambda a: a.area > 1024)
"]
#[pyclass(name = "Annotations", module = "hotcoco", frozen)]
pub(crate) struct PyAnnotations {
    pub(crate) inner: Arc<Annotations>,
}

impl PyAnnotations {
    fn of(inner: Annotations) -> Self {
        PyAnnotations {
            inner: Arc::new(inner),
        }
    }
}

object_methods!(PyAnnotations, "Annotations", {
    #[new]
    #[pyo3(
        signature = (**kwargs),
        text_signature = "(*, labels, xyxy=None, xywh=None, cxcywh=None, masks=None, \
                          image_ids=None, crowd=None, area=None, keypoints=None, group_of=None)"
    )]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut names = COLUMNS.to_vec();
        names.push("group_of");
        let given = Keywords::read("Annotations", &names, kwargs)?;
        let mut columns = object_columns(&given)?;
        if let Some(group_of) = given.get("group_of") {
            let group_of = column_array(group_of, "group_of")?;
            columns = columns.group_of(flag_vec(&group_of, "group_of")?);
        }
        Annotations::from_columns(columns)
            .map(Self::of)
            .map_err(to_pyerr)
    }

    /// Whether each object is an Open Images group-of box, one box around
    /// several instances: an ``(n,)`` bool array, or ``None`` when the
    /// objects do not say.
    #[getter]
    fn group_of(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        // A row that does not say holds the default, `false`.
        let column = self.inner.group_of()?;
        Some(
            PyArray1::from_slice(py, column.values())
                .into_any()
                .unbind(),
        )
    }
});

#[doc = "A model's objects, as equal-length columns: a whole run's, or one
image's.

The same columns as ``Annotations`` but ``group_of``, plus ``scores``. Load a results file,
or make them from a model's arrays. The keyword names the box layout:
``xyxy=``, ``xywh=``, or ``cxcywh=``. Scores are optional here; an evaluator
that ranks predictions raises ``ValueError`` without them.

Parameters
----------
labels : array of int or str
    The class of each object. Required.
xyxy, xywh, cxcywh : array of shape (n, 4), optional
    The boxes. Give at most one.
scores : array of float, optional
    The confidence of each object.
masks : Masks or array of shape (n, H, W), optional
    One mask per object.
image_ids : array of int or str, optional
    The image each object is on. An evaluator pairs a prediction with its
    image by this id.
crowd, area, keypoints : optional
    As for ``Annotations``.

Example
-------
::

    from hotcoco import Predictions

    pred = Predictions.load(\"detections.json\")
    pred = Predictions(xyxy=boxes, labels=labels, scores=scores, image_ids=ids)
    pred.filter(lambda p: p.scores > 0.5).top_k(100)
"]
#[pyclass(name = "Predictions", module = "hotcoco", frozen)]
pub(crate) struct PyPredictions {
    pub(crate) inner: Arc<Predictions>,
}

impl PyPredictions {
    fn of(inner: Predictions) -> Self {
        PyPredictions {
            inner: Arc::new(inner),
        }
    }

    /// Predictions just read from user data: what loading noticed is warned
    /// about here, once.
    fn loaded(py: Python<'_>, inner: Predictions) -> PyResult<Self> {
        warn_on_load(py, inner.load_warnings())?;
        Ok(Self::of(inner))
    }
}

object_methods!(PyPredictions, "Predictions", {
    #[new]
    #[pyo3(
        signature = (**kwargs),
        text_signature = "(*, labels, xyxy=None, xywh=None, cxcywh=None, scores=None, \
                          masks=None, image_ids=None, crowd=None, area=None, keypoints=None)"
    )]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut names = COLUMNS.to_vec();
        names.push("scores");
        let given = Keywords::read("Predictions", &names, kwargs)?;
        let mut columns = object_columns(&given)?;
        if let Some(scores) = given.get("scores") {
            columns = columns.scores(f64_vec(&column_array(scores, "scores")?, "scores")?);
        }
        Predictions::from_columns(columns)
            .map(Self::of)
            .map_err(to_pyerr)
    }

    /// Load a COCO results file: a JSON array of result records, or an
    /// object whose ``annotations`` are the results.
    ///
    /// Scores are optional, on every record or on none: a file without them
    /// loads, and an evaluator that ranks predictions asks for them. A
    /// segmentation that cannot be read as a mask keeps its record, with a
    /// ``DatasetWarning``.
    ///
    /// Raises ``FileNotFoundError`` for a missing file and ``ValueError``
    /// for a NaN score or a score on some records only.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| Predictions::load(&path)).map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// Predictions from result records, as dicts in a COCO results file:
    /// ``image_id``, ``category_id``, and a ``bbox``, ``segmentation``, or
    /// ``keypoints``, with a ``score`` on every record or on none. A
    /// segmentation that cannot be read as a mask keeps its record, with a
    /// ``DatasetWarning``.
    ///
    /// Raises ``ValueError`` naming the record and field of a bad value.
    #[staticmethod]
    fn from_records(py: Python<'_>, records: &Bound<'_, PyAny>) -> PyResult<Self> {
        let list = record_list(records).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "from_records() expects a list of dicts, got {}",
                type_name(records)
            ))
        })?;
        let ids = IdReader::either();
        let records = dict_list(&list, "records", |record| py_to_record_with(record, &ids))?;
        let inner = Predictions::from_named_records(records, ids.into_names(), |_| None)
            .map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// Load an Open Images detection CSV: ``ImageID``, ``LabelName``,
    /// ``Score``, ``XMin``, ``XMax``, ``YMin``, and ``YMax`` columns, in any
    /// order.
    ///
    /// The ids are the file's, as ``Dataset.from_oid`` reads them: an image
    /// id is an ``ImageID``, and a label is a ``LabelName`` such as
    /// ``"/m/0cmf2"``. ``scores`` is ``None`` when there is no ``Score``
    /// column.
    ///
    /// Open Images boxes are fractions of the image. Give ``images_dir`` when
    /// ``Dataset.from_oid`` had it, and only then: it turns them into pixels.
    ///
    /// Raises ``ValueError`` for a row that cannot be read.
    #[staticmethod]
    #[pyo3(signature = (csv_path, images_dir=None))]
    fn from_oid(py: Python<'_>, csv_path: PathBuf, images_dir: Option<PathBuf>) -> PyResult<Self> {
        formats::read_oid_predictions(py, &csv_path, images_dir.as_deref()).map(Self::of)
    }

    /// Write the predictions to ``path`` as a COCO results file: the
    /// records ``to_records()`` gives. A column the predictions do not have
    /// is not written.
    ///
    /// Raises ``ValueError`` naming the first NaN or infinity among the
    /// columns, which JSON cannot write.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let inner = &self.inner;
        py.detach(|| inner.save(&path)).map_err(to_pyerr)
    }

    /// The confidence of each object: an ``(n,)`` float64 array, or
    /// ``None`` without scores.
    #[getter]
    fn scores(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let scores = self.inner.scores();
        scores.map(|scores| PyArray1::from_slice(py, scores).into_any().unbind())
    }

    /// The ``k`` highest-scoring rows of each image, in their original
    /// order. Equal scores keep the earlier row.
    fn top_k(&self, k: &Bound<'_, PyAny>) -> PyResult<Self> {
        let k: usize = extract_int(k).map_err(|e| with_context(k.py(), "k", e))?;
        Ok(Self::of(self.inner.top_k(k)))
    }

    /// The rows of every part, in order, as one ``Predictions``.
    ///
    /// Raises ``ValueError`` naming the column that only some parts have.
    #[staticmethod]
    fn concat(parts: &Bound<'_, PyAny>) -> PyResult<Self> {
        let list = record_list(parts).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "concat() expects a list of Predictions, got {}",
                type_name(parts)
            ))
        })?;
        let mut held = Vec::with_capacity(list.len());
        for (i, part) in list.iter().enumerate() {
            let part = part.cast::<PyPredictions>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "concat() expects a list of Predictions, got {} at position {i}",
                    type_name(&part)
                ))
            })?;
            held.push(Arc::clone(&part.get().inner));
        }
        let parts: Vec<&Predictions> = held.iter().map(Arc::as_ref).collect();
        Predictions::concat(&parts).map(Self::of).map_err(to_pyerr)
    }

    /// The predictions relabeled: ``mapping`` gives a label its new label,
    /// or ``None`` to drop its rows. A label it does not list stays.
    fn map_labels(&self, mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let inner = &self.inner;
        let (map, names) = label_map(mapping, inner.id_names(), inner.labels().first().copied())?;
        (inner.map_named_labels(&map, &names).map(Self::of)).map_err(to_pyerr)
    }
});

// ---------------------------------------------------------------------------
// Image and Dataset
// ---------------------------------------------------------------------------

#[doc = "One image of a dataset and its facts.

Read one by position, ``gt[0]``, or by id, ``gt.get(image_id=139)``.

Example
-------
::

    image = gt[0]
    image.id, image.file_name, image.width, image.height
    image.annotations.xyxy       # that image's objects
"]
#[pyclass(name = "Image", module = "hotcoco", frozen)]
pub(crate) struct PyImage {
    pub(crate) dataset: Arc<Dataset>,
    pub(crate) at: usize,
}

impl PyImage {
    fn image(&self) -> PyResult<&hotcoco_core::data::Image> {
        self.dataset.images().get(self.at).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "image position {} is out of range",
                self.at
            ))
        })
    }
}

#[pymethods]
impl PyImage {
    /// Whether ``other`` is the same image with the same objects on it,
    /// from this dataset or another. Defining ``==`` makes ``Image``
    /// unhashable.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let Ok(other) = other.cast::<Self>() else {
            return py.NotImplemented();
        };
        let other = other.get();
        let same = |a: &Self, b: &Self| {
            a.dataset.images().get(a.at) == b.dataset.images().get(b.at)
                && a.dataset.annotations_of(a.at) == b.dataset.annotations_of(b.at)
        };
        equality(py, Some(py.detach(|| same(self, other))))
    }

    /// The image's id, which annotations and predictions carry as
    /// ``image_ids``.
    #[getter]
    fn id(&self) -> PyResult<PyId<'_>> {
        Ok(id_py(self.dataset.id_names(), self.image()?.id()))
    }

    /// The image's file name, or ``None`` when the file gives none.
    #[getter]
    fn file_name(&self) -> PyResult<Option<String>> {
        Ok(self.image()?.file_name().map(str::to_owned))
    }

    /// The width in pixels, or ``None`` when the file gives none.
    #[getter]
    fn width(&self) -> PyResult<Option<u32>> {
        Ok(self.image()?.width())
    }

    /// The height in pixels, or ``None`` when the file gives none.
    #[getter]
    fn height(&self) -> PyResult<Option<u32>> {
        Ok(self.image()?.height())
    }

    /// The objects on this image, as ``Annotations``.
    #[getter]
    fn annotations(&self) -> PyResult<PyAnnotations> {
        self.image()?;
        Ok(PyAnnotations::of(self.dataset.annotations_of(self.at)))
    }

    /// LVIS: the labels of the classes known to be absent from this image.
    /// A file calls them ``neg_category_ids``.
    #[getter]
    fn absent_labels(&self) -> PyResult<Vec<PyId<'_>>> {
        let labels = self.image()?.absent_labels();
        Ok(ids_py(self.dataset.id_names(), labels))
    }

    /// LVIS: the labels of the classes not fully marked in this image. A
    /// file calls them ``not_exhaustive_category_ids``.
    #[getter]
    fn partial_labels(&self) -> PyResult<Vec<PyId<'_>>> {
        let labels = self.image()?.partial_labels();
        Ok(ids_py(self.dataset.id_names(), labels))
    }

    /// The id of the image's license, or ``None``.
    #[getter]
    fn license(&self) -> PyResult<Option<u64>> {
        Ok(self.image()?.license())
    }

    /// The image's COCO URL, or ``None``.
    #[getter]
    fn coco_url(&self) -> PyResult<Option<String>> {
        Ok(self.image()?.coco_url().map(str::to_owned))
    }

    /// The image's Flickr URL, or ``None``.
    #[getter]
    fn flickr_url(&self) -> PyResult<Option<String>> {
        Ok(self.image()?.flickr_url().map(str::to_owned))
    }

    /// When the image was captured, as the file writes it, or ``None``.
    #[getter]
    fn date_captured(&self) -> PyResult<Option<String>> {
        Ok(self.image()?.date_captured().map(str::to_owned))
    }

    /// The keys of the image record outside the COCO schema, as a new dict.
    #[getter]
    fn extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        extra_to_py(py, self.image()?.extra())
    }

    fn __repr__(&self) -> PyResult<String> {
        let image = self.image()?;
        let size = match (image.width(), image.height()) {
            (Some(w), Some(h)) => format!(", {w}x{h}"),
            _ => String::new(),
        };
        Ok(format!(
            "Image(id={}{size}, {} objects)",
            self.dataset.id_names().show(image.id()),
            self.dataset.rows_of(self.at).len()
        ))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.get();
        // The image alone, as a dataset of one: its facts, its objects, and
        // the class list.
        let alone = this.dataset.select_images(&[this.at]).map_err(to_pyerr)?;
        let bytes = json_bytes(slf.py(), &alone)?;
        reduce(slf, (bytes,))
    }

    /// Restore a pickled image.
    #[staticmethod]
    fn _from_json(data: &[u8]) -> PyResult<Self> {
        let image = PyImage {
            dataset: Arc::new(from_json(data)?),
            at: 0,
        };
        image.image()?;
        Ok(image)
    }
}

#[doc = "A ground truth: a list of images, the class list, and every annotation.

A ``Dataset`` is made by a loader and never changes, so one can be passed to
several evaluators. It reads as a list of images: ``len(gt)``, ``gt[0]``,
``gt[10:20]``, ``for image in gt``. ``gt.annotations`` is every object and
``gt.classes`` is the class list.

Example
-------
::

    from hotcoco import Dataset

    gt = Dataset.load(\"instances_val2017.json\")
    len(gt)                          # 5000 images
    gt[0].annotations.xyxy           # the first image's boxes
    gt.annotations.labels            # every object's class
    gt.classes[1].name               # \"person\"
    gt.filter(labels=1)              # only people; every image is kept
    gt.get(image_id=139)             # the one Image
"]
#[pyclass(name = "Dataset", module = "hotcoco", frozen)]
pub(crate) struct PyDataset {
    inner: Arc<Dataset>,
    /// The dataset as an evaluator reads it. What it reads is built on
    /// first use and kept there, so a second `update` with the same dataset
    /// builds nothing.
    ground_truth: Arc<GroundTruthColumns>,
    annotations: PyOnceLock<Py<PyAnnotations>>,
    classes: PyOnceLock<Py<PyClasses>>,
}

impl PyDataset {
    fn of(inner: Dataset) -> Self {
        let inner = Arc::new(inner);
        PyDataset {
            ground_truth: Arc::new(inner.ground_truth()),
            inner,
            annotations: PyOnceLock::new(),
            classes: PyOnceLock::new(),
        }
    }

    /// A dataset just read from user data: what loading noticed is warned
    /// about here, once.
    fn loaded(py: Python<'_>, inner: Dataset) -> PyResult<Self> {
        warn_on_load(py, inner.load_warnings())?;
        Ok(Self::of(inner))
    }

    /// The dataset of the records a format converter read.
    fn converted(py: Python<'_>, records: hotcoco_core::types::Dataset) -> PyResult<Self> {
        let inner = py
            .detach(|| Dataset::from_records(records))
            .map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// The dataset as an evaluator reads it.
    pub(crate) fn ground_truth(&self) -> Arc<GroundTruthColumns> {
        Arc::clone(&self.ground_truth)
    }

    /// The records a format converter writes, whose ids are numbers.
    fn records(&self, py: Python<'_>) -> hotcoco_core::types::Dataset {
        let inner = &self.inner;
        py.detach(|| inner.to_numbered_records())
    }

    /// The reader of an image id to look up here.
    fn image_ids(&self) -> IdReader {
        let first = self.inner.images().first();
        IdReader::like(
            self.inner.id_names(),
            first.map(hotcoco_core::data::Image::id),
        )
    }

    /// A label of the dataset: a class's, or with no class list an object's.
    fn a_label(&self) -> Option<u64> {
        let class = self.inner.classes().iter().next().map(Class::id);
        class.or_else(|| self.inner.annotations().labels().first().copied())
    }

    fn image(&self, at: usize) -> PyImage {
        PyImage {
            dataset: Arc::clone(&self.inner),
            at,
        }
    }

    fn annotations_object(&self, py: Python<'_>) -> PyResult<Py<PyAnnotations>> {
        self.annotations
            .get_or_try_init(py, || {
                Py::new(py, PyAnnotations::of(self.inner.annotations().clone()))
            })
            .map(|annotations| annotations.clone_ref(py))
    }
}

#[pymethods]
impl PyDataset {
    /// Load a COCO annotation file. LVIS files are COCO-shaped and load the
    /// same way.
    ///
    /// Raises ``FileNotFoundError`` for a missing file and ``ValueError``
    /// for one that is not COCO JSON. What loading noticed and kept is a
    /// ``DatasetWarning``: duplicate annotation ids, classes that share a
    /// name, a segmentation that cannot be read as a mask.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| Dataset::load(&path)).map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// The dataset of a COCO-shaped dict: ``images``, ``annotations``, and
    /// ``categories`` lists, as a COCO file holds them. What it notices and
    /// keeps is a ``DatasetWarning``, as in ``load``.
    ///
    /// Raises ``ValueError`` naming the record and field of a bad value.
    #[staticmethod]
    fn from_dict(py: Python<'_>, data: &Bound<'_, PyDict>) -> PyResult<Self> {
        let ids = IdReader::either();
        let (records, given) = py_to_keyed_dataset(data, &ids)?;
        let names = ids.into_names();
        let inner = py
            .detach(|| Dataset::from_named_records(records, &given, names))
            .map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// Load a directory of YOLO labels: one ``.txt`` file per image, and a
    /// ``data.yaml`` with the class names.
    ///
    /// YOLO boxes are fractions of the image, so ``images_dir`` is needed to
    /// turn them into pixels: each image's size is read from its file header.
    /// Images are numbered from 1 in file-name order, and classes from 1 in
    /// ``data.yaml``'s order.
    ///
    /// Raises ``ValueError`` for a missing ``data.yaml``, a label line that
    /// cannot be read, and an image of unknown size.
    #[staticmethod]
    #[pyo3(signature = (yolo_dir, images_dir=None))]
    fn from_yolo(py: Python<'_>, yolo_dir: PathBuf, images_dir: Option<PathBuf>) -> PyResult<Self> {
        Self::converted(
            py,
            formats::read_yolo(py, &yolo_dir, images_dir.as_deref())?,
        )
    }

    /// Load a directory of Pascal VOC annotations: the ``.xml`` files in
    /// ``voc_dir/Annotations/``, or in ``voc_dir`` itself.
    ///
    /// A ``labels.txt`` in ``voc_dir`` sets the order of the classes.
    /// Without one they are sorted by name.
    ///
    /// Raises ``ValueError`` for a file that cannot be read as VOC XML.
    #[staticmethod]
    fn from_voc(py: Python<'_>, voc_dir: PathBuf) -> PyResult<Self> {
        Self::converted(py, formats::read_voc(py, &voc_dir)?)
    }

    /// Load a CVAT for Images 1.1 XML file: its boxes and polygons.
    ///
    /// A shape of another kind, or a polygon with fewer than three points,
    /// is skipped, and a ``ConversionWarning`` counts what was.
    ///
    /// Raises ``ValueError`` for a file that cannot be read as CVAT XML.
    #[staticmethod]
    fn from_cvat(py: Python<'_>, cvat_path: PathBuf) -> PyResult<Self> {
        Self::converted(py, formats::read_cvat(py, &cvat_path)?)
    }

    /// Load a directory of DOTA labels: one ``.txt`` file of rotated boxes
    /// per image.
    ///
    /// Each object has its rotated box, for ``DetectionEval("obb")``, and the
    /// upright box around it. ``images_dir`` only fills in the image sizes.
    ///
    /// ``classes`` lists the class names in the order to number them. Without
    /// it, classes are numbered in the order the label files first use them,
    /// read in name order, so two splits of one dataset can disagree.
    ///
    /// Raises ``ValueError`` for a label line that cannot be read.
    #[staticmethod]
    #[pyo3(signature = (label_dir, images_dir=None, classes=None))]
    fn from_dota(
        py: Python<'_>,
        label_dir: PathBuf,
        images_dir: Option<PathBuf>,
        classes: Option<Vec<String>>,
    ) -> PyResult<Self> {
        Self::converted(
            py,
            formats::read_dota(py, &label_dir, images_dir.as_deref(), classes)?,
        )
    }

    /// Load an Open Images annotation CSV, in the V6 layout or the
    /// challenge's.
    ///
    /// The ids are the file's: an image's id is its ``ImageID``, and a label
    /// is a ``LabelName`` such as ``"/m/0cmf2"``. ``Predictions.from_oid``
    /// reads the same ids. ``class_descriptions`` is the path of
    /// ``class-descriptions-boxable.csv``, which gives that class its name,
    /// ``Beer``.
    ///
    /// Open Images boxes are fractions of the image. ``images_dir`` turns them
    /// into pixels. Without it they stay between 0 and 1, on an image of 1 by
    /// 1: AP is the same, but the small, medium, and large sizes mean nothing.
    ///
    /// Raises ``ValueError`` for a row that cannot be read.
    #[staticmethod]
    #[pyo3(signature = (csv_path, class_descriptions=None, images_dir=None))]
    fn from_oid(
        py: Python<'_>,
        csv_path: PathBuf,
        class_descriptions: Option<PathBuf>,
        images_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let (names, images) = (class_descriptions.as_deref(), images_dir.as_deref());
        Self::loaded(py, formats::read_oid_dataset(py, &csv_path, names, images)?)
    }

    /// The dataset as a new COCO-shaped dict: the records it holds, key for
    /// key what ``save`` writes. A record given without a key has none.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        crate::live::dataset_records_to_py(py, &self.inner)
    }

    /// Write the dataset to ``path`` as COCO JSON, each record with the
    /// keys it holds: a file that was loaded is written back as it was.
    ///
    /// Raises ``ValueError`` naming the first NaN or infinity among the
    /// annotations, which JSON cannot write.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let inner = &self.inner;
        py.detach(|| inner.save(&path)).map_err(to_pyerr)
    }

    /// Write YOLO labels into ``output_dir``: one ``.txt`` file per image, and
    /// a ``data.yaml`` with the class names.
    ///
    /// Returns the counts: ``images``, ``annotations``, ``skipped_crowd``, and
    /// ``skipped_no_bbox``.
    ///
    /// Raises ``ValueError`` for an image of unknown size, and for two images
    /// whose file names differ only in folder or extension.
    fn to_yolo<'py>(&self, py: Python<'py>, output_dir: PathBuf) -> PyResult<Bound<'py, PyDict>> {
        formats::write_yolo(py, &self.records(py), &output_dir)
    }

    /// Write Pascal VOC XML into ``output_dir/Annotations/``, one file per
    /// image, and the class names into ``output_dir/labels.txt``. Boxes are
    /// rounded to whole pixels, and a crowd becomes a ``difficult`` object.
    ///
    /// Returns the counts: ``images``, ``annotations``,
    /// ``crowd_as_difficult``, and ``skipped_no_bbox``.
    fn to_voc<'py>(&self, py: Python<'py>, output_dir: PathBuf) -> PyResult<Bound<'py, PyDict>> {
        formats::write_voc(py, &self.records(py), &output_dir)
    }

    /// Write one CVAT for Images 1.1 XML file. An object with a polygon is
    /// written as its polygons, and any other as its box.
    ///
    /// Returns the counts: ``images``, ``boxes``, ``polygons``,
    /// ``skipped_no_geometry``, and ``skipped_degenerate``.
    fn to_cvat<'py>(&self, py: Python<'py>, output_path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
        formats::write_cvat(py, &self.records(py), &output_path)
    }

    /// Write DOTA labels into ``output_dir``: one ``.txt`` file per image with
    /// the corners of its rotated boxes. An object without one is skipped, and
    /// a crowd is written as difficult.
    ///
    /// Returns the counts: ``images``, ``annotations``, and
    /// ``skipped_no_obb``.
    fn to_dota<'py>(&self, py: Python<'py>, output_dir: PathBuf) -> PyResult<Bound<'py, PyDict>> {
        formats::write_dota(py, &self.records(py), &output_dir)
    }

    /// Write an Open Images CSV in the challenge's layout.
    ///
    /// The image column has the ids that are strings, or the stems of the
    /// file names. The label column has the labels that are strings, or the
    /// class names.
    ///
    /// Returns the counts: ``images``, ``annotations``, ``group_of``, and
    /// ``skipped_no_bbox``.
    ///
    /// Raises ``ValueError`` for an image of unknown size.
    fn to_oid<'py>(&self, py: Python<'py>, output_csv: PathBuf) -> PyResult<Bound<'py, PyDict>> {
        formats::write_oid_dataset(py, &self.inner, &output_csv)
    }

    /// Whether ``other`` is the same dataset: the same images, classes,
    /// annotations, ``info``, and licenses, each in the same order. Defining
    /// ``==`` makes ``Dataset`` unhashable.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let other = (other.cast::<Self>().ok()).map(|other| Arc::clone(&other.get().inner));
        let inner = &self.inner;
        equality(py, other.map(|other| py.detach(|| **inner == *other)))
    }

    /// The number of images.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match rows_of(key, self.inner.len())? {
            Rows::One(at) => Ok(Py::new(py, self.image(at))?.into_any()),
            Rows::Many(positions) => {
                let inner = self.inner.select_images(&positions).map_err(to_pyerr)?;
                Ok(Py::new(py, Self::of(inner))?.into_any())
            }
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
        let images: Vec<PyImage> = (0..self.inner.len()).map(|at| self.image(at)).collect();
        PyList::new(py, images)?.try_iter()
    }

    /// Every object in the dataset, in file order, as ``Annotations``.
    #[getter]
    fn annotations(&self, py: Python<'_>) -> PyResult<Py<PyAnnotations>> {
        self.annotations_object(py)
    }

    /// The class list, as a ``Classes`` keyed by label.
    #[getter]
    fn classes(&self, py: Python<'_>) -> PyResult<Py<PyClasses>> {
        self.classes
            .get_or_try_init(py, || {
                Py::new(
                    py,
                    PyClasses {
                        inner: Arc::new(self.inner.classes().clone()),
                    },
                )
            })
            .map(|classes| classes.clone_ref(py))
    }

    /// The image with id ``image_id``.
    ///
    /// Raises ``KeyError`` naming the id when no image has it.
    #[pyo3(signature = (*, image_id))]
    fn get(&self, image_id: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let ids = self.image_ids();
        let id = (ids.read(image_id)).map_err(|e| with_context(image_id.py(), "image_id", e))?;
        self.inner
            .position(id)
            .map(|at| self.image(at))
            .ok_or_else(|| {
                let id = ids.names().show(id).to_string();
                pyo3::exceptions::PyKeyError::new_err(format!("no image has id {id}"))
            })
    }

    /// The dataset narrowed by every condition given, as a new ``Dataset``.
    ///
    /// ``image_ids`` selects images: the others are dropped with their
    /// objects. Every other condition drops objects and keeps every image,
    /// one left with no objects included, because a prediction on such an
    /// image is still a false positive. The class list is kept whole.
    ///
    /// ``labels`` takes a label, a list of them, or a ``Classes``. The one
    /// positional argument is a boolean array with one entry per
    /// annotation, or a function that is called with ``annotations`` and
    /// returns one, such as ``lambda a: a.area > 1024``.
    #[pyo3(signature = (condition=None, /, *, image_ids=None, labels=None))]
    fn filter(
        &self,
        py: Python<'_>,
        condition: Option<&Bound<'_, PyAny>>,
        image_ids: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let filter = object_filter(
            image_ids.map(|given| (given, self.image_ids())),
            labels.map(|given| (given, IdReader::like(self.inner.id_names(), self.a_label()))),
        )?;
        let mut kept = None;
        if let Some(condition) = condition {
            let annotations = self.annotations_object(py)?;
            let keep = condition_rows(condition, annotations.bind(py).as_any())?;
            kept = Some(self.inner.filter_rows(&keep).map_err(to_pyerr)?);
        }
        if let Some(filter) = filter {
            kept = Some(kept.as_ref().unwrap_or(&self.inner).filter(&filter));
        }
        Ok(match kept {
            Some(inner) => Self::of(inner),
            None => PyDataset {
                inner: Arc::clone(&self.inner),
                ground_truth: Arc::clone(&self.ground_truth),
                annotations: PyOnceLock::new(),
                classes: PyOnceLock::new(),
            },
        })
    }

    /// Split the images into train and validation parts, and a test part
    /// when ``test_frac`` is given: ``(train, val)`` or
    /// ``(train, val, test)``, each a new ``Dataset``.
    ///
    /// The shuffle is fixed by ``seed``, and is the one ``COCO.split``
    /// makes: the same images land in the same part. Each part keeps its
    /// images and annotations in file order, and the whole class list.
    ///
    /// Raises ``ValueError`` for a fraction outside 0 to 1, and when the
    /// two add up to more than 1.
    #[pyo3(signature = (val_frac=0.2, test_frac=None, seed=None), text_signature = "($self, val_frac=0.2, test_frac=None, seed=42)")]
    fn split<'py>(
        &self,
        py: Python<'py>,
        val_frac: f64,
        test_frac: Option<f64>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let seed = seed.map_or(Ok(42), |seed| count_arg(seed, "seed"))?;
        let inner = &self.inner;
        let (train, val, test) = py
            .detach(|| inner.split(val_frac, test_frac, seed))
            .map_err(to_pyerr)?;
        let parts: Vec<Self> = [Some(train), Some(val), test]
            .into_iter()
            .flatten()
            .map(Self::of)
            .collect();
        PyTuple::new(py, parts)
    }

    /// A random subset of the images with their annotations, as a new
    /// ``Dataset``: ``n`` images, or the fraction ``frac`` of them.
    ///
    /// The pick is fixed by ``seed``, and is the one ``COCO.sample`` makes.
    /// An ``n`` over the number of images gives every image. The sample
    /// keeps its images and annotations in file order, and the whole class
    /// list.
    ///
    /// Raises ``ValueError`` for a ``frac`` outside 0 to 1, and when both
    /// ``n`` and ``frac`` are given or neither is.
    #[pyo3(signature = (n=None, frac=None, seed=None), text_signature = "($self, n=None, frac=None, seed=42)")]
    fn sample(
        &self,
        py: Python<'_>,
        n: Option<&Bound<'_, PyAny>>,
        frac: Option<f64>,
        seed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let n = n.map(|n| count_arg(n, "n")).transpose()?;
        let seed = seed.map_or(Ok(42), |seed| count_arg(seed, "seed"))?;
        let inner = &self.inner;
        py.detach(|| inner.sample(n, frac, seed))
            .map(Self::of)
            .map_err(to_pyerr)
    }

    /// The images and annotations of every dataset, in order, as one new
    /// ``Dataset``.
    ///
    /// Every image keeps its id, so a prediction still names its image.
    /// Annotation ids are offset when two annotations share one.
    ///
    /// Every dataset must have the first one's classes, by name and
    /// supercategory. One that numbers them differently is relabeled to the
    /// first one's labels, so relabel its predictions too, with
    /// ``Predictions.map_labels``.
    ///
    /// Raises ``ValueError`` when the class lists differ, and when two
    /// datasets have an image with the same id.
    #[staticmethod]
    fn concat(py: Python<'_>, datasets: Vec<Bound<'_, PyDataset>>) -> PyResult<Self> {
        let held: Vec<Arc<Dataset>> = datasets
            .iter()
            .map(|dataset| Arc::clone(&dataset.get().inner))
            .collect();
        py.detach(|| {
            let parts: Vec<&Dataset> = held.iter().map(Arc::as_ref).collect();
            Dataset::merge(&parts)
        })
        .map(Self::of)
        .map_err(to_pyerr)
    }

    /// Counts and size summaries of the dataset, as the dict
    /// ``COCO.stats()`` returns for the same data.
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        dataset_stats_to_py(py, &py.detach(|| inner.stats()), inner.id_names())
    }

    /// Check the dataset for structural errors and quality warnings.
    ///
    /// Returns the dict ``COCO.healthcheck()`` returns for the same data,
    /// with ``"errors"``, ``"warnings"``, and ``"summary"`` keys.
    fn healthcheck(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        let names = inner.id_names();
        let dict = serde_to_py(py, &py.detach(|| inner.healthcheck()))?;
        // The findings hold the ids that core knows, all numbers.
        if !names.is_empty() {
            for section in dict.bind(py).cast::<PyDict>()?.values() {
                let Ok(findings) = section.cast::<PyList>() else {
                    continue;
                };
                for finding in findings {
                    let ids: Vec<u64> = finding.get_item("affected_ids")?.extract()?;
                    finding.set_item("affected_ids", ids_py(names, &ids))?;
                }
            }
        }
        Ok(dict)
    }

    /// The dataset relabeled, as a new ``Dataset``: ``mapping`` gives a
    /// label its new label, or ``None`` to drop its objects and its class.
    /// A label it does not list stays.
    ///
    /// The class moves with its objects. When the new label is a class that
    /// stays, the objects join it. Otherwise the class is renumbered to the
    /// new label and keeps its name. Several labels may map onto one, and
    /// every entry applies at once, so ``{1: 2, 2: 1}`` swaps two labels.
    /// ``Predictions.map_labels`` relabels predictions by the same mapping.
    ///
    /// Raises ``KeyError`` naming every label of ``mapping`` that is not a
    /// class.
    fn map_labels(&self, mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let inner = &self.inner;
        let (map, names) = label_map(mapping, inner.id_names(), self.a_label())?;
        (inner.map_named_labels(&map, &names).map(Self::of)).map_err(|e| told([&names], e))
    }

    fn __repr__(&self) -> String {
        format!(
            "Dataset({} images, {} annotations, {} classes)",
            self.inner.len(),
            self.inner.annotations().len(),
            self.inner.classes().len()
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = json_bytes(slf.py(), slf.get().inner.as_ref())?;
        reduce(slf, (bytes,))
    }

    /// Restore a pickled dataset. Nothing is warned about again.
    #[staticmethod]
    fn _from_json(data: &[u8]) -> PyResult<Self> {
        from_json(data).map(Self::of)
    }
}
