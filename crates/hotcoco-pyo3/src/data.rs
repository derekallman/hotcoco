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

use numpy::{PyArray1, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyMemoryView, PySlice, PyString, PyTuple};

use hotcoco_core::data::{
    Annotations, Class, ClassFilter, Classes, Column, ColumnData, Dataset, Masks, ObjectColumns,
    ObjectFilter, Predictions, RecordKeys, Sequence, cols,
};
use hotcoco_core::{Annotation, BoxFormat, Category, Error, GroundTruthColumns};

use crate::convert::{
    Layout, NameList, RleDict, as_array, bool_vec, boxes_arg, count_arg, dataset_stats_to_py,
    dict_list, extra_to_py, extract_int, f64_vec, field_error, flag_vec, is_bool, keypoints_arg,
    mask_stack, numpy_array, py_to_category, py_to_keyed_dataset, py_to_record, py_to_segmentation,
    record_list, record_to_py, shaped_array, type_name, u64_vec, with_context,
};
use crate::{DatasetWarning, serde_to_py, to_pyerr, warn, warn_on_load};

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

/// Warns about the parts of a dataset or its predictions that a COCO file just
/// written has no field for: the names whose flag is set.
fn warn_left_out(py: Python<'_>, parts: &[(&str, bool)]) -> PyResult<()> {
    let left_out: Vec<&str> = parts
        .iter()
        .filter(|(_, has)| *has)
        .map(|(n, _)| *n)
        .collect();
    if left_out.is_empty() {
        return Ok(());
    }
    let msg = format!(
        "COCO JSON has no field for tracks or frames, so the file leaves out {}; pickle the \
         object to keep them",
        left_out.join(", ")
    );
    warn::<DatasetWarning>(py, &msg)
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

/// The `counts` argument of `Masks.from_rle_strings`: a sequence (or 1-D array)
/// of Python strings. Rejects bare `str`/`bytes` and non-string items with
/// `TypeError`.
fn parse_rle_counts_arg(counts: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if counts.is_instance_of::<PyString>() || counts.is_instance_of::<PyBytes>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "from_rle_strings() expects a sequence of str for counts, got {}",
            type_name(counts)
        )));
    }
    if let Ok(arr) = counts.cast::<PyUntypedArray>() {
        if arr.ndim() != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "counts must be 1-D, got shape {:?}",
                arr.shape()
            )));
        }
    } else if counts.cast::<pyo3::types::PySequence>().is_err() {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "from_rle_strings() expects a sequence of str for counts, got {}",
            type_name(counts)
        )));
    }
    let len = counts.len().unwrap_or(0);
    let mut out = Vec::with_capacity(len);
    for (i, item) in counts.try_iter()?.enumerate() {
        let item = item?;
        let s = item.cast::<PyString>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "counts[{i}]: expected str, got {}",
                type_name(&item)
            ))
        })?;
        out.push(s.to_str()?.to_owned());
    }
    Ok(out)
}

/// Extract one `u32` dimension from a Python value, turning `OverflowError`
/// into `ValueError` and attaching `sizes[i][j]` context.
fn extract_size_dim(item: &Bound<'_, PyAny>, i: usize, j: usize) -> PyResult<u32> {
    let py = item.py();
    extract_int::<u32>(item).map_err(|e| {
        let e = if e.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) {
            pyo3::exceptions::PyValueError::new_err("integer is out of range 0..=2**32 - 1")
        } else {
            e
        };
        with_context(py, format_args!("sizes[{i}][{j}]"), e)
    })
}

/// The `sizes` argument of `Masks.from_rle_strings`: an `(n, 2)` integer array
/// or a sequence of `(height, width)` integer pairs.
fn parse_rle_sizes_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32)>> {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        let shape = arr.shape();
        if shape.len() != 2 || shape[1] != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "sizes must have shape (n, 2), got {shape:?}"
            )));
        }
        let n = shape[0];
        let kind = arr.dtype().kind();
        match kind {
            b'u' | b'i' | b'f' | b'O' => {}
            b'b' => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "sizes must contain non-negative integers, not bool",
                ));
            }
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "sizes must be a sequence of (h, w) pairs or an (n, 2) integer array, got {} array",
                    arr.dtype()
                )));
            }
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        if kind == b'u'
            && let Some(made) = numpy_array::<u64, numpy::Ix2>(obj, "sizes", b"u", Layout::Any)?
        {
            let view = made.as_array();
            return (0..n)
                .map(|i| {
                    let read = |j: usize| {
                        let v = view[[i, j]];
                        u32::try_from(v).map_err(|_| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "sizes[{i}][{j}]: integer {v} is out of range 0..=2**32 - 1"
                            ))
                        })
                    };
                    Ok((read(0)?, read(1)?))
                })
                .collect();
        }
        if kind == b'i'
            && let Some(made) = numpy_array::<i64, numpy::Ix2>(obj, "sizes", b"i", Layout::Any)?
        {
            let view = made.as_array();
            return (0..n)
                .map(|i| {
                    let read = |j: usize| {
                        let v = view[[i, j]];
                        u32::try_from(v).map_err(|_| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "sizes[{i}][{j}]: expected a non-negative integer in 0..=2**32 - 1, got {v}"
                            ))
                        })
                    };
                    Ok((read(0)?, read(1)?))
                })
                .collect();
        }
        let mut out = Vec::with_capacity(n);
        for (i, row) in obj.try_iter()?.enumerate() {
            let row = row?;
            let h = extract_size_dim(&row.get_item(0)?, i, 0)?;
            let w = extract_size_dim(&row.get_item(1)?, i, 1)?;
            out.push((h, w));
        }
        return Ok(out);
    }

    let is_non_sequence_container = |val: &Bound<'_, PyAny>| {
        val.is_instance_of::<PyString>()
            || val.is_instance_of::<PyBytes>()
            || val.is_instance_of::<PyByteArray>()
            || val.is_instance_of::<PyMemoryView>()
            || val.is_instance_of::<PyDict>()
    };
    let bad_outer = || {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "sizes must be a sequence of (h, w) pairs or an (n, 2) integer array, got {}",
            type_name(obj)
        ))
    };

    if is_non_sequence_container(obj) {
        return Err(bad_outer());
    }
    let seq = obj
        .cast::<pyo3::types::PySequence>()
        .map_err(|_| bad_outer())?;
    let mut out = Vec::with_capacity(seq.len()?);
    for (i, row) in seq.try_iter()?.enumerate() {
        let row = row?;
        let is_seq = !is_non_sequence_container(&row)
            && (row.cast::<pyo3::types::PySequence>().is_ok()
                || row.cast::<PyUntypedArray>().is_ok());
        if !is_seq {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "sizes[{i}]: expected a (h, w) pair, got {}",
                type_name(&row)
            )));
        }
        let len = row.len()?;
        if len != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "sizes[{i}]: expected 2 elements (h, w), got {len}"
            )));
        }
        let h = extract_size_dim(&row.get_item(0)?, i, 0)?;
        let w = extract_size_dim(&row.get_item(1)?, i, 1)?;
        out.push((h, w));
    }
    Ok(out)
}

/// Convert a `Classes` or a list of category dicts into a `Classes`.
fn classes_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Classes> {
    if let Ok(classes) = obj.cast::<PyClasses>() {
        return Ok(classes.get().inner.as_ref().clone());
    }
    let list = record_list(obj).ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "classes must be a Classes or a list of dicts, got {}",
            type_name(obj)
        ))
    })?;
    let categories = dict_list(&list, "classes", py_to_category)?;
    Classes::from_categories(categories).map_err(to_pyerr)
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

/// An integer column as an `int64` array. A value past `i64::MAX` is a
/// `ValueError` naming the column.
fn int_column(py: Python<'_>, values: &[u64], name: &str) -> PyResult<Py<PyAny>> {
    let out = values
        .iter()
        .map(|&v| {
            i64::try_from(v).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} holds {v}, which does not fit an int64 array"
                ))
            })
        })
        .collect::<PyResult<Vec<i64>>>()?;
    Ok(PyArray1::from_vec(py, out).into_any().unbind())
}

/// An integer column as given, once every value fits the `int64` array the
/// column is read back as: a `ValueError` naming the column otherwise, so
/// that anything built can be read.
fn int64_column(values: Vec<u64>, name: &str) -> PyResult<Vec<u64>> {
    match values.iter().find(|&&v| i64::try_from(v).is_err()) {
        Some(v) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} holds {v}, which does not fit an int64 array"
        ))),
        None => Ok(values),
    }
}

/// The labels of a `labels=` column, each one an `int64` array can hold.
pub(crate) fn labels_arg(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    int64_column(u64_vec(obj, name)?, name)
}

/// The ids a `filter` keyword names: one id, or a list, an array, or any
/// other iterable of them, such as a set or a generator. With `classes`, a
/// `Classes` is taken too and means its labels.
fn ids_arg(obj: &Bound<'_, PyAny>, name: &str, classes: bool) -> PyResult<Vec<u64>> {
    if let Ok(given) = obj.cast::<PyClasses>() {
        if classes {
            return Ok(given.get().inner.ids());
        }
        // A `Classes` iterates its labels, so it would read as a list of ids.
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} takes an id or a list of ids, got Classes; a Classes goes in labels="
        )));
    }
    let scalar = match obj.cast::<PyUntypedArray>() {
        Ok(array) => array.ndim() == 0,
        Err(_) => !obj.is_instance_of::<PyString>() && obj.len().is_err(),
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
        return u64_vec(items.as_any(), name);
    }
    if scalar {
        let id = extract_int(obj).map_err(|e| with_context(obj.py(), name, e))?;
        Ok(vec![id])
    } else {
        u64_vec(obj, name)
    }
}

/// The argument of a `map_labels`: a dict of a label to its new label, or to
/// `None`.
fn label_map(mapping: &Bound<'_, PyDict>) -> PyResult<Vec<(u64, Option<u64>)>> {
    let py = mapping.py();
    let named = |e: PyErr| with_context(py, "map_labels()", e);
    let mut map: Vec<(u64, Option<u64>)> = Vec::with_capacity(mapping.len());
    for (from, to) in mapping {
        let from = extract_int(&from).map_err(named)?;
        let to = if to.is_none() {
            None
        } else {
            Some(extract_int(&to).map_err(named)?)
        };
        map.push((from, to));
    }
    Ok(map)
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

/// The `image_ids=` and `labels=` keywords of a `filter` call.
fn object_filter(
    image_ids: Option<&Bound<'_, PyAny>>,
    labels: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<ObjectFilter>> {
    if image_ids.is_none() && labels.is_none() {
        return Ok(None);
    }
    let mut filter = ObjectFilter::new();
    if let Some(ids) = image_ids {
        filter = filter.image_ids(ids_arg(ids, "image_ids", false)?);
    }
    if let Some(labels) = labels {
        filter = filter.labels(ids_arg(labels, "labels", true)?);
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

    /// Masks from compressed COCO RLE strings and their ``(height, width)``
    /// sizes.
    ///
    /// ``counts`` is a sequence of LEB128-compressed RLE strings and ``sizes``
    /// is an ``(n, 2)`` sequence or integer array of ``(height, width)`` pairs.
    ///
    /// Raises ``TypeError`` for non-string counts or non-integer sizes, and
    /// ``ValueError`` for mismatched lengths, negative sizes, or invalid RLE
    /// strings.
    #[staticmethod]
    fn from_rle_strings(
        py: Python<'_>,
        counts: &Bound<'_, PyAny>,
        sizes: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let count_strs = parse_rle_counts_arg(counts)?;
        let parsed_sizes = parse_rle_sizes_arg(sizes)?;
        let count_refs: Vec<&str> = count_strs.iter().map(String::as_str).collect();
        let inner = py
            .detach(|| Masks::from_rle_strings(&count_refs, &parsed_sizes))
            .map_err(to_pyerr)?;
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

    /// Tight ``[x, y, width, height]`` bounding boxes around each mask's
    /// foreground: an ``(n, 4)`` float64 array. A mask with no foreground
    /// gives four zeros.
    fn to_bboxes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        let boxes = py.detach(|| inner.to_bboxes());
        let mut flat = Vec::with_capacity(boxes.len() * 4);
        for b in &boxes {
            flat.extend_from_slice(b);
        }
        shaped_array(py, flat, [boxes.len(), 4])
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

    /// The label: the integer annotations and predictions carry. A COCO file
    /// calls it the category ``id``.
    #[getter]
    fn label(&self) -> u64 {
        self.id
    }

    /// The display name. A class loaded without one is named ``cat_{label}``.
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
        Ok(format!("Class({}, {:?})", self.id, self.class()?.name()))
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
    /// The class list of category records.
    pub(crate) fn of(categories: Vec<Category>) -> PyResult<Self> {
        let inner = Classes::from_categories(categories).map_err(to_pyerr)?;
        Ok(PyClasses {
            inner: Arc::new(inner),
        })
    }

    fn class(&self, id: u64) -> PyClass_ {
        PyClass_ {
            classes: Arc::clone(&self.inner),
            id,
        }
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
        match extract_int::<u64>(label) {
            Ok(id) if self.inner.contains(id) => Ok(self.class(id)),
            Ok(_) => Err(unknown()?),
            // A number that is no label, such as -1, is a missing key.
            Err(e) if !e.is_instance_of::<pyo3::exceptions::PyTypeError>(py) => Err(unknown()?),
            Err(e) => Err(with_context(py, "a class is looked up by its label", e)),
        }
    }

    fn __contains__(&self, label: &Bound<'_, PyAny>) -> bool {
        extract_int::<u64>(label).is_ok_and(|id| self.inner.contains(id))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
        PyList::new(py, self.inner.ids())?.try_iter()
    }

    /// The labels, in file order.
    fn keys(&self) -> Vec<u64> {
        self.inner.ids()
    }

    /// The classes, in file order.
    fn values(&self) -> Vec<PyClass_> {
        self.inner.iter().map(|c| self.class(c.id())).collect()
    }

    /// ``(label, Class)`` pairs, in file order.
    fn items(&self) -> Vec<(u64, PyClass_)> {
        self.inner
            .iter()
            .map(|c| (c.id(), self.class(c.id())))
            .collect()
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
            .map(|labels| ids_arg(labels, "labels", true))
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

    /// The class list with WordNet entries set: ``mapping`` gives a label its
    /// entry, such as ``{17: "cat.n.01"}``.
    ///
    /// Raises ``KeyError`` naming every label the list does not have.
    fn with_synsets(&self, mapping: &Bound<'_, PyDict>) -> PyResult<Self> {
        let py = mapping.py();
        let mut synsets: Vec<(u64, String)> = Vec::new();
        for (label, synset) in mapping {
            let id = extract_int(&label).map_err(|e| with_context(py, "with_synsets()", e))?;
            let synset: String = synset.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "with_synsets() maps a label to a str, got {} for label {id}",
                    type_name(&synset)
                ))
            })?;
            synsets.push((id, synset));
        }
        let inner = self.inner.with_synsets(synsets).map_err(to_pyerr)?;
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
const COLUMNS: [&str; 11] = [
    "labels",
    "xyxy",
    "xywh",
    "cxcywh",
    "masks",
    "image_ids",
    "crowd",
    "area",
    "keypoints",
    "track_ids",
    "frame_ids",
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
    let mut columns = ObjectColumns::new(labels_arg(&labels, "labels")?);
    if let Some((name, value, format)) = first {
        columns = columns.boxes(boxes_arg(&column_array(value, name)?, name)?, format);
    }
    if let Some(masks) = given.get("masks") {
        columns = columns.masks(masks_arg(masks, "masks")?);
    }
    if let Some(image_ids) = column("image_ids")? {
        columns = columns.image_ids(labels_arg(&image_ids, "image_ids")?);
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
    if let Some(track_ids) = column("track_ids")? {
        columns = columns.track_ids(labels_arg(&track_ids, "track_ids")?);
    }
    if let Some(frame_ids) = column("frame_ids")? {
        columns = columns.frame_ids(labels_arg(&frame_ids, "frame_ids")?);
    }
    Ok(columns)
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
/// names: core's rule for a written record, which `save` follows too.
fn records_py(py: Python<'_>, records: Vec<Annotation>, keys: RecordKeys) -> PyResult<Py<PyList>> {
    let list = PyList::empty(py);
    for record in records {
        list.append(record_to_py(py, &record, keys)?)?;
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

            /// The class of each object: an ``(n,)`` int64 array.
            #[getter]
            fn labels(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                int_column(py, self.inner.labels(), "labels")
            }

            /// The image each object is on: an ``(n,)`` int64 array, or
            /// ``None`` when the objects carry no image ids.
            #[getter]
            fn image_ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let ids = self.inner.image_ids();
                ids.map(|ids| int_column(py, ids, "image_ids")).transpose()
            }

            /// Each object's own id: an ``(n,)`` int64 array, or ``None``
            /// when the objects have none.
            #[getter]
            fn ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let ids = self.inner.ids();
                ids.map(|ids| int_column(py, ids, "ids")).transpose()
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

            /// The tracking identity id of each object: an ``(n,)`` int64
            /// array (``-1`` for missing ids such as MOTS class-10 ignore rows),
            /// or ``None`` when the objects carry no track ids.
            #[getter]
            fn track_ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let Some(entry) = self.inner.column(cols::TRACK_ID) else {
                    return Ok(None);
                };
                let ColumnData::U64(ids) = &entry.data else {
                    return Ok(None);
                };
                if entry.missing.is_none() {
                    return int_column(py, ids, "track_ids").map(Some);
                }
                let mut out = Vec::with_capacity(ids.len());
                for (i, &v) in ids.iter().enumerate() {
                    if entry.is_missing(i) {
                        out.push(-1i64);
                    } else {
                        out.push(i64::try_from(v).map_err(|_| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "track_ids holds {v}, which does not fit an int64 array"
                            ))
                        })?);
                    }
                }
                Ok(Some(PyArray1::from_vec(py, out).into_any().unbind()))
            }

            /// The 1-based frame index of each object: an ``(n,)`` int64
            /// array, or ``None`` when the objects carry no frame ids.
            #[getter]
            fn frame_ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
                let ids = self.inner.frame_ids();
                ids.map(|ids| int_column(py, ids, "frame_ids")).transpose()
            }

            /// The sequence name of each object: a list of strings, or
            /// ``None`` when the objects carry no sequence names.
            #[getter]
            fn sequence_names(&self) -> Option<Vec<String>> {
                self.inner.sequence_names().map(<[String]>::to_vec)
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
                let filter = object_filter(image_ids, labels)?;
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
                records_py(py, inner.to_records(), inner.record_keys())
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
labels : array of int
    The class of each object. Required.
xyxy, xywh, cxcywh : array of shape (n, 4), optional
    The boxes. Give at most one.
masks : Masks or array of shape (n, H, W), optional
    One mask per object.
image_ids : array of int, optional
    The image each object is on.
crowd : array of bool, optional
    Whether each object is a crowd region. Default: none is.
area : array of float, optional
    The area of each object.
keypoints : array of shape (n, K, 3), optional
    The keypoints of each object, ``[x, y, visibility]`` each.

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
                          image_ids=None, crowd=None, area=None, keypoints=None, \
                          track_ids=None, frame_ids=None)"
    )]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let given = Keywords::read("Annotations", &COLUMNS, kwargs)?;
        Annotations::from_columns(object_columns(&given)?)
            .map(Self::of)
            .map_err(to_pyerr)
    }
});

#[doc = "A model's objects, as equal-length columns: a whole run's, or one
image's.

The same columns as ``Annotations``, plus ``scores``. Load a results file,
or make them from a model's arrays. The keyword names the box layout:
``xyxy=``, ``xywh=``, or ``cxcywh=``. Scores are optional here; an evaluator
that ranks predictions raises ``ValueError`` without them.

Parameters
----------
labels : array of int
    The class of each object. Required.
xyxy, xywh, cxcywh : array of shape (n, 4), optional
    The boxes. Give at most one.
scores : array of float, optional
    The confidence of each object.
masks : Masks or array of shape (n, H, W), optional
    One mask per object.
image_ids : array of int, optional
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
    pub(crate) fn loaded(py: Python<'_>, inner: Predictions) -> PyResult<Self> {
        warn_on_load(py, inner.load_warnings())?;
        Ok(Self::of(inner))
    }
}

object_methods!(PyPredictions, "Predictions", {
    #[new]
    #[pyo3(
        signature = (**kwargs),
        text_signature = "(*, labels, xyxy=None, xywh=None, cxcywh=None, scores=None, \
                          masks=None, image_ids=None, crowd=None, area=None, keypoints=None, \
                          track_ids=None, frame_ids=None)"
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
        let records = dict_list(&list, "records", py_to_record)?;
        let inner = Predictions::from_records(records, |_| None).map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// Write the predictions to ``path`` as a COCO results file: the
    /// records ``to_records()`` gives. A column the predictions do not have
    /// is not written.
    ///
    /// A COCO results file has no field for a track or a frame, so
    /// ``track_ids``, ``frame_ids``, and ``sequence_names`` are left out, with
    /// a ``DatasetWarning``. Pickle keeps them.
    ///
    /// Raises ``ValueError`` naming the first NaN or infinity among the
    /// columns, which JSON cannot write.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let inner = &self.inner;
        py.detach(|| inner.save(&path)).map_err(to_pyerr)?;
        let left_out = [
            ("track_ids", inner.track_ids().is_some()),
            ("frame_ids", inner.frame_ids().is_some()),
            ("sequence_names", inner.sequence_names().is_some()),
        ];
        warn_left_out(py, &left_out)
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
        Ok(Self::of(self.inner.map_labels(&label_map(mapping)?)))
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
    fn id(&self) -> PyResult<u64> {
        Ok(self.image()?.id())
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
    fn absent_labels(&self) -> PyResult<Vec<u64>> {
        Ok(self.image()?.absent_labels().to_vec())
    }

    /// LVIS: the labels of the classes not fully marked in this image. A
    /// file calls them ``not_exhaustive_category_ids``.
    #[getter]
    fn partial_labels(&self) -> PyResult<Vec<u64>> {
        Ok(self.image()?.partial_labels().to_vec())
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
            image.id(),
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
    pub(crate) fn loaded(py: Python<'_>, inner: Dataset) -> PyResult<Self> {
        warn_on_load(py, inner.load_warnings())?;
        Ok(Self::of(inner))
    }

    /// Underlying `Arc<Dataset>`.
    pub(crate) fn dataset(&self) -> Arc<Dataset> {
        Arc::clone(&self.inner)
    }

    /// The dataset as an evaluator reads it.
    pub(crate) fn ground_truth(&self) -> Arc<GroundTruthColumns> {
        Arc::clone(&self.ground_truth)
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
        let (records, given) = py_to_keyed_dataset(data)?;
        let inner = py
            .detach(|| Dataset::from_keyed_records(records, &given))
            .map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// The dataset as a new COCO-shaped dict: the records it holds, key for
    /// key what ``save`` writes. A record given without a key has none.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        crate::live::dataset_records_to_py(py, &self.inner)
    }

    /// Write the dataset to ``path`` as COCO JSON, each record with the
    /// keys it holds: a file that was loaded is written back as it was.
    ///
    /// COCO JSON has no field for a track or a frame, so ``sequences`` and the
    /// ``track_ids``, ``frame_ids``, and ``sequence_names`` columns are left
    /// out, with a ``DatasetWarning``. Pickle keeps them.
    ///
    /// Raises ``ValueError`` naming the first NaN or infinity among the
    /// annotations, which JSON cannot write.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let inner = &self.inner;
        py.detach(|| inner.save(&path)).map_err(to_pyerr)?;
        let annotations = inner.annotations();
        let left_out = [
            ("sequences", !inner.sequences().is_empty()),
            ("track_ids", annotations.track_ids().is_some()),
            ("frame_ids", annotations.frame_ids().is_some()),
            ("sequence_names", annotations.sequence_names().is_some()),
        ];
        warn_left_out(py, &left_out)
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

    /// The sequences in this dataset, in order, or an empty list for an
    /// image-only dataset.
    #[getter]
    fn sequences(&self) -> Vec<PySequence> {
        self.inner
            .sequences()
            .iter()
            .map(|seq| PySequence::from_dataset(seq.clone(), Arc::clone(&self.inner)))
            .collect()
    }

    /// Look up a sequence by ``name``.
    ///
    /// Raises ``KeyError`` when no sequence has that name.
    fn sequence(&self, name: &str) -> PyResult<PySequence> {
        self.inner
            .sequence(name)
            .map(|seq| PySequence::from_dataset(seq.clone(), Arc::clone(&self.inner)))
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("no sequence named {name:?}"))
            })
    }

    /// Build a sequence-backed ``Dataset`` from an ordered list of
    /// ``Sequence`` objects.
    ///
    /// Frame ``Image`` ids are numbered ``1..=total_frames``. With
    /// ``classes``, every sequence takes that list. Without it, each sequence
    /// keeps its own, and the dataset's list is all of theirs together.
    #[staticmethod]
    #[pyo3(signature = (sequences, *, classes=None))]
    fn from_sequences(
        py: Python<'_>,
        sequences: Vec<Bound<'_, PySequence>>,
        classes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let seqs: Vec<Sequence> = sequences.iter().map(|s| (*s.get().inner).clone()).collect();
        let classes = match classes {
            Some(c) => classes_from_py(c)?,
            None => Classes::default(),
        };
        let inner = py
            .detach(|| Dataset::from_sequences(classes, seqs))
            .map_err(to_pyerr)?;
        Self::loaded(py, inner)
    }

    /// The image with id ``image_id``.
    ///
    /// Raises ``KeyError`` naming the id when no image has it.
    #[pyo3(signature = (*, image_id))]
    fn get(&self, image_id: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let id: u64 =
            extract_int(image_id).map_err(|e| with_context(image_id.py(), "image_id", e))?;
        self.inner
            .position(id)
            .map(|at| self.image(at))
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("no image has id {id}")))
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
        let filter = object_filter(image_ids, labels)?;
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
        dataset_stats_to_py(py, &py.detach(|| inner.stats()))
    }

    /// Check the dataset for structural errors and quality warnings.
    ///
    /// Returns the dict ``COCO.healthcheck()`` returns for the same data,
    /// with ``"errors"``, ``"warnings"``, and ``"summary"`` keys.
    fn healthcheck(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = &self.inner;
        serde_to_py(py, &py.detach(|| inner.healthcheck()))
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
        self.inner
            .map_labels(&label_map(mapping)?)
            .map(Self::of)
            .map_err(to_pyerr)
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

// ---------------------------------------------------------------------------
// Sequence
// ---------------------------------------------------------------------------

#[doc = "A video or tracking sequence: ordered frames paired with per-object
annotations.

Build one from ``Annotations`` carrying ``frame_ids`` and ``track_ids``, or
read one from a sequence-backed ``Dataset`` through ``ds.sequences`` or
``ds.sequence(name)``.

Parameters
----------
annotations : Annotations
    Object annotations for this sequence. Non-empty annotations must carry
    ``frame_ids`` in ``1..=num_frames`` and ``track_ids`` on every non-crowd
    row.
name : str, default \"\"
    Sequence name.
num_frames : int
    Total number of frames in the sequence.
width : int or None, default None
    Frame width in pixels (must be positive if provided).
height : int or None, default None
    Frame height in pixels (must be positive if provided).
frame_rate : float or None, default None
    Frame rate in Hz (must be finite and positive if provided).
classes : Classes, list of dict, or None, default None
    Class list associated with this sequence.
neg_category_ids : sequence of int or None, default None
    Federated evaluation: category ids confirmed absent in this sequence.
not_exhaustive_category_ids : sequence of int or None, default None
    Federated evaluation: category ids not exhaustively annotated in this sequence.
"]
#[pyclass(name = "Sequence", module = "hotcoco", frozen)]
pub(crate) struct PySequence {
    pub(crate) inner: Arc<Sequence>,
    owner: Option<Arc<Dataset>>,
    standalone: PyOnceLock<Arc<Dataset>>,
}

impl PySequence {
    fn from_dataset(inner: Sequence, dataset: Arc<Dataset>) -> Self {
        PySequence {
            inner: Arc::new(inner),
            owner: Some(dataset),
            standalone: PyOnceLock::new(),
        }
    }

    fn standalone(inner: Sequence) -> Self {
        PySequence {
            inner: Arc::new(inner),
            owner: None,
            standalone: PyOnceLock::new(),
        }
    }
}

/// Extract an optional list of non-negative integer category IDs for
/// `Sequence`'s federated metadata kwargs (`neg_category_ids`,
/// `not_exhaustive_category_ids`), rejecting bools, negatives, and floats.
fn extract_category_id_list(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<u64>> {
    let py = obj.py();
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if arr.ndim() != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{field} must be 1-D, got shape {:?}",
                arr.shape()
            )));
        }
        match arr.dtype().kind() {
            b'u' => {
                if let Some(vals) = numpy_array::<u64, numpy::Ix1>(obj, field, b"u", Layout::Any)? {
                    return Ok(vals.as_array().to_vec());
                }
            }
            b'i' => {
                if let Some(vals) = numpy_array::<i64, numpy::Ix1>(obj, field, b"i", Layout::Any)? {
                    return vals
                        .as_array()
                        .iter()
                        .enumerate()
                        .map(|(i, &val)| {
                            u64::try_from(val).map_err(|_| {
                                pyo3::exceptions::PyValueError::new_err(format!(
                                    "{field}[{i}]: expected a non-negative integer in 0..=2**64 - 1, got {val}"
                                ))
                            })
                        })
                        .collect();
                }
            }
            b'O' => {}
            b'b' | b'f' => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{field} must contain non-negative integers, not {}",
                    arr.dtype()
                )));
            }
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{field} must be a sequence of non-negative integers, got {} array",
                    arr.dtype()
                )));
            }
        }
    } else if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyMemoryView>()
        || obj.is_instance_of::<PyDict>()
        || obj.cast::<pyo3::types::PySequence>().is_err()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{field} must be a sequence of non-negative integers, got {}",
            type_name(obj)
        )));
    }

    let mut out = Vec::with_capacity(obj.len().unwrap_or(0).min(1024));
    for (i, item) in obj.try_iter()?.enumerate() {
        let item = item?;
        if item.is_exact_instance_of::<pyo3::types::PyInt>() {
            let val: i128 = item.extract::<i128>().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{field}[{i}]: integer is out of range 0..=2**64 - 1"
                ))
            })?;
            let id = u64::try_from(val).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{field}[{i}]: expected a non-negative integer in 0..=2**64 - 1, got {val}"
                ))
            })?;
            out.push(id);
            continue;
        }
        if is_bool(&item) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{field}[{i}]: expected a non-negative integer, got bool"
            )));
        }
        if item.is_instance_of::<pyo3::types::PyFloat>() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{field}[{i}]: expected a non-negative integer, got float"
            )));
        }
        if let Ok(arr) = item.cast::<PyUntypedArray>()
            && arr.dtype().kind() == b'f'
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{field}[{i}]: expected a non-negative integer, got {}",
                arr.dtype()
            )));
        }
        if item
            .getattr(pyo3::intern!(py, "dtype"))
            .ok()
            .and_then(|dt| dt.getattr(pyo3::intern!(py, "kind")).ok())
            .and_then(|k| k.extract::<String>().ok())
            .is_some_and(|k| k == "f")
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{field}[{i}]: expected a non-negative integer, got {}",
                type_name(&item)
            )));
        }
        let int_obj = if item.is_instance_of::<pyo3::types::PyInt>() {
            item.clone()
        } else {
            let indexed = item
                .call_method0(pyo3::intern!(py, "__index__"))
                .map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "{field}[{i}]: expected a non-negative integer, got {}",
                        type_name(&item)
                    ))
                })?;
            if !indexed.is_instance_of::<pyo3::types::PyInt>() {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{field}[{i}]: expected a non-negative integer, got {}",
                    type_name(&item)
                )));
            }
            indexed
        };
        let val: i128 = match int_obj.extract::<i128>() {
            Ok(val) => val,
            Err(err) if err.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{field}[{i}]: integer is out of range 0..=2**64 - 1"
                )));
            }
            Err(_) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{field}[{i}]: expected a non-negative integer, got {}",
                    type_name(&item)
                )));
            }
        };
        let id = u64::try_from(val).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{field}[{i}]: expected a non-negative integer in 0..=2**64 - 1, got {val}"
            ))
        })?;
        out.push(id);
    }
    Ok(out)
}

#[pymethods]
impl PySequence {
    #[new]
    #[pyo3(
        signature = (annotations, **kwargs),
        text_signature = "(annotations, *, name=\"\", num_frames, width=None, height=None, \
                          frame_rate=None, classes=None, neg_category_ids=None, \
                          not_exhaustive_category_ids=None)"
    )]
    fn new(annotations: &PyAnnotations, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        const ARGS: &[&str] = &[
            "name",
            "num_frames",
            "width",
            "height",
            "frame_rate",
            "classes",
            "neg_category_ids",
            "not_exhaustive_category_ids",
        ];
        let given = Keywords::read("Sequence", ARGS, kwargs)?;
        let num_frames_obj = given.required("num_frames")?;
        let py = num_frames_obj.py();
        let name: String = given
            .get("name")
            .map(PyAnyMethods::extract)
            .transpose()?
            .unwrap_or_default();
        let overflow_to_value = |e: PyErr, field: &str, range: &str| {
            let e = if e.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) {
                pyo3::exceptions::PyValueError::new_err(format!("integer is out of range {range}"))
            } else {
                e
            };
            with_context(py, field, e)
        };
        let num_frames: usize = extract_int(num_frames_obj)
            .map_err(|e| overflow_to_value(e, "num_frames", "0..=usize::MAX"))?;
        let parse_dim = |val: Option<&Bound<'_, PyAny>>, field: &str| -> PyResult<Option<u32>> {
            val.map(|v| {
                let d: u32 =
                    extract_int(v).map_err(|e| overflow_to_value(e, field, "1..=2**32 - 1"))?;
                if d == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "{field} must be positive, got 0"
                    )));
                }
                Ok(d)
            })
            .transpose()
        };
        let width = parse_dim(given.get("width"), "width")?;
        let height = parse_dim(given.get("height"), "height")?;
        let frame_rate = given
            .get("frame_rate")
            .map(|v| {
                if is_bool(v) {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "frame_rate must be a number, got {}",
                        type_name(v)
                    )));
                }
                let fps: f64 = v.extract()?;
                if !fps.is_finite() || fps <= 0.0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "frame_rate must be finite and positive, got {fps}"
                    )));
                }
                Ok(fps)
            })
            .transpose()?;
        let classes = given.get("classes").map(classes_from_py).transpose()?;
        let neg_category_ids = given
            .get("neg_category_ids")
            .map(|v| extract_category_id_list(v, "neg_category_ids"))
            .transpose()?
            .unwrap_or_default();
        let not_exhaustive_category_ids = given
            .get("not_exhaustive_category_ids")
            .map(|v| extract_category_id_list(v, "not_exhaustive_category_ids"))
            .transpose()?
            .unwrap_or_default();

        let mut seq = Sequence::new(name, num_frames, annotations.inner.as_ref().clone())
            .map_err(to_pyerr)?
            .with_dims(width, height)
            .with_frame_rate(frame_rate)
            .with_neg_category_ids(neg_category_ids)
            .with_not_exhaustive_category_ids(not_exhaustive_category_ids);
        if let Some(classes) = classes {
            seq = seq.with_classes(classes);
        }
        Ok(Self::standalone(seq))
    }

    /// Numeric sequence id (1 by default, or assigned by ``Dataset.from_sequences``).
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id()
    }

    /// The sequence's name.
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// Total number of frames in the sequence.
    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    /// Frame width in pixels, or ``None``.
    #[getter]
    fn width(&self) -> Option<u32> {
        self.inner.width()
    }

    /// Frame height in pixels, or ``None``.
    #[getter]
    fn height(&self) -> Option<u32> {
        self.inner.height()
    }

    /// Frame rate in Hz, or ``None``.
    #[getter]
    fn frame_rate(&self) -> Option<f64> {
        self.inner.frame_rate()
    }

    /// The object annotations in this sequence.
    #[getter]
    fn annotations(&self) -> PyAnnotations {
        PyAnnotations::of(self.inner.annotations().clone())
    }

    /// The class list associated with this sequence.
    #[getter]
    fn classes(&self) -> PyClasses {
        PyClasses {
            inner: Arc::new(self.inner.classes().clone()),
        }
    }

    /// Federated evaluation: category ids confirmed absent in this sequence.
    #[getter]
    fn neg_category_ids(&self) -> Vec<u64> {
        self.inner.neg_category_ids().to_vec()
    }

    /// Federated evaluation: category ids not exhaustively annotated in this
    /// sequence.
    #[getter]
    fn not_exhaustive_category_ids(&self) -> Vec<u64> {
        self.inner.not_exhaustive_category_ids().to_vec()
    }

    /// Synthesized frame ``Image`` entries, of length ``num_frames``.
    #[getter]
    fn frames(&self, py: Python<'_>) -> PyResult<Vec<PyImage>> {
        let dataset = match &self.owner {
            Some(ds) => Arc::clone(ds),
            None => {
                let ds = self.standalone.get_or_try_init(py, || {
                    let alone = self.inner.to_dataset().map_err(to_pyerr)?;
                    PyResult::Ok(Arc::new(alone))
                })?;
                Arc::clone(ds)
            }
        };
        // By id: a dataset's images need not be in sequence order.
        self.inner
            .frames()
            .iter()
            .map(|frame| {
                let id = frame.id();
                let at = dataset.position(id).ok_or_else(|| {
                    to_pyerr(Error::InvalidState(format!(
                        "sequence {:?}: its dataset has no image with id {id}",
                        self.inner.name()
                    )))
                })?;
                Ok(PyImage {
                    dataset: Arc::clone(&dataset),
                    at,
                })
            })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let other = (other.cast::<Self>().ok()).map(|other| Arc::clone(&other.get().inner));
        let inner = &self.inner;
        equality(py, other.map(|other| py.detach(|| **inner == *other)))
    }

    fn __repr__(&self) -> String {
        format!(
            "Sequence({:?}, {} frames, {} objects)",
            self.inner.name(),
            self.inner.num_frames(),
            self.inner.annotations().len()
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = json_bytes(slf.py(), slf.get().inner.as_ref())?;
        reduce(slf, (bytes,))
    }

    /// Restore a pickled sequence.
    #[staticmethod]
    fn _from_json(data: &[u8]) -> PyResult<Self> {
        from_json(data).map(Self::standalone)
    }
}
