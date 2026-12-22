//! Ids at the door: a number or a string comes in, and the same goes out.
//!
//! Core knows an id as a `u64`, and `IdNames` knows the text of one that was
//! written as text. [`IdReader`] turns what Python passes into the first and
//! collects the second; [`id_py`] and [`id_column`] turn them back.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use numpy::{PyArray1, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyString;

use hotcoco_core::Error;
use hotcoco_core::data::{Column, IdNames};

use crate::convert::{extract_int, id_vec, not_a, u64_vec, with_context};
use crate::to_pyerr;

/// An id as Python has it: an `int` or a `str`.
#[derive(IntoPyObject)]
pub(crate) enum PyId<'a> {
    Number(u64),
    Text(&'a str),
}

/// `id` as it was given.
pub(crate) fn id_py(names: &IdNames, id: u64) -> PyId<'_> {
    names.text(id).map_or(PyId::Number(id), PyId::Text)
}

/// `ids` as they were given.
pub(crate) fn ids_py<'a>(names: &'a IdNames, ids: &[u64]) -> Vec<PyId<'a>> {
    ids.iter().map(|&id| id_py(names, id)).collect()
}

/// An integer column as an `int64` array. A value past `i64::MAX` is a
/// `ValueError` naming the column.
pub(crate) fn int_column(py: Python<'_>, values: &[u64], name: &str) -> PyResult<Py<PyAny>> {
    let out = values
        .iter()
        .map(|&v| i64::try_from(v).map_err(|_| past_int64(v, name)))
        .collect::<PyResult<Vec<i64>>>()?;
    Ok(PyArray1::from_vec(py, out).into_any().unbind())
}

fn past_int64(v: u64, name: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!(
        "{name} holds {v}, which does not fit an int64 array"
    ))
}

/// A column of ids: an `int64` array, or an object array of `str` where the
/// ids are text. A column holds one kind, which core sees to.
pub(crate) fn id_column(
    py: Python<'_>,
    ids: &[u64],
    names: &IdNames,
    name: &str,
) -> PyResult<Py<PyAny>> {
    if !is_text(names, ids.first().copied()) {
        return int_column(py, ids, name);
    }
    // One `str` for every row of an id: a run has many more rows than images.
    let mut made: HashMap<u64, Py<PyAny>> = HashMap::new();
    let out = (ids.iter())
        .map(|&id| match made.entry(id) {
            Entry::Occupied(text) => Ok(text.get().clone_ref(py)),
            Entry::Vacant(slot) => {
                let text = id_py(names, id).into_pyobject(py)?.unbind();
                Ok(slot.insert(text).clone_ref(py))
            }
        })
        .collect::<PyResult<Vec<Py<PyAny>>>>()?;
    Ok(PyArray1::from_vec(py, out).into_any().unbind())
}

/// [`id_column`] for a column some rows have no id in: -1 there among
/// numbers, and `None` among text.
pub(crate) fn sparse_id_column(
    py: Python<'_>,
    ids: Column<'_, u64>,
    names: &IdNames,
    name: &str,
) -> PyResult<Py<PyAny>> {
    let given = |i: usize| ids.get(i).copied();
    let first = (0..ids.len()).find_map(given);
    if ids.missing().is_none() || first.is_none() {
        return match first {
            Some(_) => id_column(py, ids.values(), names, name),
            None => Ok(PyArray1::from_vec(py, vec![-1_i64; ids.len()])
                .into_any()
                .unbind()),
        };
    }
    if is_text(names, first) {
        let out = (0..ids.len())
            .map(|i| {
                Ok(given(i)
                    .map(|id| id_py(names, id))
                    .into_pyobject(py)?
                    .unbind())
            })
            .collect::<PyResult<Vec<Py<PyAny>>>>()?;
        return Ok(PyArray1::from_vec(py, out).into_any().unbind());
    }
    let out = (0..ids.len())
        .map(|i| match given(i) {
            Some(id) => i64::try_from(id).map_err(|_| past_int64(id, name)),
            None => Ok(-1),
        })
        .collect::<PyResult<Vec<i64>>>()?;
    Ok(PyArray1::from_vec(py, out).into_any().unbind())
}

/// Whether `id` was written as text.
fn is_text(names: &IdNames, id: Option<u64>) -> bool {
    id.is_some_and(|id| names.text(id).is_some())
}

/// `error` for Python, each id of a text in its message shown as the text.
/// The evaluator that raised it may never have kept the texts, so they come
/// from everything the call was given.
pub(crate) fn told<'a>(names: impl IntoIterator<Item = &'a IdNames>, error: Error) -> PyErr {
    let lookup =
        |message: String| (names.into_iter()).fold(message, |message, names| names.tell(message));
    match error {
        Error::InvalidInput(message) => to_pyerr(Error::InvalidInput(lookup(message))),
        Error::InvalidState(message) => to_pyerr(Error::InvalidState(lookup(message))),
        e @ (Error::UnknownAnnIds(_) | Error::UnknownCategoryIds(_)) => {
            pyo3::exceptions::PyKeyError::new_err(lookup(e.to_string()))
        }
        e @ (Error::Io(_) | Error::Json(_) | Error::Convert(_)) => to_pyerr(e),
    }
}

/// What ids a reader takes.
enum Takes {
    /// Numbers alone: the pycocotools surface, and a lookup in data whose ids
    /// are numbers.
    Numbers,
    /// Text alone, for a lookup in data whose ids are text; one of them.
    Texts(String),
    /// Both: new data.
    Either,
}

/// Reads ids as numbers, and collects the texts of those that are text.
pub(crate) struct IdReader {
    takes: Takes,
    names: RefCell<IdNames>,
}

impl IdReader {
    fn new(takes: Takes) -> Self {
        IdReader {
            takes,
            names: RefCell::default(),
        }
    }

    /// Takes numbers alone, as pycocotools has them.
    pub(crate) fn numbers() -> Self {
        Self::new(Takes::Numbers)
    }

    /// Takes numbers and text: an id of new data.
    pub(crate) fn either() -> Self {
        Self::new(Takes::Either)
    }

    /// Takes the kind that `ids` are, for an id to look up among them. Text
    /// asked of numbers finds nothing, so it is the wrong kind of argument
    /// and not an empty answer: `labels="person"` is most likely a name.
    pub(crate) fn like(names: &IdNames, ids: impl IntoIterator<Item = u64>) -> Self {
        Self::new(match ids.into_iter().next() {
            None => Takes::Either,
            Some(id) => match names.text(id) {
                None => Takes::Numbers,
                Some(text) => Takes::Texts(text.to_owned()),
            },
        })
    }

    /// The texts of the ids read.
    pub(crate) fn into_names(self) -> IdNames {
        self.names.into_inner()
    }

    /// The texts of the ids read so far.
    pub(crate) fn names(&self) -> IdNames {
        self.names.borrow().clone()
    }

    fn wrong_kind(&self, got: impl std::fmt::Display) -> Option<PyErr> {
        match &self.takes {
            Takes::Texts(text) => Some(pyo3::exceptions::PyTypeError::new_err(format!(
                "expected a string, as the ids here are, such as {text:?}, got {got}"
            ))),
            Takes::Numbers | Takes::Either => None,
        }
    }

    /// One id. A number follows the one rule for it ([`extract_int`]), and a
    /// `str`, a `numpy.str_` included, is text whatever it holds: `"139"` is
    /// not 139.
    pub(crate) fn read(&self, v: &Bound<'_, PyAny>) -> PyResult<u64> {
        if matches!(self.takes, Takes::Numbers) {
            return extract_int(v);
        }
        if let Ok(text) = v.cast::<PyString>() {
            let mut names = self.names.borrow_mut();
            return names.add(text.to_str()?).map_err(to_pyerr);
        }
        if (v.cast::<PyUntypedArray>()).is_ok_and(|a| a.ndim() == 0 && holds_objects(a)) {
            return self.read(&v.call_method0("item")?);
        }
        match self.wrong_kind(v.repr()?) {
            Some(e) => Err(e),
            None => match extract_int(v) {
                Ok(id) => Ok(id),
                Err(_) => Err(not_a(v, "a non-negative integer or a string")?),
            },
        }
    }

    /// A 1-D sequence of ids: a list or tuple, or a numpy array of numbers,
    /// of `str`, or of objects.
    pub(crate) fn column(&self, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
        if matches!(self.takes, Takes::Numbers) {
            return u64_vec(obj, name);
        }
        let read = |items: &Bound<'_, PyAny>| id_vec(items, name, "ids", |v| self.read(v));
        match obj.cast::<PyUntypedArray>() {
            // The items as Python objects, in one call.
            Ok(array) if array.ndim() == 1 && holds_objects(array) => {
                read(&obj.call_method0(pyo3::intern!(obj.py(), "tolist"))?)
            }
            Ok(array) if array.ndim() == 1 => {
                let ids = u64_vec(obj, name)?;
                match ids.first().and_then(|first| self.wrong_kind(first)) {
                    Some(e) => Err(with_context(obj.py(), name, e)),
                    None => Ok(ids),
                }
            }
            _ => read(obj),
        }
    }

    /// [`column`](Self::column), once every number fits the `int64` array the
    /// column is read back as: a `ValueError` naming the column otherwise, so
    /// that anything built can be read.
    pub(crate) fn stored_column(&self, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
        let ids = self.column(obj, name)?;
        let names = self.names.borrow();
        match (ids.iter()).find(|&&id| i64::try_from(id).is_err() && names.text(id).is_none()) {
            Some(&id) => Err(past_int64(id, name)),
            None => Ok(ids),
        }
    }

    /// Ids already read, whose texts are in `names`: their first one is the
    /// kind this takes.
    pub(crate) fn check(&self, names: &IdNames, ids: &[u64]) -> PyResult<()> {
        let Some(&first) = ids.first() else {
            return Ok(());
        };
        let text = names.text(first);
        let wrong = match (&self.takes, text) {
            (Takes::Numbers, Some(text)) => Some(pyo3::exceptions::PyTypeError::new_err(format!(
                "expected numbers, as the ids here are, got {text:?}"
            ))),
            (Takes::Texts(_), None) => self.wrong_kind(first),
            _ => None,
        };
        wrong.map_or(Ok(()), Err)
    }
}

/// Whether a numpy array holds text or Python objects, whose items a Python
/// loop reads.
fn holds_objects(array: &Bound<'_, PyUntypedArray>) -> bool {
    matches!(array.dtype().kind(), b'U' | b'O' | b'T')
}
