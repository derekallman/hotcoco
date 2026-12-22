//! The names that go away in hotcoco 2.0, and the warning each one gives.
//!
//! In 2.0 a shim has the names its reference has and no others: pycocotools' on
//! `COCO`, `COCOeval`, `Params`, and `mask`, and lvis-api's on `LVIS` and what
//! `LVISEval` makes. What hotcoco added to them is on the native types, as are the
//! readers the family evaluators had before `compute()`.
//!
//! A binding method that goes away calls [`goes`] first. The table on the stability
//! page has every such name, and `tests/test_old_names.py` holds the two to each
//! other and to the names the references have.

use pyo3::exceptions::PyDeprecationWarning;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};

use crate::{HotcocoWarning, warn_as};

/// `HotcocoDeprecationWarning`. `create_exception!` gives a class one base, and this
/// one has two: a filter on `HotcocoWarning` catches it with the rest, and Python
/// treats it as the `DeprecationWarning` it is.
pub(crate) fn category(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    static CATEGORY: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let class = CATEGORY.get_or_try_init(py, || {
        let bases = (
            py.get_type::<HotcocoWarning>(),
            py.get_type::<PyDeprecationWarning>(),
        );
        let body = PyDict::new(py);
        body.set_item("__module__", "hotcoco")?;
        body.set_item(
            "__doc__",
            "The call uses a name that goes away in hotcoco 2.0.\n\n\
             The message says what to use instead. Also a ``DeprecationWarning``, so \
             Python shows it for code in ``__main__`` and in tests, and hides it for \
             code in a library.",
        )?;
        let class = py
            .get_type::<PyType>()
            .call1(("HotcocoDeprecationWarning", bases, body))?;
        Ok::<_, PyErr>(class.cast_into::<PyType>()?.unbind())
    })?;
    Ok(class.bind(py).clone())
}

/// Warns that `old` goes away in 2.0, and to use `instead`.
///
/// Says nothing when the caller is hotcoco's own Python code, such as the command
/// line: the user of that has no call to change.
pub(crate) fn goes(py: Python<'_>, old: &str, instead: &str) -> PyResult<()> {
    if called_by_hotcoco(py) {
        return Ok(());
    }
    let message = format!("{old} goes away in hotcoco 2.0; use {instead}");
    warn_as(py, category(py)?.as_any(), &message)
}

/// Whether the Python code that is running belongs to this package. A Rust method has
/// no frame of its own, so the innermost one is its caller's.
fn called_by_hotcoco(py: Python<'_>) -> bool {
    let package = || -> PyResult<String> {
        let frame = py.import("sys")?.call_method1("_getframe", (0,))?;
        frame
            .getattr("f_globals")?
            .get_item("__package__")?
            .extract()
    };
    // No frame, or no package: a script, a notebook, an embedding program.
    package().is_ok_and(|name| name == "hotcoco" || name.starts_with("hotcoco."))
}
