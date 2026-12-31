//! Python bindings for `hotcoco::tracking` — HOTA, CLEAR, Identity, and TrackMAP
//! on MOTChallenge 2D boxes, MOTS pixel masks, TAO / BURST, and YouTube-VIS.
//!
//! `TrackingEval` is fed one sequence at a time or from a sequence-backed
//! `Dataset`: each `update` evaluates its sequence and keeps only the result,
//! so the whole state is the configuration plus per-sequence results. It pickles
//! and `merge`s, as `SemanticEval` does, which is what a sharded run needs.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use hotcoco_core::tracking::{Benchmark, METRIC_NAMES, TrackingEval, TrackingGeometry};

use crate::convert::{extract_int, f64_matrix_arg, is_bool, type_name, with_context};
use crate::data::{PyDataset, PyPredictions, PySequence};
use crate::report::PyReport;
use crate::{DatasetWarning, to_pyerr, warn};

fn cast_arg<'a, 'py, T: pyo3::PyTypeInfo>(
    arg: &'a Bound<'py, PyAny>,
    method: &str,
    param: &str,
    expected: &str,
) -> PyResult<&'a Bound<'py, T>> {
    arg.cast::<T>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{method}() expects a {expected} as {param}, got {}",
            type_name(arg)
        ))
    })
}

#[doc = "Multi-object tracking evaluation: HOTA, CLEAR (MOTA, MOTP), Identity
(IDF1), and TrackMAP against TrackEval on MOTChallenge 2D boxes, MOTS masks,
TAO / BURST, and YouTube-VIS.

Parameters
----------
benchmark : str or None, default None
    The benchmark clean-up and protocol to apply: ``\"MOT15\"``, ``\"MOT16\"``,
    ``\"MOT17\"``, ``\"MOT20\"``, ``\"MOTS\"``, ``\"TAO\"``, or
    ``\"YouTubeVIS\"`` (also ``\"youtube_vis\"``, ``\"youtube-vis\"``,
    ``\"ytvis\"``), in any case. ``None`` evaluates every row as given, which
    is what a dataset of your own wants. An unknown name raises ``ValueError``.
geometry : str or None, default None
    Matching geometry: ``\"box\"`` (or ``\"bbox\"``) or ``\"mask\"`` (or
    ``\"segm\"``). ``None`` chooses ``\"mask\"`` for ``\"MOTS\"`` and
    ``\"YouTubeVIS\"``, and ``\"box\"`` otherwise. ``\"YouTubeVIS\"`` supports
    both ``\"mask\"`` (default) and ``\"box\"``.
clear_threshold : float, default 0.5
    The IoU at which CLEAR counts a match, TrackEval's ``THRESHOLD`` option.
identity_threshold : float, default 0.5
    The same for Identity. Either threshold outside 0 to 1 raises
    ``ValueError``.

Example
-------
::

    import numpy as np
    from hotcoco.tracking import TrackingEval

    ev = TrackingEval(\"MOT17\")
    gt = np.loadtxt(\"MOT17-02-FRCNN/gt/gt.txt\", delimiter=\",\", ndmin=2)
    pred = np.loadtxt(\"MyTracker/data/MOT17-02-FRCNN.txt\", delimiter=\",\", ndmin=2)
    ev.update(\"MOT17-02-FRCNN\", gt, pred, num_frames=600)
    report = ev.compute()
    print(report)                   # TrackEval's HOTA, CLEAR, Identity, and Count tables
    report.metrics[\"HOTA\"]

A whole benchmark in the folder layout TrackEval reads::

    ev.update_folders(\"gt/mot_challenge/MOT17-train\", \"trackers/mot_challenge/MOT17-train/MyTracker/data\")
"]
#[pyclass(name = "TrackingEval", module = "hotcoco.tracking")]
pub(crate) struct PyTrackingEval {
    inner: TrackingEval,
}

#[pymethods]
impl PyTrackingEval {
    #[new]
    #[pyo3(signature = (benchmark=None, *, geometry=None, clear_threshold=0.5, identity_threshold=0.5))]
    fn new(
        benchmark: Option<&str>,
        geometry: Option<&str>,
        clear_threshold: f64,
        identity_threshold: f64,
    ) -> PyResult<Self> {
        let benchmark = benchmark
            .map(str::parse::<Benchmark>)
            .transpose()
            .map_err(to_pyerr)?;
        let geometry = geometry
            .map(str::parse::<TrackingGeometry>)
            .transpose()
            .map_err(to_pyerr)?;
        let inner = match geometry {
            Some(g) => {
                TrackingEval::with_geometry(benchmark, g, clear_threshold, identity_threshold)
            }
            None => TrackingEval::new(benchmark, clear_threshold, identity_threshold),
        }
        .map_err(to_pyerr)?;
        Ok(PyTrackingEval { inner })
    }

    #[doc = "Evaluate one sequence and keep its result.

``gt`` and ``pred`` are 2-D arrays of MOTChallenge rows, one box per row —
``frame, id, x, y, w, h, conf, class, visibility``, as ``gt.txt`` and a
tracker's file hold them — as a numpy array of any integer or float dtype or
a list of rows. Ground truth needs the first 8 columns with a benchmark and 6
without; predictions need 6, and a prediction row without a class column is a
pedestrian. Frames count from 1 to ``num_frames``, which the rows cannot say:
a frame with no boxes still counts. An empty array is a side with no boxes.

The rows are copied, and the evaluation runs without the GIL. Raises
``ValueError``, naming the sequence, for a name already evaluated, too few
columns, a frame outside ``1..num_frames``, a ``num_frames`` too large to
index, a frame or track id that is fractional or negative, a box or confidence
that is not finite, a box whose far edge or area passes the largest float, a
track id twice in one frame, or a benchmark's class rule: a prediction class
above 1, or a ground-truth class outside 1..13 in a frame with predictions.
Nothing is kept then."]
    #[pyo3(signature = (name, gt, pred, *, num_frames))]
    fn update(
        &mut self,
        py: Python<'_>,
        name: &str,
        gt: &Bound<'_, PyAny>,
        pred: &Bound<'_, PyAny>,
        num_frames: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let num_frames: usize =
            extract_int(num_frames).map_err(|e| with_context(py, "num_frames", e))?;
        let (gt, gt_ncols) = track_rows(gt, "gt")?;
        let (pred, pred_ncols) = track_rows(pred, "pred")?;
        let inner = &mut self.inner;
        py.detach(|| inner.update(name, &gt, gt_ncols, &pred, pred_ncols, num_frames))
            .map_err(to_pyerr)
    }

    #[doc = "Evaluate every sequence of a benchmark laid out as TrackEval reads it,
in parallel without the GIL. Returns how many sequences were evaluated.

Sequence ``s`` is ``{gt_folder}/{s}/gt/gt.txt``, its frame count the
``seqLength`` in ``{gt_folder}/{s}/seqinfo.ini``, against the predictions in
``{pred_folder}/{s}.txt``. The sequences are the ones a TrackEval ``seqmap``
file names — a header line, then a name per line — or, without one, every
folder in ``gt_folder`` whose name does not start with a dot. A file is
comma-separated, or whitespace-separated on a line with no comma.

Raises ``FileNotFoundError`` (an ``OSError``) naming a folder or file that is
missing, and ``ValueError`` for a line that is not numbers, a ``seqinfo.ini``
with no ``seqLength``, a sequence already evaluated, or anything ``update``
refuses. Nothing is kept then."]
    #[pyo3(signature = (gt_folder, pred_folder, *, seqmap=None))]
    fn update_folders(
        &mut self,
        py: Python<'_>,
        gt_folder: PathBuf,
        pred_folder: PathBuf,
        seqmap: Option<PathBuf>,
    ) -> PyResult<usize> {
        let inner = &mut self.inner;
        py.detach(|| inner.update_folders(&gt_folder, &pred_folder, seqmap.as_deref()))
            .map_err(to_pyerr)
    }

    #[doc = "Evaluate a single ``Sequence`` against ``Predictions``, without the GIL.

Predictions match ``gt`` by ``frame_ids`` (1-based ``1..=gt.num_frames``) or
``image_ids`` mapped through ``gt.frames``. If ``pred`` carries
``sequence_names``, every entry must equal ``gt.name``.

Raises ``TypeError`` when ``gt`` is not a ``Sequence`` or ``pred`` is not a
``Predictions``, and ``ValueError`` for an already-evaluated sequence, missing
required geometry or tracking columns, or invalid frame or track ids. Nothing
is kept then."]
    #[pyo3(signature = (gt, pred))]
    fn update_sequence(
        &mut self,
        py: Python<'_>,
        gt: &Bound<'_, PyAny>,
        pred: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let gt = cast_arg::<PySequence>(gt, "update_sequence", "gt", "Sequence")?;
        let pred = cast_arg::<PyPredictions>(pred, "update_sequence", "pred", "Predictions")?;
        let gt = Arc::clone(&gt.get().inner);
        let pred = Arc::clone(&pred.get().inner);
        let inner = &mut self.inner;
        py.detach(|| inner.update_sequence(&gt, &pred))
            .map_err(to_pyerr)
    }

    #[doc = "Evaluate all sequences in a sequence-backed ``Dataset`` in parallel,
without the GIL.

Predictions route to sequences by ``(sequence_names, frame_ids)`` when both
columns are present (rows whose ``sequence_name`` is absent from ``gt`` are
ignored), or by ``image_ids`` mapped through each sequence's frame images.

Raises ``TypeError`` when ``gt`` is not a ``Dataset`` or ``pred`` is not a
``Predictions``, and ``ValueError`` when ``gt`` has no sequences, any sequence
name was already evaluated, routing columns are missing or inconsistent, or any
sequence fails validation. Nothing is kept then."]
    #[pyo3(signature = (gt, pred))]
    fn update_dataset(
        &mut self,
        py: Python<'_>,
        gt: &Bound<'_, PyAny>,
        pred: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let gt = cast_arg::<PyDataset>(gt, "update_dataset", "gt", "Dataset")?;
        let pred = cast_arg::<PyPredictions>(pred, "update_dataset", "pred", "Predictions")?;
        let gt = gt.get().dataset();
        let pred = Arc::clone(&pred.get().inner);
        let inner = &mut self.inner;
        py.detach(|| inner.update_dataset(&gt, &pred))
            .map_err(to_pyerr)
    }

    #[doc = "Add another evaluator's sequences to this one — the shards of a
distributed run. Raises ``ValueError`` if the two differ in benchmark,
geometry, or thresholds, share a sequence name, or are the same evaluator;
nothing is added then."]
    fn merge(slf: &Bound<'_, Self>, other: &Bound<'_, PyTrackingEval>) -> PyResult<()> {
        // Borrowing one object both ways is a `RuntimeError` from the cell,
        // which names neither the argument nor what is wrong with it.
        if slf.is(other) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "an evaluator cannot merge with itself; merge takes the other shards",
            ));
        }
        slf.borrow_mut()
            .inner
            .merge(&other.borrow().inner)
            .map_err(to_pyerr)
    }

    #[getter]
    #[doc = "The benchmark whose clean-up this run applies, such as ``\"MOT17\"``, or
``None``."]
    fn benchmark(&self) -> Option<&'static str> {
        self.inner.benchmark().map(Benchmark::as_str)
    }

    #[getter]
    #[doc = "The matching geometry used for evaluation: ``\"box\"`` or ``\"mask\"``."]
    fn geometry(&self) -> &'static str {
        self.inner.geometry().as_str()
    }

    #[getter]
    fn clear_threshold(&self) -> f64 {
        self.inner.clear_threshold()
    }

    #[getter]
    fn identity_threshold(&self) -> f64 {
        self.inner.identity_threshold()
    }

    #[doc = "The run as a ``Report``: the combined run's 44 values under TrackEval's
field names in ``metrics`` (plus ``TrackAP*`` for ``\"TAO\"``, and ``TrackAP*``
and ``TrackAR*`` for ``\"YouTubeVIS\"``), each sequence's values and ``Frames``
under its name in ``per_group``, HOTA's per-threshold values in ``curves`` with
their ``alphas`` axis, and TrackEval's four tables as ``print(report)`` shows
them. Each of the report's ``deviations`` is emitted first as a
``ReferenceDeviationWarning``. Raises ``RuntimeError`` before any sequence is
added."]
    fn compute(&self, py: Python<'_>) -> PyResult<PyReport> {
        let report = self.inner.report().map_err(to_pyerr)?;
        if self.inner.has_duplicate_class_names() {
            warn::<DatasetWarning>(
                py,
                "multiple classes share a display name; per_class keys are disambiguated with (id=...)",
            )?;
        }
        PyReport::computed(py, &report)
    }

    #[doc = "HOTA's per-threshold values for the sequence named: ``alphas``, the 19
localization thresholds from 0.05 to 0.95 as TrackEval builds them, and one value
per threshold for ``HOTA``, ``DetA``, ``AssA``, ``DetRe``, ``DetPr``, ``AssRe``,
``AssPr``, ``LocA``, ``OWTA``, and the counts ``HOTA_TP``, ``HOTA_FN``, and
``HOTA_FP``, as floats. The combined run's are ``compute().curves``. Raises
``RuntimeError`` before any sequence is added, and ``KeyError`` for a sequence
that was not."]
    fn sequence_curves<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let curves = self
            .inner
            .sequence_curves(name)
            .map_err(to_pyerr)?
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("no sequence {name:?} was evaluated"))
            })?;
        let d = PyDict::new(py);
        for (curve, values) in curves {
            d.set_item(curve, values)?;
        }
        Ok(d)
    }

    /// Pickle and `copy.deepcopy`, the way a DDP loop gathers shards: the
    /// whole state is the configuration and each sequence's result,
    /// serialized as JSON.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let state = slf.borrow().__getstate__(py)?;
        Ok((slf.get_type(), (), state).into_pyobject(py)?.into_any())
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = serde_json::from_slice(state)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }
}

/// MOTChallenge rows as `(values, ncols)`, read as `f64_matrix_arg` reads a
/// matrix, but with a bool refused: a row is a record, and a bool is no
/// frame, id, or number in any record. The first bool cell of a list, or of
/// a bool or object array, is a `ValueError` naming it; a numeric array
/// holds none.
fn track_rows(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(Vec<f64>, usize)> {
    let (values, _, ncols) = f64_matrix_arg(obj, name)?;
    let numeric = obj
        .cast::<numpy::PyUntypedArray>()
        .is_ok_and(|a| matches!(a.dtype().kind(), b'i' | b'u' | b'f'));
    if !numeric {
        for (i, row) in obj.try_iter()?.enumerate() {
            for (j, cell) in row?.try_iter()?.enumerate() {
                let cell = cell?;
                if is_bool(&cell) {
                    let err = pyo3::exceptions::PyValueError::new_err(format!(
                        "expected a number, got {}",
                        cell.repr()?
                    ));
                    return Err(with_context(
                        obj.py(),
                        format_args!("{name}[{i}][{j}]"),
                        err,
                    ));
                }
            }
        }
    }
    Ok((values, ncols))
}

pub fn register(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "tracking")?;
    m.add_class::<PyTrackingEval>()?;
    m.add("METRIC_NAMES", METRIC_NAMES.to_vec())?;
    Ok(m)
}
