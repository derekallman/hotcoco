//! Python bindings for `hotcoco::tracking` — HOTA, CLEAR, and Identity on
//! 2D boxes.
//!
//! `TrackingEval` is fed whole sequences: each `update` evaluates the ones it is
//! given and keeps only their results, so the whole state is the
//! configuration plus a result per sequence. It pickles and `merge`s, as
//! `SemanticEval` does, which is what a sharded run needs.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use hotcoco_core::data::{Annotations, Predictions};
use hotcoco_core::tracking::{Benchmark, METRIC_NAMES, SequencePairs, TrackingEval};

use crate::convert::{extract_int, f64_matrix_arg, is_bool, record_list, type_name, with_context};
use crate::data::{PyDataset, PyPredictions, PyVideo};
use crate::ids::IdReader;
use crate::native::frame_items;
use crate::old_names::goes;
use crate::report::PyReport;
use crate::to_pyerr;

#[doc = "Multi-object tracking evaluation: HOTA, CLEAR (MOTA, MOTP), and Identity
(IDF1) against TrackEval, on 2D boxes.

Parameters
----------
geometry : str, default \"box\"
    What is compared: ``\"box\"``, the only one so far.
protocol : str, optional
    The MOTChallenge rules to apply: ``\"mot15\"``, ``\"mot16\"``,
    ``\"mot17\"``, or ``\"mot20\"``, in any case. They score pedestrians
    alone, which is label 1, and leave out the annotations marked ``ignore``.
    Without one every object is evaluated, whatever its label, which is what a
    dataset of your own wants. An unknown name raises ``ValueError``.
clear_threshold : float, default 0.5
    The IoU at which CLEAR counts a match, TrackEval's ``THRESHOLD`` option.
identity_threshold : float, default 0.5
    The same for Identity. Either threshold outside 0 to 1 raises
    ``ValueError``.
benchmark : str, optional
    The earlier name of ``protocol``. It goes away in hotcoco 2.0.

Example
-------
A benchmark in the folders TrackEval reads::

    from hotcoco import Dataset, Predictions
    from hotcoco.tracking import TrackingEval

    gt = Dataset.from_mot(\"gt/mot_challenge/MOT17-train\")
    pred = Predictions.from_mot(\"trackers/mot_challenge/MOT17-train/MyTracker/data\")

    ev = TrackingEval(protocol=\"mot17\")
    ev.update(gt, pred)
    report = ev.compute()
    print(report)                   # TrackEval's HOTA, CLEAR, Identity, and Count tables
    report.metrics[\"HOTA\"]

One video at a time, in a loop::

    ev = TrackingEval()
    for name, frames in videos.items():
        targets, outputs = [], []
        for image, target in frames:
            boxes, track_ids = tracker(image)
            targets.append(target)          # {\"boxes\": ..., \"track_ids\": ...}
            outputs.append({\"boxes\": boxes, \"track_ids\": track_ids})
        ev.update(targets, outputs, sequence_id=name)
"]
#[pyclass(name = "TrackingEval", module = "hotcoco.tracking")]
pub(crate) struct PyTrackingEval {
    inner: TrackingEval,
}

impl PyTrackingEval {
    /// `RuntimeError`, the core's `InvalidState`, before any sequence is added.
    fn check_updated(&self) -> PyResult<()> {
        self.inner.results().map(drop).map_err(to_pyerr)
    }
}

#[pymethods]
impl PyTrackingEval {
    #[new]
    #[pyo3(
        signature = (
            geometry=Some("box"), *, protocol=None, clear_threshold=0.5, identity_threshold=0.5,
            benchmark=None
        ),
        // Without this the default of `geometry` shows as `...`.
        text_signature = "(geometry='box', *, protocol=None, clear_threshold=0.5, \
                          identity_threshold=0.5, benchmark=None)"
    )]
    fn new(
        py: Python<'_>,
        geometry: Option<&str>,
        protocol: Option<&str>,
        clear_threshold: f64,
        identity_threshold: f64,
        benchmark: Option<&str>,
    ) -> PyResult<Self> {
        // The benchmark used to come first, `None` included, where the
        // geometry is now. No geometry has a benchmark's name.
        let first = match geometry {
            Some("box") => None,
            None => Some(None),
            Some(name) if name.parse::<Benchmark>().is_ok() => Some(Some(name)),
            Some(other) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "geometry must be \"box\", the only one a tracking evaluator has, got {other:?}"
                )));
            }
        };
        if first.is_some() || benchmark.is_some() {
            goes(
                py,
                "TrackingEval(benchmark=)",
                "TrackingEval(protocol=), such as protocol=\"mot17\"",
            )?;
        }
        let given: Vec<&str> = [protocol, benchmark, first.flatten()]
            .into_iter()
            .flatten()
            .collect();
        let protocol = match given[..] {
            [] => None,
            [name] => Some(name.parse::<Benchmark>().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "protocol must be \"mot15\", \"mot16\", \"mot17\", or \"mot20\", got {name:?}"
                ))
            })?),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "benchmark is the earlier name of protocol: give protocol alone",
                ));
            }
        };
        let inner =
            TrackingEval::new(protocol, clear_threshold, identity_threshold).map_err(to_pyerr)?;
        Ok(PyTrackingEval { inner })
    }

    #[doc = "Evaluate whole sequences and keep their results.

``update(gt, pred)`` takes one of three forms.

A ``Dataset`` of videos and a ``Predictions`` give every sequence at once, and
the sequences run in parallel. The predictions name their images by
``image_ids``, or by ``sequence_ids`` and ``frame_ids``. Every sequence of
``gt`` counts: without predictions, everything in it is missed.

One ``Sequence`` of a dataset and the predictions on it give that sequence
alone: ``ev.update(seq, pred.filter(sequence_ids=[seq.id]))``.

Two lists of the same length give one video as a loop has it, an item for
every frame in order, those without objects included. A ground-truth item is
an ``Annotations``, an ``Image``, or a dict; a prediction item is a
``Predictions`` or a dict. A dict holds arrays: ``boxes`` as
``[x1, y1, x2, y2]``, ``track_ids``, optionally ``labels``, and optionally
``ignore`` for ground truth. Any other key is ignored. A value is a numpy
array or anything ``numpy.asarray`` reads, such as a CPU tensor.
``sequence_id``, an int or a string, names the video. Without it the videos
are numbered from 1 as they arrive.

Under a protocol the labels are MOTChallenge's class numbers, 1 the
pedestrian, and predictions without labels are pedestrians. Without one,
labels are not read: a track is matched with any other.

The results are read back by the id of the sequence, as text:
``report.per_group`` and ``sequence_curves()``.

Raises ``ValueError``, naming the sequence, for one that is already
evaluated, a track twice in one frame, a box that is not finite, an object
without a box or a track, ground truth without labels under a protocol that
reads them, or a class that breaks the protocol's rules; ``ValueError`` for a
prediction on an image or a sequence that ``gt`` does not have, and for lists
of different lengths; ``TypeError`` for a ``Dataset`` beside a list, and for
an item of the wrong kind; and ``RuntimeError`` when one evaluator is given
sequence ids in some updates and none in others. Nothing is kept then.

The earlier form ``update(name, gt, pred, num_frames=)``, with arrays of
MOTChallenge rows, works until hotcoco 2.0."]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "($self, gt, pred, *, sequence_id=None)"
    )]
    fn update(
        &mut self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let has = |key| kwargs.map_or(Ok(false), |kwargs| kwargs.contains(key));
        if has("num_frames")? || has("name")? {
            return self.update_rows(py, args, kwargs);
        }
        let Arguments {
            given: [gt, pred],
            option: sequence_id,
        } = arguments(["gt", "pred"], "sequence_id", args, kwargs)?;
        let pairs = sequence_pairs(&gt, &pred, sequence_id.as_ref())?;
        let inner = &mut self.inner;
        py.detach(|| inner.update_sequences(&pairs))
            .map(drop)
            .map_err(to_pyerr)
    }

    #[doc = "Evaluate every sequence of a benchmark laid out as TrackEval reads it,
in parallel without the GIL. Returns how many sequences were evaluated. Goes
away in hotcoco 2.0: ``Dataset.from_mot()`` and ``Predictions.from_mot()`` read
the same folders for ``update()``.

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
        goes(
            py,
            "TrackingEval.update_folders()",
            "Dataset.from_mot() and Predictions.from_mot(), and give both to TrackingEval.update()",
        )?;
        let inner = &mut self.inner;
        py.detach(|| inner.update_folders(&gt_folder, &pred_folder, seqmap.as_deref()))
            .map_err(to_pyerr)
    }

    #[doc = "Add another evaluator's sequences to this one — the shards of a
distributed run. Raises ``ValueError`` if the two differ in protocol or
thresholds, share a sequence, are the same evaluator, or numbered their
sequences for want of a ``sequence_id``; nothing is added then."]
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
    #[doc = "What is compared, ``\"box\"``."]
    fn geometry(_slf: &Bound<'_, Self>) -> &'static str {
        "box"
    }

    #[getter]
    #[doc = "The MOTChallenge rules this run applies, such as ``\"mot17\"``, or
``None``."]
    fn protocol(&self) -> Option<String> {
        (self.inner.benchmark()).map(|benchmark| benchmark.as_str().to_lowercase())
    }

    #[getter]
    #[doc = "``protocol`` in capitals, such as ``\"MOT17\"``, or ``None``. Goes away in
hotcoco 2.0."]
    fn benchmark(&self, py: Python<'_>) -> PyResult<Option<&'static str>> {
        goes(py, "TrackingEval.benchmark", "TrackingEval.protocol")?;
        Ok(self.inner.benchmark().map(Benchmark::as_str))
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
field names in ``metrics``, each sequence's values and ``Frames`` under its
id, as text, in ``per_group``, HOTA's per-threshold values in ``curves`` with their
``alphas`` axis, and TrackEval's four tables as ``print(report)`` shows them.
Each of the report's ``deviations`` is emitted first as a
``ReferenceDeviationWarning``. Raises ``RuntimeError`` before any sequence is
added."]
    fn compute(&self, py: Python<'_>) -> PyResult<PyReport> {
        self.check_updated()?;
        PyReport::computed(py, &self.inner.report().map_err(to_pyerr)?)
    }

    #[doc = "HOTA's per-threshold values for the sequence named: ``alphas``, the 19
localization thresholds from 0.05 to 0.95 as TrackEval builds them, and one value
per threshold for ``HOTA``, ``DetA``, ``AssA``, ``DetRe``, ``DetPr``, ``AssRe``,
``AssPr``, ``LocA``, ``OWTA``, and the counts ``HOTA_TP``, ``HOTA_FN``, and
``HOTA_FP``, as floats. ``name`` is the sequence's id. The combined run's are
``compute().curves``. Raises
``RuntimeError`` before any sequence is added, and ``KeyError`` for a sequence
that was not."]
    fn sequence_curves<'py>(
        &self,
        py: Python<'py>,
        name: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.check_updated()?;
        let name = name_arg(name, "name")?;
        let curves = self
            .inner
            .sequence_results()
            .get(&name)
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("no sequence {name:?} was evaluated"))
            })?
            .curves();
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

impl PyTrackingEval {
    /// `update(name, gt, pred, num_frames=)`: MOTChallenge rows, one sequence.
    fn update_rows(
        &mut self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let Arguments {
            given: [name, gt, pred],
            option: num_frames,
        } = arguments(["name", "gt", "pred"], "num_frames", args, kwargs)?;
        let Some(num_frames) = num_frames else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "update() missing 1 required keyword-only argument: 'num_frames'",
            ));
        };
        goes(
            py,
            "TrackingEval.update(name, gt, pred, num_frames=)",
            "TrackingEval.update(gt, pred), with a Dataset and Predictions or a list of each \
             frame's objects",
        )?;
        let name: String = name.extract()?;
        let num_frames: usize =
            extract_int(&num_frames).map_err(|e| with_context(py, "num_frames", e))?;
        let (gt, gt_ncols) = track_rows(&gt, "gt")?;
        let (pred, pred_ncols) = track_rows(&pred, "pred")?;
        let inner = &mut self.inner;
        py.detach(|| inner.update(&name, &gt, gt_ncols, &pred, pred_ncols, num_frames))
            .map_err(to_pyerr)
    }
}

/// The arguments of a call to `update`.
struct Arguments<'py, const N: usize> {
    given: [Bound<'py, PyAny>; N],
    /// The keyword, when it is there and not `None`.
    option: Option<Bound<'py, PyAny>>,
}

/// The arguments of a call to `update` that takes `names`, by position or by
/// name, and the keyword `option`: the two forms of `update` take different
/// ones, so Python cannot sort them out.
fn arguments<'py, const N: usize>(
    names: [&'static str; N],
    option: &'static str,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Arguments<'py, N>> {
    let refused = |why: String| {
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "update() {why}"
        )))
    };
    if args.len() > N {
        return refused(format!(
            "takes {} by position, got {} arguments",
            names.join(", "),
            args.len()
        ));
    }
    let mut given: Vec<Option<Bound<'py, PyAny>>> = args.iter().map(Some).collect();
    given.resize(N, None);
    let mut optional = None;
    for (key, value) in kwargs.into_iter().flatten() {
        let key: String = key.extract()?;
        if key == option {
            optional = Some(value).filter(|value| !value.is_none());
            continue;
        }
        match names.iter().position(|&name| name == key) {
            None => return refused(format!("got an unexpected keyword argument '{key}'")),
            Some(at) if given[at].is_some() => {
                return refused(format!("got multiple values for argument '{key}'"));
            }
            Some(at) => given[at] = Some(value),
        }
    }
    let missing = given.iter().position(Option::is_none).map(|at| names[at]);
    match <[Bound<'py, PyAny>; N]>::try_from(given.into_iter().flatten().collect::<Vec<_>>()) {
        Ok(given) => Ok(Arguments {
            given,
            option: optional,
        }),
        Err(_) => refused(format!(
            "missing required argument: '{}'",
            missing.unwrap_or_default()
        )),
    }
}

/// What `update(gt, pred, sequence_id=)` was given, as the sequences to
/// evaluate.
fn sequence_pairs(
    gt: &Bound<'_, PyAny>,
    pred: &Bound<'_, PyAny>,
    sequence_id: Option<&Bound<'_, PyAny>>,
) -> PyResult<SequencePairs> {
    let py = gt.py();
    if let Ok(pred) = pred.cast::<PyPredictions>() {
        // The whole dataset, or one sequence of it.
        let source = if let Ok(gt) = gt.cast::<PyDataset>() {
            Some((Arc::clone(gt.get().dataset()), None))
        } else if let Ok(sequence) = gt.cast::<PyVideo>() {
            let sequence = sequence.get();
            Some((Arc::clone(&sequence.dataset), Some(sequence.at)))
        } else {
            None
        };
        if let Some((dataset, sequence)) = source {
            if sequence_id.is_some() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "sequence_id names a video given as two lists: a Dataset and a Sequence \
                     have their own ids",
                ));
            }
            let pred = &pred.get().inner;
            return py
                .detach(|| match sequence {
                    None => dataset.sequence_pairs(pred),
                    Some(at) => dataset.sequence_pair(at, pred),
                })
                .map_err(to_pyerr);
        }
    }
    let (Some(gt_items), Some(pred_items)) = (record_list(gt), record_list(pred)) else {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "update() takes a Dataset or one of its sequences and a Predictions, or two lists \
             with one item per frame, got {} and {}",
            type_name(gt),
            type_name(pred)
        )));
    };
    let name = (sequence_id.map(|id| name_arg(id, "sequence_id"))).transpose()?;
    // Every array is read here, with the GIL held; core gets its own copies.
    let frames = frame_items(&gt_items, &pred_items)?;
    let frames: Vec<(&Annotations, &Predictions)> =
        frames.iter().map(|(gt, pred)| (&**gt, &**pred)).collect();
    py.detach(|| SequencePairs::from_frames(name, &frames))
        .map_err(to_pyerr)
}

/// The id of a sequence, an int or a string, as the text the results have it
/// under.
fn name_arg(id: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let ids = IdReader::either();
    let number = ids.read(id).map_err(|e| with_context(id.py(), what, e))?;
    let names = ids.into_names();
    Ok((names.text(number)).map_or_else(|| number.to_string(), str::to_owned))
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
