//! Python bindings for `hotcoco::io` — MOTChallenge, MOTS, TAO / BURST, and YouTube-VIS loaders.

use std::path::PathBuf;

use pyo3::prelude::*;

use crate::data::{PyDataset, PyPredictions};
use crate::to_pyerr;

#[doc = "Load a MOTChallenge ground-truth folder into a sequence-backed ``Dataset``.

Reads ``{gt_folder}/{seq}/gt/gt.txt`` and ``{gt_folder}/{seq}/seqinfo.ini``
for each sequence listed in ``seqmap`` (or every non-hidden subfolder when
``seqmap`` is ``None``).

Raises ``FileNotFoundError`` for missing folders or files and ``ValueError``
for malformed rows, missing ``seqLength``, or out-of-range frames."]
#[pyfunction]
#[pyo3(signature = (gt_folder, *, seqmap=None))]
fn load_mot(py: Python<'_>, gt_folder: PathBuf, seqmap: Option<PathBuf>) -> PyResult<PyDataset> {
    let dataset = py
        .detach(|| hotcoco_core::io::load_mot(&gt_folder, seqmap.as_deref()))
        .map_err(to_pyerr)?;
    PyDataset::loaded(py, dataset)
}

#[doc = "Load MOTChallenge prediction files (``{pred_folder}/{seq}.txt``) into
``Predictions``.

Reads sequences listed in ``seqmap`` (one header line, then one sequence
name per line), or sequences present in ``gt`` when ``seqmap`` is ``None`` and
``gt`` is provided, or every ``*.txt`` file in ``pred_folder`` when both are
``None``. When ``gt`` is provided, validates frame indices against each
sequence's ``num_frames`` and populates ``image_ids`` aligned to ``gt``.

Raises ``FileNotFoundError`` for missing folders or files and ``ValueError``
for malformed rows, an invalid ``seqmap``, or out-of-range frames."]
#[pyfunction]
#[pyo3(signature = (pred_folder, *, seqmap=None, gt=None))]
fn load_mot_predictions(
    py: Python<'_>,
    pred_folder: PathBuf,
    seqmap: Option<PathBuf>,
    gt: Option<&Bound<'_, PyDataset>>,
) -> PyResult<PyPredictions> {
    let gt_arc = gt.map(|g| g.get().dataset());
    let pred = py
        .detach(|| {
            hotcoco_core::io::load_mot_predictions(
                &pred_folder,
                seqmap.as_deref(),
                gt_arc.as_deref(),
            )
        })
        .map_err(to_pyerr)?;
    PyPredictions::loaded(py, pred)
}

#[doc = "Load a MOTS ground-truth folder into a sequence-backed ``Dataset``.

Reads space-delimited 6-column RLE mask files (``{gt_folder}/{seq}/gt/gt.txt``)
and ``{gt_folder}/{seq}/seqinfo.ini`` for each sequence listed in ``seqmap``
(or every non-hidden subfolder when ``seqmap`` is ``None``).

Raises ``FileNotFoundError`` for missing folders or files and ``ValueError``
for invalid ``seqinfo.ini``, wrong column counts, invalid RLE counts, or
out-of-range frames."]
#[pyfunction]
#[pyo3(signature = (gt_folder, *, seqmap=None))]
fn load_mots(py: Python<'_>, gt_folder: PathBuf, seqmap: Option<PathBuf>) -> PyResult<PyDataset> {
    let dataset = py
        .detach(|| hotcoco_core::io::load_mots(&gt_folder, seqmap.as_deref()))
        .map_err(to_pyerr)?;
    PyDataset::loaded(py, dataset)
}

#[doc = "Load MOTS prediction files (``{pred_folder}/{seq}.txt``) into
``Predictions``.

Reads space-delimited 6-column RLE mask files for sequences listed in
``seqmap`` (or in ``gt`` when ``seqmap`` is ``None`` and ``gt`` is provided,
or every ``*.txt`` file in ``pred_folder`` when both are ``None``) and
validates every RLE count string upfront. When ``gt`` is provided, validates
frames against each sequence's ``num_frames`` and populates ``image_ids``.

Raises ``FileNotFoundError`` for missing folders or files and ``ValueError``
for wrong column counts, invalid RLE counts, an invalid ``seqmap``, or
out-of-range frames."]
#[pyfunction]
#[pyo3(signature = (pred_folder, *, seqmap=None, gt=None))]
fn load_mots_predictions(
    py: Python<'_>,
    pred_folder: PathBuf,
    seqmap: Option<PathBuf>,
    gt: Option<&Bound<'_, PyDataset>>,
) -> PyResult<PyPredictions> {
    let gt_arc = gt.map(|g| g.get().dataset());
    let pred = py
        .detach(|| {
            hotcoco_core::io::load_mots_predictions(
                &pred_folder,
                seqmap.as_deref(),
                gt_arc.as_deref(),
            )
        })
        .map_err(to_pyerr)?;
    PyPredictions::loaded(py, pred)
}

#[doc = "Load a TAO / BURST COCO-video ground-truth JSON file into a
sequence-backed ``Dataset``.

Preserves real video ids (``Sequence.id``), real image ids (``Image.id``),
federated ``neg_category_ids`` / ``not_exhaustive_category_ids`` on sequences
and frames, and category ``frequency`` buckets (``\"r\"``, ``\"c\"``, ``\"f\"``).
Supports ``bbox`` and/or ``segmentation`` (compressed RLE, uncompressed RLE,
and polygons).

Raises ``FileNotFoundError`` for missing files and ``ValueError`` for malformed
JSON, missing required keys, duplicate ids, unknown references, non-finite
values, or invalid masks."]
#[pyfunction]
#[pyo3(signature = (gt_json))]
fn load_tao(py: Python<'_>, gt_json: PathBuf) -> PyResult<PyDataset> {
    let dataset = py
        .detach(|| hotcoco_core::io::load_tao(&gt_json))
        .map_err(to_pyerr)?;
    PyDataset::loaded(py, dataset)
}

#[doc = "Load TAO / BURST prediction JSON into ``Predictions``.

Reads a JSON list of ``{image_id, category_id, track_id, score, bbox?,
segmentation?, video_id?}`` records. When ``gt`` is provided, resolves each
``image_id`` across ``gt``'s sequences, validates ``video_id`` matches the
owning sequence id when present, and populates ``sequence_names``,
``sequence_ids``, and 1-based ``frame_ids``.

Raises ``FileNotFoundError`` for missing files and ``ValueError`` for malformed
JSON, non-finite scores or boxes, missing geometry, invalid masks, unknown
``image_id``, or mismatched ``video_id``."]
#[pyfunction]
#[pyo3(signature = (pred_json, *, gt=None))]
fn load_tao_predictions(
    py: Python<'_>,
    pred_json: PathBuf,
    gt: Option<&Bound<'_, PyDataset>>,
) -> PyResult<PyPredictions> {
    let gt_arc = gt.map(|g| g.get().dataset());
    let pred = py
        .detach(|| hotcoco_core::io::load_tao_predictions(&pred_json, gt_arc.as_deref()))
        .map_err(to_pyerr)?;
    PyPredictions::loaded(py, pred)
}

#[doc = "Load a YouTube-VIS ground-truth JSON file into a sequence-backed ``Dataset``.

Reads ``{videos, categories, annotations}`` and builds one ``Sequence`` per
video, preserving ``Sequence.id``, frame count, and per-track ``track_id``.
Supports ``segmentations`` (polygons, compressed RLE, or uncompressed RLE),
``bboxes``, and ``areas``.

Raises ``FileNotFoundError`` for missing files and ``ValueError`` for malformed
JSON, missing required keys, duplicate or unknown ids, invalid video lengths,
empty tracks, non-finite values, or invalid masks."]
#[pyfunction]
#[pyo3(signature = (gt_json))]
fn load_ytvis(py: Python<'_>, gt_json: PathBuf) -> PyResult<PyDataset> {
    let dataset = py
        .detach(|| hotcoco_core::io::load_ytvis(&gt_json))
        .map_err(to_pyerr)?;
    PyDataset::loaded(py, dataset)
}

#[doc = "Load YouTube-VIS prediction JSON into ``Predictions``.

Reads a JSON list of ``{video_id, category_id, score, segmentations?,
bboxes?}`` track entries, assigns 1-based ``track_id`` values, and expands
non-null frames into rows. When ``gt`` is provided, resolves ``video_id``
against ``gt.sequences``, validates track lengths, fills missing mask canvas
sizes from the sequence, and populates ``sequence_names`` and ``image_ids``.

Raises ``FileNotFoundError`` for missing files and ``ValueError`` for malformed
JSON, missing or non-finite scores, missing geometry, length mismatches, unknown
``video_id`` when ``gt`` is provided, non-finite boxes, or invalid masks."]
#[pyfunction]
#[pyo3(signature = (pred_json, *, gt=None))]
fn load_ytvis_predictions(
    py: Python<'_>,
    pred_json: PathBuf,
    gt: Option<&Bound<'_, PyDataset>>,
) -> PyResult<PyPredictions> {
    let gt_arc = gt.map(|g| g.get().dataset());
    let pred = py
        .detach(|| hotcoco_core::io::load_ytvis_predictions(&pred_json, gt_arc.as_deref()))
        .map_err(to_pyerr)?;
    PyPredictions::loaded(py, pred)
}

pub fn register(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "io")?;
    m.add_function(wrap_pyfunction!(load_mot, &m)?)?;
    m.add_function(wrap_pyfunction!(load_mot_predictions, &m)?)?;
    m.add_function(wrap_pyfunction!(load_mots, &m)?)?;
    m.add_function(wrap_pyfunction!(load_mots_predictions, &m)?)?;
    m.add_function(wrap_pyfunction!(load_tao, &m)?)?;
    m.add_function(wrap_pyfunction!(load_tao_predictions, &m)?)?;
    m.add_function(wrap_pyfunction!(load_ytvis, &m)?)?;
    m.add_function(wrap_pyfunction!(load_ytvis_predictions, &m)?)?;
    Ok(m)
}
