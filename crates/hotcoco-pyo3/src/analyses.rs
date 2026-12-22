//! The results of the detection analyses as Python dicts, as `COCOeval` and
//! `DetectionEval` both return them, so the two classes cannot disagree about
//! a shape.
//!
//! A category is named by the `name` each caller passes: the ground truth's
//! name for `COCOeval`, and the evaluator's class list for `DetectionEval`.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use hotcoco_core::data::IdNames;
use hotcoco_core::metrics::computed;
use hotcoco_core::{
    CalibrationResult, ComparisonResult, ConfusionMatrix, DtStatus, ErrorProfile, GtStatus,
    ImageDiagnostics, LabelErrorType, TideErrors,
};

use crate::convert::{calibration_bin_to_py, confusion_counts_to_py, map_to_dict, shaped_array};
use crate::ids::{id_py, ids_py};

pub(crate) fn confusion<'py>(
    py: Python<'py>,
    matrix: ConfusionMatrix,
    names: &IdNames,
) -> PyResult<Bound<'py, PyDict>> {
    let k = matrix.num_cats + 1;
    let dict = PyDict::new(py);
    let normalized = shaped_array(py, matrix.normalized(), [k, k])?;
    dict.set_item("matrix", confusion_counts_to_py(py, matrix.matrix, k)?)?;
    dict.set_item("normalized", normalized)?;
    dict.set_item("cat_ids", ids_py(names, &matrix.cat_ids))?;
    dict.set_item("cat_names", matrix.cat_names)?;
    dict.set_item("num_cats", matrix.num_cats)?;
    dict.set_item("iou_thr", matrix.iou_thr)?;
    Ok(dict)
}

pub(crate) fn tide<'py>(py: Python<'py>, errors: &TideErrors) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    // `TideErrors` uses `BTreeMap`, so iteration is already key-ordered and
    // the dict comes out byte-stable without sorting here.
    dict.set_item("delta_ap", map_to_dict(py, &errors.delta_ap)?)?;
    dict.set_item("counts", map_to_dict(py, &errors.counts)?)?;
    dict.set_item("ap_base", errors.ap_base)?;
    dict.set_item("pos_thr", errors.pos_thr)?;
    dict.set_item("bg_thr", errors.bg_thr)?;
    Ok(dict)
}

pub(crate) fn calibration<'py>(
    py: Python<'py>,
    result: &CalibrationResult,
    name: impl Fn(u64) -> String,
) -> PyResult<Bound<'py, PyDict>> {
    let bins = PyList::empty(py);
    for bin in &result.bins {
        bins.append(calibration_bin_to_py(py, bin)?)?;
    }
    let per_category = (result.per_category.iter()).map(|(&id, &ece)| (name(id), ece));
    let dict = PyDict::new(py);
    dict.set_item("ece", result.ece)?;
    dict.set_item("mce", result.mce)?;
    dict.set_item("bins", bins)?;
    dict.set_item("per_category", map_to_dict(py, per_category)?)?;
    dict.set_item("iou_threshold", result.iou_threshold)?;
    dict.set_item("n_bins", result.n_bins)?;
    dict.set_item("num_detections", result.num_detections)?;
    Ok(dict)
}

pub(crate) fn diagnostics<'py>(
    py: Python<'py>,
    found: &ImageDiagnostics,
    score_thr: f64,
    names: &IdNames,
    name: impl Fn(u64) -> String,
) -> PyResult<Bound<'py, PyDict>> {
    let id_of = |id: u64| id_py(names, id);
    let index = &found.annotations;
    let dt_status = (index.dt_status.iter()).map(|(&id, status)| {
        let status = match status {
            DtStatus::Tp => "tp",
            DtStatus::Fp => "fp",
        };
        (id_of(id), status)
    });
    let gt_status = (index.gt_status.iter()).map(|(&id, status)| {
        let status = match status {
            GtStatus::Matched => "matched",
            GtStatus::Fn => "fn",
        };
        (id_of(id), status)
    });

    let img_summary = PyDict::new(py);
    for (&id, summary) in &found.images {
        let image = PyDict::new(py);
        image.set_item("tp", summary.tp)?;
        image.set_item("fp", summary.fp)?;
        image.set_item("fn", summary.fn_count)?;
        image.set_item("f1", summary.f1)?;
        image.set_item("ap", summary.ap)?;
        let profile = match summary.error_profile {
            ErrorProfile::Perfect => "perfect",
            ErrorProfile::FpHeavy => "fp_heavy",
            ErrorProfile::FnHeavy => "fn_heavy",
            ErrorProfile::Mixed => "mixed",
        };
        image.set_item("error_profile", profile)?;
        img_summary.set_item(id_of(id), image)?;
    }

    let label_errors = PyList::empty(py);
    for found in &found.label_errors {
        let error = PyDict::new(py);
        error.set_item("image_id", id_of(found.image_id))?;
        error.set_item("dt_id", id_of(found.dt_id))?;
        error.set_item("dt_score", found.dt_score)?;
        error.set_item("dt_category", name(found.dt_category_id))?;
        error.set_item("dt_category_id", id_of(found.dt_category_id))?;
        // `None`, all three, for a missing annotation.
        error.set_item("gt_id", found.gt_id.map(id_of))?;
        error.set_item("gt_category", found.gt_category_id.map(&name))?;
        error.set_item("gt_category_id", found.gt_category_id.map(id_of))?;
        error.set_item("iou", found.iou)?;
        let kind = match found.error_type {
            LabelErrorType::WrongLabel => "wrong_label",
            LabelErrorType::MissingAnnotation => "missing_annotation",
        };
        error.set_item("type", kind)?;
        label_errors.append(error)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("dt_status", map_to_dict(py, dt_status)?)?;
    dict.set_item("gt_status", map_to_dict(py, gt_status)?)?;
    let matches = |of: &std::collections::HashMap<u64, u64>| {
        map_to_dict(py, of.iter().map(|(&id, &other)| (id_of(id), id_of(other))))
    };
    dict.set_item("dt_match", matches(&index.dt_match)?)?;
    dict.set_item("gt_match", matches(&index.gt_match)?)?;
    dict.set_item("img_summary", img_summary)?;
    dict.set_item("label_errors", label_errors)?;
    dict.set_item("iou_thr", found.iou_thr)?;
    dict.set_item("score_thr", score_thr)?;
    Ok(dict)
}

/// What a comparison gives for a metric one side did not compute.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Missing {
    /// `COCOeval`'s: `-1.0` for the metric, and `0.0` for its delta.
    Sentinel,
    /// The native API's: `None` for both, and for the delta's interval.
    None,
}

pub(crate) fn comparison<'py>(
    py: Python<'py>,
    result: &ComparisonResult,
    missing: Missing,
    names: &IdNames,
) -> PyResult<Bound<'py, PyDict>> {
    let value = |v: f64| match missing {
        Missing::Sentinel => Some(v),
        Missing::None => computed(v),
    };
    let both = |a: f64, b: f64| value(a).is_some() && value(b).is_some();
    let compared = |key: &String| both(result.metrics_a[key], result.metrics_b[key]);
    let side = |metrics: &std::collections::BTreeMap<String, f64>| {
        map_to_dict(py, metrics.iter().map(|(key, &v)| (key.clone(), value(v))))
    };
    let deltas = (result.deltas.iter()).map(|(key, &delta)| (key, compared(key).then_some(delta)));

    let ci = (result.ci.as_ref())
        .map(|intervals| {
            let dict = PyDict::new(py);
            for (key, interval) in intervals {
                if !compared(key) {
                    dict.set_item(key, py.None())?;
                    continue;
                }
                let row = PyDict::new(py);
                row.set_item("lower", interval.lower)?;
                row.set_item("upper", interval.upper)?;
                row.set_item("confidence", interval.confidence)?;
                row.set_item("prob_positive", interval.prob_positive)?;
                row.set_item("std_err", interval.std_err)?;
                dict.set_item(key, row)?;
            }
            PyResult::Ok(dict)
        })
        .transpose()?;

    let per_category = PyList::empty(py);
    for category in &result.per_category {
        let row = PyDict::new(py);
        row.set_item("cat_id", id_py(names, category.cat_id))?;
        row.set_item("cat_name", &category.cat_name)?;
        row.set_item("ap_a", value(category.ap_a))?;
        row.set_item("ap_b", value(category.ap_b))?;
        let delta = both(category.ap_a, category.ap_b).then_some(category.delta);
        row.set_item("delta", delta)?;
        per_category.append(row)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("metric_keys", &result.metric_keys)?;
    dict.set_item("metrics_a", side(&result.metrics_a)?)?;
    dict.set_item("metrics_b", side(&result.metrics_b)?)?;
    dict.set_item("deltas", map_to_dict(py, deltas)?)?;
    dict.set_item("ci", ci)?;
    dict.set_item("per_category", per_category)?;
    dict.set_item("n_bootstrap", result.n_bootstrap)?;
    dict.set_item("num_images", result.num_images)?;
    Ok(dict)
}
