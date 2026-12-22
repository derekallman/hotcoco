//! The format converters, as `COCO` and `Dataset` both offer them.
//!
//! A `read_*` function gives the records of a source in another format; a
//! `write_*` function writes records out and gives the counts its method
//! returns. The conversions are core's (`hotcoco::convert`), so the two classes
//! cannot disagree about a format.

use std::collections::HashMap;
use std::path::Path;

use hotcoco_core::Error;
use hotcoco_core::convert::{self, ConvertError};
use hotcoco_core::data::{self, Classes};
use hotcoco_core::types::Dataset;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{ConversionWarning, to_pyerr, warn};

fn convert_err(e: ConvertError) -> PyErr {
    to_pyerr(e.into())
}

/// `(width, height)` by file stem, from the headers of the images in `dir`,
/// or none known without one.
fn image_dims(dir: Option<&Path>) -> Result<HashMap<String, (u32, u32)>, ConvertError> {
    dir.map_or_else(|| Ok(HashMap::new()), convert::read_image_dims)
}

/// What a `to_*` method returns: how many of each thing were written or
/// skipped.
fn counts<'py>(py: Python<'py>, counts: &[(&str, usize)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, n) in counts {
        dict.set_item(name, n)?;
    }
    Ok(dict)
}

pub(crate) fn read_yolo(
    py: Python<'_>,
    dir: &Path,
    images_dir: Option<&Path>,
) -> PyResult<Dataset> {
    py.detach(|| convert::yolo_to_coco(dir, &image_dims(images_dir)?))
        .map_err(convert_err)
}

pub(crate) fn read_voc(py: Python<'_>, dir: &Path) -> PyResult<Dataset> {
    py.detach(|| convert::voc_to_coco(dir)).map_err(convert_err)
}

/// Warns when shapes were skipped, so a partial import is not silent.
pub(crate) fn read_cvat(py: Python<'_>, path: &Path) -> PyResult<Dataset> {
    let (dataset, stats) = py
        .detach(|| convert::cvat_to_coco(path))
        .map_err(convert_err)?;
    if stats.skipped_unsupported > 0 || stats.skipped_degenerate > 0 {
        warn::<ConversionWarning>(
            py,
            &format!(
                "CVAT import of {} skipped {} unsupported shape(s) \
                 and {} degenerate polygon(s)",
                path.display(),
                stats.skipped_unsupported,
                stats.skipped_degenerate
            ),
        )?;
    }
    Ok(dataset)
}

pub(crate) fn read_dota(
    py: Python<'_>,
    dir: &Path,
    images_dir: Option<&Path>,
    names: Option<Vec<String>>,
) -> PyResult<Dataset> {
    py.detach(|| convert::dota_to_coco(dir, names, &image_dims(images_dir)?))
        .map_err(convert_err)
}

/// `classes` with the parents of the hierarchy file at `path`, whose labels
/// `class_descriptions` turns into names.
pub(crate) fn with_oid_hierarchy(
    py: Python<'_>,
    classes: &Classes,
    path: &Path,
    class_descriptions: Option<&Path>,
) -> PyResult<Classes> {
    py.detach(|| {
        let names = class_descriptions
            .map(convert::read_class_descriptions)
            .transpose()?
            .unwrap_or_default();
        let json = std::fs::read_to_string(path)
            .map_err(|e| Error::io(e, format_args!("cannot read {}", path.display())))?;
        classes.with_oid_hierarchy(&json, &names)
    })
    .map_err(to_pyerr)
}

pub(crate) fn read_oid(
    py: Python<'_>,
    csv: &Path,
    class_descriptions: Option<&Path>,
    images_dir: Option<&Path>,
) -> PyResult<Dataset> {
    py.detach(|| convert::oid_to_coco(csv, class_descriptions, &image_dims(images_dir)?))
        .map_err(convert_err)
}

/// As [`read_oid`], under the ids the file has.
pub(crate) fn read_oid_dataset(
    py: Python<'_>,
    csv: &Path,
    class_descriptions: Option<&Path>,
    images_dir: Option<&Path>,
) -> PyResult<data::Dataset> {
    py.detach(|| convert::oid_to_dataset(csv, class_descriptions, &image_dims(images_dir)?))
        .map_err(to_pyerr)
}

pub(crate) fn read_oid_predictions(
    py: Python<'_>,
    csv: &Path,
    images_dir: Option<&Path>,
) -> PyResult<data::Predictions> {
    py.detach(|| convert::oid_to_predictions(csv, &image_dims(images_dir)?))
        .map_err(to_pyerr)
}

pub(crate) fn read_mot_dataset(py: Python<'_>, folder: &Path) -> PyResult<data::Dataset> {
    py.detach(|| convert::mot_to_dataset(folder))
        .map_err(to_pyerr)
}

pub(crate) fn read_mot_predictions(py: Python<'_>, folder: &Path) -> PyResult<data::Predictions> {
    py.detach(|| convert::mot_to_predictions(folder))
        .map_err(to_pyerr)
}

pub(crate) fn write_yolo<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    dir: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::coco_to_yolo(dataset, dir))
        .map_err(convert_err)?;
    counts(
        py,
        &[
            ("images", stats.images),
            ("annotations", stats.annotations),
            ("skipped_crowd", stats.skipped_crowd),
            ("skipped_no_bbox", stats.skipped_no_bbox),
        ],
    )
}

pub(crate) fn write_voc<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    dir: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::coco_to_voc(dataset, dir))
        .map_err(convert_err)?;
    counts(
        py,
        &[
            ("images", stats.images),
            ("annotations", stats.annotations),
            ("crowd_as_difficult", stats.crowd_as_difficult),
            ("skipped_no_bbox", stats.skipped_no_bbox),
        ],
    )
}

pub(crate) fn write_cvat<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    path: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::coco_to_cvat(dataset, path))
        .map_err(convert_err)?;
    counts(
        py,
        &[
            ("images", stats.images),
            ("boxes", stats.boxes),
            ("polygons", stats.polygons),
            ("skipped_no_geometry", stats.skipped_no_geometry),
            ("skipped_degenerate", stats.skipped_degenerate),
        ],
    )
}

pub(crate) fn write_dota<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    dir: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::coco_to_dota(dataset, dir))
        .map_err(convert_err)?;
    counts(
        py,
        &[
            ("images", stats.images),
            ("annotations", stats.annotations),
            ("skipped_no_obb", stats.skipped_no_obb),
        ],
    )
}

pub(crate) fn write_oid<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    csv: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::coco_to_oid(dataset, csv))
        .map_err(convert_err)?;
    oid_counts(py, &stats)
}

/// As [`write_oid`], with the ids that are text as they are.
pub(crate) fn write_oid_dataset<'py>(
    py: Python<'py>,
    dataset: &data::Dataset,
    csv: &Path,
) -> PyResult<Bound<'py, PyDict>> {
    let stats = py
        .detach(|| convert::dataset_to_oid(dataset, csv))
        .map_err(to_pyerr)?;
    oid_counts(py, &stats)
}

fn oid_counts<'py>(py: Python<'py>, stats: &convert::OidStats) -> PyResult<Bound<'py, PyDict>> {
    counts(
        py,
        &[
            ("images", stats.images),
            ("annotations", stats.annotations),
            ("group_of", stats.group_of),
            ("skipped_no_bbox", stats.skipped_no_bbox),
        ],
    )
}
