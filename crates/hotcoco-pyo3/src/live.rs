//! The `COCO` wrapper's data and the dict `dataset` hands out, kept in step.
//!
//! pycocotools code edits `coco.dataset` in place — appends an annotation,
//! changes a field, assigns a whole dict — and expects the next call to see it.
//! The dict is plain Python, so nothing observes the edit. Instead the wrapper
//! remembers whether Python has had the dict since the data was last built
//! from it, and reads the dict back before any method reads the data. The data
//! is private to this module and [`LiveDataset::get`] is its one reader, so a
//! binding method cannot skip the read-back and compile; `tests/test_live_dataset.py`
//! calls every public method after an edit to prove it.
//!
//! A results set `load_res` built from an array of boxes starts as the
//! [`DetectionColumns`] it stands for, and the data is built from them the
//! first time anything reads it — see [`LiveDataset::columns`]. Until then a
//! box `COCOeval` reads the columns themselves
//! ([`LiveDataset::pending_columns`]), which at a detector's validation scale
//! is most of the cost of evaluating it.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping};

use hotcoco_core::DetectionColumns;
use hotcoco_core::data::RecordKeys;

use crate::convert::{annotation_to_py, category_to_py, image_to_py, py_to_dataset};
use crate::{DatasetWarning, warn};

pub(crate) struct LiveDataset {
    /// The data, read through [`ready`](Self::ready), which builds it.
    data: Data,
    /// The dict `dataset` hands out — the same object on every access, as
    /// pycocotools' is, and the one assigned to `dataset` if one was. `None`
    /// until the first access.
    dict: Option<Py<PyDict>>,
    /// Whether `dict` has been handed to Python since the data was last built
    /// from it, and so may carry an edit the data has not seen.
    handed_out: bool,
    /// `anns`, `imgs`, `cats`, `imgToAnns`, and `catToImgs`, each kept from
    /// its first read until the data next changes — see
    /// [`index_map`](Self::index_map).
    index_maps: [Option<Py<PyAny>>; 5],
}

/// A wrapper's data: built, or still the columns `load_res` kept for an
/// array of boxes. The columns are dropped once the data is built from them:
/// the data can be edited, and the columns cannot.
enum Data {
    Built(Arc<hotcoco_core::COCO>),
    Columns(Arc<DetectionColumns>),
}

/// Which of pycocotools' index maps; the slot in `index_maps`.
#[derive(Clone, Copy)]
pub(crate) enum IndexMap {
    /// `anns`: annotation id to its dict.
    Anns,
    /// `imgs`: image id to its dict.
    Imgs,
    /// `cats`: category id to its dict.
    Cats,
    /// `imgToAnns`: image id to its annotation dicts.
    ImageToAnns,
    /// `catToImgs`: category id to the image id of each of its annotations.
    CategoryToImages,
}

impl IndexMap {
    /// Whether the map reads annotations. `imgs` and `cats` do not, so a
    /// results set still held as the columns `load_res` kept builds no
    /// records for them.
    fn reads_annotations(self) -> bool {
        !matches!(self, IndexMap::Imgs | IndexMap::Cats)
    }
}

impl LiveDataset {
    pub(crate) fn new(inner: impl Into<Arc<hotcoco_core::COCO>>) -> Self {
        Self {
            data: Data::Built(inner.into()),
            dict: None,
            handed_out: false,
            index_maps: Default::default(),
        }
    }

    /// A results set held as the columns `load_res` kept for an array of
    /// boxes, its data built on the first read. `load_res` has emitted the
    /// load warnings already, and the data built from the columns carries the
    /// same ones, so none is emitted again.
    pub(crate) fn columns(columns: Arc<DetectionColumns>) -> Self {
        Self {
            data: Data::Columns(columns),
            dict: None,
            handed_out: false,
            index_maps: Default::default(),
        }
    }

    /// A dataset with this one's images, categories, and load warnings, for a
    /// read of those alone: the data, or, while it is still the columns
    /// `load_res` kept, the ground truth they were loaded against — whose
    /// images and categories `load_res` copies — so nothing is built for the
    /// read. RF-DETR's adapter reads `len(coco_preds.imgs)` before every
    /// evaluation.
    pub(crate) fn images_and_categories(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Arc<hotcoco_core::COCO>> {
        match self.pending_columns() {
            Some(columns) => Ok(Arc::clone(columns.ground_truth())),
            None => self.get(py),
        }
    }

    /// The load warnings, without building the data from the columns.
    pub(crate) fn load_warnings(&mut self, py: Python<'_>) -> PyResult<Vec<String>> {
        match self.pending_columns() {
            Some(columns) => Ok(columns.load_warnings().to_vec()),
            None => Ok(self.get(py)?.load_warnings().to_vec()),
        }
    }

    /// The columns while they are the results set — the one reader of them
    /// outside [`ready`](Self::ready). Handing the dict out builds the data
    /// from them, but assigning one (`coco.dataset = d`) does not: the dict is
    /// the dataset from then on, read back on the next `get`, and the columns
    /// describe what it replaced.
    pub(crate) fn pending_columns(&self) -> Option<&Arc<DetectionColumns>> {
        match &self.data {
            Data::Columns(columns) if self.dict.is_none() => Some(columns),
            _ => None,
        }
    }

    /// The data, built from the columns on the first call — the `COCO` they
    /// keep, so an evaluator over the same columns builds none of its own.
    fn ready(&mut self) -> &mut Arc<hotcoco_core::COCO> {
        if let Data::Columns(columns) = &self.data {
            self.data = Data::Built(Arc::clone(columns.coco()));
        }
        match &mut self.data {
            Data::Built(inner) => inner,
            Data::Columns(_) => unreachable!("built just above"),
        }
    }

    /// The data, with an edit to the dict read back first.
    ///
    /// A bad edit raises here as a `ValueError` naming the record and field,
    /// and the dict stays pending, so the next call reads the repaired dict.
    pub(crate) fn get(&mut self, py: Python<'_>) -> PyResult<Arc<hotcoco_core::COCO>> {
        self.sync(py)?;
        Ok(Arc::clone(self.ready()))
    }

    /// One of the index maps, with an edit to the dict read back first: built
    /// by `build` on the first read and the same object on every read after,
    /// as pycocotools' attribute is, until the data changes. Framework loaders
    /// read `coco.imgToAnns[img_id]` once per image, and a map built on every
    /// read made that loop quadratic (139 ms a read on val2017; 86 ms for
    /// `coco.anns[ann_id]`).
    ///
    /// The maps hold copies of the records, not the dict's own objects: an
    /// edit through one is not read back. Handing out the dict's objects would
    /// mean a read-back after every read, the cost these maps exist to avoid.
    ///
    /// Every path that replaces or edits the data drops every map: `sync`,
    /// `edit`, and `reindex`.
    pub(crate) fn index_map(
        &mut self,
        py: Python<'_>,
        which: IndexMap,
        build: impl FnOnce(&hotcoco_core::COCO) -> PyResult<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Some(map) = &self.index_maps[which as usize] {
            return Ok(map.clone_ref(py));
        }
        let map = if which.reads_annotations() {
            build(self.ready())?
        } else {
            let data = self.images_and_categories(py)?;
            build(&data)?
        };
        self.index_maps[which as usize] = Some(map.clone_ref(py));
        Ok(map)
    }

    /// A Rust-side edit of the data. The dict is read back first, so an edit
    /// made to it is kept, and the annotations `edit` returns the ids of are
    /// written over their dicts afterwards, so a dict the caller holds stays
    /// the dataset. Every Rust-side mutation goes through here for that reason.
    pub(crate) fn edit(
        &mut self,
        py: Python<'_>,
        edit: impl FnOnce(&mut Arc<hotcoco_core::COCO>) -> PyResult<Vec<u64>>,
    ) -> PyResult<()> {
        self.sync(py)?;
        self.index_maps = Default::default();
        let ids = edit(self.ready())?;
        self.mirror(py, &ids)
    }

    /// The dict: built once from the data, then the same object every time.
    /// Handing it out marks it as possibly edited. No read-back here: a dict
    /// already out is the truth, edited or not, so a loop that touches
    /// `coco.dataset` on every step parses nothing.
    pub(crate) fn dict(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = match &self.dict {
            Some(dict) => dict.clone_ref(py),
            None => {
                let dict = dataset_to_py(py, &self.ready().dataset)?;
                self.dict = Some(dict.clone_ref(py));
                dict
            }
        };
        self.handed_out = true;
        Ok(dict)
    }

    /// `coco.dataset = d`: `d` becomes the dict, unparsed. The caller still
    /// holds `d` and may edit it before the next call, as pycocotools'
    /// `coco.dataset = d; ...; coco.createIndex()` flow does, so the next call
    /// parses it once, assignment and edits alike.
    pub(crate) fn assign(&mut self, dict: &Bound<'_, PyDict>) {
        self.dict = Some(dict.clone().unbind());
        self.handed_out = true;
    }

    /// `createIndex()`: read the dict back now, handed out since the last
    /// read or not — the way to see an edit made through a reference kept
    /// from before the last call.
    pub(crate) fn reindex(&mut self, py: Python<'_>) -> PyResult<()> {
        self.handed_out = self.dict.is_some();
        self.index_maps = Default::default();
        self.sync(py)
    }

    /// Rebuild the data from the dict if Python has had it since the last
    /// build. The rest of the `COCO` — the loader's warnings, the LVIS cap
    /// marker — carries over, and only a warning the edit introduced is
    /// emitted.
    fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some(dict) = self.dict.as_ref().filter(|_| self.handed_out) else {
            return Ok(());
        };
        let dataset = py_to_dataset(dict.bind(py))?;
        // A dict assigned over the columns replaces them unbuilt.
        let (rebuilt, kept) = match &self.data {
            Data::Built(inner) => (inner.reindexed(dataset), inner.load_warnings().len()),
            Data::Columns(columns) => (columns.reindexed(dataset), columns.load_warnings().len()),
        };
        for w in &rebuilt.load_warnings()[kept..] {
            warn::<DatasetWarning>(py, w)?;
        }
        self.data = Data::Built(Arc::new(rebuilt));
        self.handed_out = false;
        self.index_maps = Default::default();
        Ok(())
    }

    /// Write the annotations with `ids` over their dicts, in place, so a
    /// reference the caller holds to one stays current.
    ///
    /// The dict becomes the record, key for key: a field the edit cleared
    /// leaves the dict too, or the next read-back would parse it back in.
    /// Each dict is found by its `id`, at the record's own position when the
    /// list is still in the data's order. A list reordered or shortened through
    /// a reference kept from before the last call is not: `sync` does not see
    /// that edit, the position then names another annotation's dict, and an
    /// annotation no longer listed has no dict to write.
    fn mirror(&self, py: Python<'_>, ids: &[u64]) -> PyResult<()> {
        // `edit` built the data before it called this.
        let (Some(dict), Data::Built(inner)) = (&self.dict, &self.data) else {
            return Ok(());
        };
        let Some(anns) = dict.bind(py).get_item(pyo3::intern!(py, "annotations"))? else {
            return Ok(());
        };
        let Ok(anns) = anns.cast::<PyList>() else {
            return Ok(());
        };
        fn holds<'py>(item: &Bound<'py, PyAny>, id: u64) -> Option<Bound<'py, PyDict>> {
            let item = item.cast::<PyDict>().ok()?;
            let found = item.get_item("id").ok()??.extract::<u64>().ok()?;
            (found == id).then(|| item.clone())
        }
        for &id in ids {
            let Some(i) = inner.ann_position(id) else {
                continue;
            };
            let in_place = anns.get_item(i).ok().and_then(|item| holds(&item, id));
            let Some(target) = in_place.or_else(|| anns.iter().find_map(|item| holds(&item, id)))
            else {
                continue;
            };
            let record = annotation_to_py(py, &inner.dataset.annotations[i])?;
            target.clear();
            target.update(record.bind(py).cast::<PyMapping>()?)?;
        }
        Ok(())
    }
}

/// The dataset as the dict `COCO.dataset` returns: `images`, `annotations`,
/// and `categories`, each a list of plain dicts.
pub(crate) fn dataset_to_py(py: Python<'_>, ds: &hotcoco_core::Dataset) -> PyResult<Py<PyDict>> {
    dataset_dict(py, ds, image_to_py, category_to_py)
}

/// The dataset as the records it holds, key for key what `save` writes: an
/// image or category read without a key has none. What the native
/// `Dataset.to_dict` returns.
pub(crate) fn dataset_records_to_py(
    py: Python<'_>,
    dataset: &hotcoco_core::data::Dataset,
) -> PyResult<Py<PyDict>> {
    let names = dataset.id_names();
    let images = dataset
        .images()
        .iter()
        .map(|i| crate::convert::image_record_to_py(py, i, names))
        .collect::<PyResult<Vec<_>>>()?;
    let dict = records_dict(
        py,
        &dataset.to_records(),
        images,
        |py, a| {
            let labeled = dataset.annotations().has_labels();
            crate::convert::record_to_py(py, a, RecordKeys::ALL, labeled, names)
        },
        |py, c| crate::convert::category_record_to_py(py, c, names),
    )?;
    if let Some(info) = dataset.info_record() {
        dict.set_item("info", crate::convert::json_to_py(py, &info)?)?;
    }
    let licenses = dataset.license_records();
    if !licenses.is_empty() {
        let licenses = serde_json::Value::Array(licenses);
        dict.set_item("licenses", crate::convert::json_to_py(py, &licenses)?)?;
    }
    let videos = dataset.video_records();
    if !videos.is_empty() {
        let videos = (videos.iter()).map(|video| crate::convert::extra_to_py(py, video));
        dict.set_item("videos", videos.collect::<PyResult<Vec<_>>>()?)?;
    }
    Ok(dict.unbind())
}

fn dataset_dict(
    py: Python<'_>,
    ds: &hotcoco_core::Dataset,
    image: impl Fn(Python<'_>, &hotcoco_core::Image) -> PyResult<Py<PyAny>>,
    category: impl Fn(Python<'_>, &hotcoco_core::Category) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let images = ds
        .images
        .iter()
        .map(|i| image(py, i))
        .collect::<PyResult<Vec<_>>>()?;
    let dict = records_dict(py, ds, images, annotation_to_py, category)?;
    // As pycocotools' dict has them when the file does. Left out when the
    // dataset has none, so a dataset built from records stays three keys.
    if let Some(info) = &ds.info {
        dict.set_item("info", crate::convert::block_to_py(py, info)?)?;
    }
    if !ds.licenses.is_empty() {
        dict.set_item("licenses", crate::convert::block_to_py(py, &ds.licenses)?)?;
    }
    Ok(dict.unbind())
}

/// The three record lists of a dataset as a dict: `images` as given, one
/// dict per image of `ds`, and the annotations and categories of `ds`.
fn records_dict<'py>(
    py: Python<'py>,
    ds: &hotcoco_core::Dataset,
    images: Vec<Py<PyAny>>,
    annotation: impl Fn(Python<'_>, &hotcoco_core::Annotation) -> PyResult<Py<PyAny>>,
    category: impl Fn(Python<'_>, &hotcoco_core::Category) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let images = PyList::new(py, images)?;
    let annotations = PyList::new(
        py,
        ds.annotations
            .iter()
            .map(|a| annotation(py, a))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    let categories = PyList::new(
        py,
        ds.categories
            .iter()
            .map(|c| category(py, c))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    dict.set_item("images", images)?;
    dict.set_item("annotations", annotations)?;
    dict.set_item("categories", categories)?;
    Ok(dict)
}
