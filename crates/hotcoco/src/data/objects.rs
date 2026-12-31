//! The objects of a dataset or of a model's output, as equal-length columns.
//!
//! [`Annotations`] are labeled objects and [`Predictions`] are a model's
//! objects. They are separate types with the same columns: row `i` of every
//! column describes object `i`. Either one works at any scope, a whole
//! dataset or run, or the rows of one image, and carries `image_ids` as an
//! ordinary column.
//!
//! Both are immutable. Every operation returns a new value.
//!
//! # Columns
//!
//! | Column | Rows |
//! |---|---|
//! | `labels`, `crowd` | Always present. |
//! | `image_ids`, `ids`, `scores` | Present for every row, or absent. |
//! | boxes, masks, areas, keypoints, `num_keypoints`, oriented boxes, `group_of` | Absent, or present with some rows marked missing. |
//!
//! A COCO file can leave a field off some records only, so an optional column
//! is read through a [`Column`], which says which rows have no value.
//!
//! # A mask that cannot be read
//!
//! A file loads even when a record's segmentation fails the check
//! [`Masks`] makes: runs that do not decode or that sum past the mask's size,
//! or a polygon or box holding NaN or infinity. The row is kept and its
//! record keeps the segmentation as the file held it. In the mask column the
//! row has no mask, as a record without a segmentation has none, and
//! `mask_unreadable` says which rows those are. Loading a [`Dataset`] or
//! [`Predictions`] adds one load warning that counts them and names the
//! first.
//!
//! [`Dataset`]: super::dataset::Dataset
//!
//! # Records
//!
//! [`types::Annotation`](crate::types::Annotation) records are the file
//! format. `from_records` followed by `to_records` gives back the records it
//! was given: the same order, the same fields present or absent on each row,
//! the same unknown keys, and each segmentation in the form it had.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::masks::{FileMasks, Masks};
use super::store::{ColumnData, ColumnEntry, ColumnTable, cols};
use crate::coco::{DetectionSource, NAN_SCORE_WHY, nan_score_error};
use crate::error::{Error, Result};
use crate::mask::MaskView;
use crate::params::IouType;
use crate::predictions::{self as engine, BoxDetections, BoxFormat};
use crate::primitives::greedy::descending_score_key;
use crate::primitives::sim::{ForkSafe, worth_parallel};
use crate::table::{BoxColumn, FlagFields, GtFlags};
use crate::types::{Annotation, Extra, Segmentation};

/// Which of the fields every [`Annotation`] record holds a written record
/// carries.
///
/// A record always has an `id`, an `image_id`, and an `iscrowd`, and the
/// rows it came from may not: predictions made from arrays have no ids, and
/// a results file does not write `iscrowd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordKeys {
    /// Write `id`.
    pub id: bool,
    /// Write `image_id`.
    pub image_id: bool,
    /// Write an `iscrowd` that is false. One that is true is always written.
    pub false_iscrowd: bool,
}

impl RecordKeys {
    /// Every field: what an annotation of a dataset is written with.
    pub const ALL: RecordKeys = RecordKeys {
        id: true,
        image_id: true,
        false_iscrowd: true,
    };

    /// Whether `record` is written with its `iscrowd`.
    pub fn iscrowd(&self, record: &Annotation) -> bool {
        self.false_iscrowd || record.iscrowd
    }
}

/// An [`Annotation`] record written with the fields `keys` names: what the
/// record's own `Serialize` writes under [`RecordKeys::ALL`].
#[derive(Debug, Clone, Copy)]
pub(super) struct WrittenRecord<'a> {
    pub(super) record: &'a Annotation,
    pub(super) keys: RecordKeys,
}

impl Serialize for WrittenRecord<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let keys = self.keys;
        self.record
            .serialize_keys(keys.id, keys.image_id, keys.false_iscrowd, serializer)
    }
}

/// A borrowed view of one optional column: a value per row, and which rows
/// have none.
#[derive(Debug)]
pub struct Column<'a, T> {
    values: &'a [T],
    missing: Option<&'a [bool]>,
}

impl<T> Clone for Column<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Column<'_, T> {}

impl<'a, T> Column<'a, T> {
    /// One value per row. A row marked missing holds a default value.
    pub fn values(&self) -> &'a [T] {
        self.values
    }

    /// Which rows have no value, or `None` when every row has one.
    pub fn missing(&self) -> Option<&'a [bool]> {
        self.missing
    }

    /// Whether row `i` has no value. A row past the end has none.
    pub fn is_missing(&self, i: usize) -> bool {
        i >= self.values.len()
            || self
                .missing
                .is_some_and(|m| m.get(i).copied().unwrap_or(true))
    }

    /// The value of row `i`, or `None` when the row has none.
    pub fn get(&self, i: usize) -> Option<&'a T> {
        if self.is_missing(i) {
            None
        } else {
            self.values.get(i)
        }
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Builds a [`ColumnEntry`] from one `Option` per row, allocating nothing until
/// the first row that has a value.
struct Fill<T> {
    n: usize,
    /// How many rows there will be, reserved when the first value arrives.
    rows: usize,
    values: Vec<T>,
    missing: Vec<bool>,
}

impl<T: Clone + Default> Fill<T> {
    /// A builder of a column of `rows` rows.
    fn new(rows: usize) -> Self {
        Fill {
            n: 0,
            rows,
            values: Vec::new(),
            missing: Vec::new(),
        }
    }

    fn push(&mut self, value: Option<T>) {
        match value {
            Some(value) => {
                if self.values.is_empty() {
                    // The first value: every earlier row had none.
                    self.values.reserve_exact(self.rows);
                    if self.n > 0 {
                        self.values.resize(self.n, T::default());
                        self.missing.reserve_exact(self.rows);
                        self.missing.resize(self.n, true);
                    }
                }
                self.values.push(value);
                if !self.missing.is_empty() {
                    self.missing.push(false);
                }
            }
            None => {
                if !self.values.is_empty() {
                    if self.missing.is_empty() {
                        self.missing.reserve_exact(self.rows);
                        self.missing.resize(self.n, false);
                    }
                    self.values.push(T::default());
                    self.missing.push(true);
                }
            }
        }
        self.n += 1;
    }

    /// Inserts the finished column into `table` under `name`, or does nothing
    /// when no row had a value.
    fn finish_into(
        self,
        table: &mut ColumnTable,
        name: &'static str,
        wrap: impl FnOnce(Vec<T>) -> ColumnData,
    ) {
        if self.values.is_empty() {
            return;
        }
        let missing = (!self.missing.is_empty()).then_some(self.missing);
        let _ = table.insert(name, ColumnEntry::sparse(wrap(self.values), missing));
    }
}

/// Whether two optional entries of `rows` rows hold the same values: a row
/// with no value equals only a row with none, so a column that is absent
/// equals one whose every row is missing.
fn same_entry(a: Option<&ColumnEntry>, b: Option<&ColumnEntry>, rows: usize) -> bool {
    fn is_miss(entry: &ColumnEntry, i: usize) -> bool {
        entry.missing.as_ref().is_some_and(|m| m[i])
    }
    match (a, b) {
        (None, None) => true,
        (Some(only), None) | (None, Some(only)) => (0..rows).all(|i| is_miss(only, i)),
        (Some(a), Some(b)) => {
            if (0..rows).any(|i| is_miss(a, i) != is_miss(b, i)) {
                return false;
            }
            match (&a.data, &b.data) {
                (ColumnData::U64(va), ColumnData::U64(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::U32(va), ColumnData::U32(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::I64(va), ColumnData::I64(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::F64(va), ColumnData::F64(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::Bool(va), ColumnData::Bool(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::Boxes(va), ColumnData::Boxes(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::Obbs(va), ColumnData::Obbs(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::VecF64(va), ColumnData::VecF64(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                (ColumnData::Masks(ma), ColumnData::Masks(mb)) => ma == mb,
                (ColumnData::Strings(va), ColumnData::Strings(vb)) => {
                    (0..rows).all(|i| is_miss(a, i) || va[i] == vb[i])
                }
                _ => false,
            }
        }
    }
}

/// `values` at `rows`, which the caller has checked are in range.
fn take<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&i| values[i].clone()).collect()
}

/// The missing flags of parts laid end to end, each given as its flags and
/// its length. `None` when no part has a missing row.
fn join_missing(parts: &[(Option<&[bool]>, usize)]) -> Option<Vec<bool>> {
    if parts.iter().all(|(m, _)| m.is_none()) {
        return None;
    }
    let mut out = Vec::with_capacity(parts.iter().map(|&(_, n)| n).sum());
    for &(missing, n) in parts {
        match missing {
            Some(m) => out.extend_from_slice(m),
            None => out.resize(out.len() + n, false),
        }
    }
    Some(out)
}

/// What stands in the batch for a row with no mask: no polygons, on a 0×0
/// canvas.
fn placeholder() -> (Segmentation, u32, u32) {
    (Segmentation::Polygon(Vec::new()), 0, 0)
}

/// The entries of `tagged`, a `(row, value)` list, at `rows`: each with the
/// position it has among them.
fn take_tagged<T: Clone>(tagged: &[(usize, T)], rows: &[usize]) -> Vec<(usize, T)> {
    if tagged.is_empty() {
        return Vec::new();
    }
    let by_row: FxHashMap<usize, &T> = tagged.iter().map(|(r, v)| (*r, v)).collect();
    rows.iter()
        .enumerate()
        .filter_map(|(at, row)| by_row.get(row).map(|v| (at, (*v).clone())))
        .collect()
}

/// The columns [`Annotations`] and [`Predictions`] share, backed by [`ColumnTable`].
#[derive(Debug, Clone)]
struct Columns {
    table: Arc<ColumnTable>,
    /// `(row, segmentation)` in row order, for each row whose record held an
    /// uncompressed RLE, runs that stop short of the canvas, a `counts`
    /// string that is not the one the encoder writes for the canonical runs,
    /// or a segmentation that could not be read. [`Masks`] hands the first
    /// three back as a canonical, compressed RLE and has no mask for the
    /// last; the record keeps its own.
    mask_originals: Vec<(usize, Segmentation)>,
    /// `(row, why)` in row order, for each row of `mask_unreadable`: what the
    /// check [`Masks`] makes said of its segmentation.
    mask_reasons: Vec<(usize, String)>,
    /// `None` when no row has an unknown key.
    extra: Option<Vec<Extra>>,
}

impl Default for Columns {
    fn default() -> Self {
        let mut table = ColumnTable::new(0);
        let _ = table.insert_full(cols::CATEGORY_ID, ColumnData::U64(Vec::new()));
        let _ = table.insert_full(cols::ISCROWD, ColumnData::Bool(Vec::new()));
        Columns {
            table: Arc::new(table),
            mask_originals: Vec::new(),
            mask_reasons: Vec::new(),
            extra: None,
        }
    }
}

/// The same objects: every column the same, row for row. A column neither
/// side has a value in is the same absent or empty, and a NaN equals
/// nothing, itself included.
impl PartialEq for Columns {
    fn eq(&self, other: &Self) -> bool {
        let rows = self.len();
        if rows != other.len() {
            return false;
        }
        // A row with no unknown key equals one in a column that has none.
        let extra = |i: usize| {
            let a = self.extra.as_ref().map(|rows| &rows[i]);
            let b = other.extra.as_ref().map(|rows| &rows[i]);
            match (a, b) {
                (Some(a), Some(b)) => a == b,
                (Some(only), None) | (None, Some(only)) => only.is_empty(),
                (None, None) => true,
            }
        };
        if self.table.contains(cols::IMAGE_ID) != other.table.contains(cols::IMAGE_ID) {
            return false;
        }
        if self.table.contains(cols::ID) != other.table.contains(cols::ID) {
            return false;
        }
        let masks_eq = match (
            self.table.masks_col(cols::MASK),
            other.table.masks_col(cols::MASK),
        ) {
            (Some((ma, miss_a)), Some((mb, miss_b))) => {
                let flag = |m: Option<&[bool]>, i: usize| m.is_some_and(|f| f[i]);
                ma.len() == mb.len()
                    && (0..ma.len()).all(|i| flag(miss_a, i) == flag(miss_b, i))
                    && ma == mb
            }
            (None, None) => true,
            (Some(_), None) => !self.any_segmentation(),
            (None, Some(_)) => !other.any_segmentation(),
        };
        if !masks_eq {
            return false;
        }
        for name in self.table.column_names() {
            if name == cols::MASK || name == cols::MASK_UNREADABLE {
                continue;
            }
            if !same_entry(self.table.entry(name), other.table.entry(name), rows) {
                return false;
            }
        }
        for name in other.table.column_names() {
            if name == cols::MASK || name == cols::MASK_UNREADABLE || self.table.contains(name) {
                continue;
            }
            if !same_entry(None, other.table.entry(name), rows) {
                return false;
            }
        }
        (0..rows).all(extra)
    }
}

/// `b`, an `[x, y, width, height]` box, laid out as `format` says.
fn from_xywh(format: BoxFormat, b: [f64; 4]) -> [f64; 4] {
    match format {
        BoxFormat::Xywh => b,
        BoxFormat::Xyxy => [b[0], b[1], b[0] + b[2], b[1] + b[3]],
        BoxFormat::Cxcywh => [b[0] + b[2] / 2.0, b[1] + b[3] / 2.0, b[2], b[3]],
    }
}

/// Which type a set of columns is being built for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Annotations,
    Predictions,
}

/// Maps `ColumnTable` keys to the user-facing plural names used in
/// error messages (`concat`, `check_json`).
fn display_col_name(name: &str) -> &str {
    match name {
        cols::SCORE => "scores",
        cols::BBOX => "boxes",
        cols::AREA => "areas",
        cols::KEYPOINTS => "keypoints",
        cols::NUM_KEYPOINTS => "num_keypoints",
        cols::OBB => "obbs",
        cols::GROUP_OF => "group_of",
        cols::MASK => "masks",
        cols::IMAGE_ID => "image_ids",
        cols::ID => "ids",
        other => other,
    }
}

/// Column names stored on `ColumnTable` that represent fields of `types::Annotation`
/// rather than open Seam 1 / tracking columns.
fn is_record_column(name: &str) -> bool {
    matches!(
        name,
        cols::CATEGORY_ID
            | cols::ISCROWD
            | cols::IMAGE_ID
            | cols::ID
            | cols::SCORE
            | cols::BBOX
            | cols::AREA
            | cols::KEYPOINTS
            | cols::NUM_KEYPOINTS
            | cols::OBB
            | cols::GROUP_OF
            | cols::MASK
            | cols::MASK_UNREADABLE
    )
}

impl Columns {
    fn len(&self) -> usize {
        self.table.len()
    }

    fn labels(&self) -> &[u64] {
        self.table.u64_col(cols::CATEGORY_ID).unwrap_or(&[])
    }

    fn crowd(&self) -> &[bool] {
        self.table.bool_col(cols::ISCROWD).unwrap_or(&[])
    }

    fn image_ids(&self) -> Option<&[u64]> {
        self.table.u64_col(cols::IMAGE_ID)
    }

    fn ids(&self) -> Option<&[u64]> {
        self.table.u64_col(cols::ID)
    }

    fn scores_entry(&self) -> Option<(&[f64], Option<&[bool]>)> {
        self.table.f64_entry(cols::SCORE)
    }

    fn boxes_entry(&self) -> Option<crate::data::store::SparseSlice<'_, [f64; 4]>> {
        self.table.boxes_col(cols::BBOX)
    }

    fn areas_entry(&self) -> Option<(&[f64], Option<&[bool]>)> {
        self.table.f64_entry(cols::AREA)
    }

    fn keypoints_entry(&self) -> Option<crate::data::store::SparseSlice<'_, Vec<f64>>> {
        self.table.vec_f64_col(cols::KEYPOINTS)
    }

    fn num_keypoints_entry(&self) -> Option<(&[u32], Option<&[bool]>)> {
        self.table.u32_entry(cols::NUM_KEYPOINTS)
    }

    fn obbs_entry(&self) -> Option<crate::data::store::SparseSlice<'_, [f64; 5]>> {
        self.table.obbs_col(cols::OBB)
    }

    fn group_of_entry(&self) -> Option<(&[bool], Option<&[bool]>)> {
        self.table.bool_entry(cols::GROUP_OF)
    }

    fn masks_entry(&self) -> Option<(&Masks, Option<&[bool]>)> {
        self.table.masks_col(cols::MASK)
    }

    fn entry_get<'a, T>(pair: Option<(&'a [T], Option<&'a [bool]>)>, i: usize) -> Option<&'a T> {
        let (values, missing) = pair?;
        if i >= values.len() || missing.is_some_and(|m| m.get(i).copied().unwrap_or(true)) {
            None
        } else {
            values.get(i)
        }
    }

    /// Whether row `row`'s record holds the batch's own mask: the row has a
    /// mask, and no segmentation was kept for it as it was given.
    fn holds_stored(&self, row: usize) -> bool {
        let Some((_, missing)) = self.masks_entry() else {
            return false;
        };
        let is_missing = missing.is_some_and(|m| m.get(row) == Some(&true));
        !is_missing
            && self
                .mask_originals
                .binary_search_by_key(&row, |(r, _)| *r)
                .is_err()
    }

    /// Whether row `row`'s record has a segmentation.
    fn has_segmentation_at(&self, row: usize) -> bool {
        let Some((masks, missing)) = self.masks_entry() else {
            return false;
        };
        let is_missing = missing.is_some_and(|m| m.get(row) == Some(&true));
        row < masks.len()
            && (!is_missing
                || self
                    .mask_originals
                    .binary_search_by_key(&row, |(r, _)| *r)
                    .is_ok())
    }

    /// Whether any row's record has a segmentation.
    fn any_segmentation(&self) -> bool {
        !self.mask_originals.is_empty()
            || self.masks_entry().is_some_and(|(masks, missing)| {
                missing.map_or(!masks.is_empty(), |m| m.contains(&false))
            })
    }

    /// Row `row`'s segmentation as its record held it, `None` for a row with
    /// no mask.
    fn segmentation(&self, row: usize) -> Option<Segmentation> {
        if let Ok(at) = self.mask_originals.binary_search_by_key(&row, |(r, _)| *r) {
            return Some(self.mask_originals[at].1.clone());
        }
        let (masks, missing) = self.masks_entry()?;
        if missing.and_then(|m| m.get(row)) == Some(&true) {
            return None;
        }
        masks.segmentation(row)
    }

    /// The columns of `records`. `size_of(row, record)` is the `(h, w)` a
    /// polygon or box segmentation is drawn on; an RLE carries its own.
    /// Without `keep_zero_ids`, records whose ids are all 0, as a results
    /// file's are, give no `ids` column.
    ///
    /// [`unreadable_note`](Self::unreadable_note) is the load warning about
    /// segmentations that could not be read, when there are any. `parsed`
    /// says the records were read from JSON, whose reader refuses a number
    /// that is not finite (see `read_file_mask`).
    fn from_records<R>(
        records: R,
        size_of: impl Fn(usize, &Annotation) -> (u32, u32),
        keep_zero_ids: bool,
        parsed: bool,
    ) -> Result<Self>
    where
        R: IntoIterator<Item = Annotation>,
        R::IntoIter: ExactSizeIterator,
    {
        let records = records.into_iter();
        let n = records.len();
        let mut labels = Vec::with_capacity(n);
        let mut crowd = Vec::with_capacity(n);
        let mut image_ids = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        let mut scores = Fill::new(n);
        let mut boxes = Fill::new(n);
        let mut areas = Fill::new(n);
        let mut keypoints = Fill::new(n);
        let mut num_keypoints = Fill::new(n);
        let mut obbs = Fill::new(n);
        let mut group_of = Fill::new(n);
        let mut extra: Vec<Extra> = Vec::new();
        let mut segmentations: Vec<(Segmentation, u32, u32)> = Vec::new();
        let mut mask_missing: Vec<bool> = Vec::new();

        for (row, mut record) in records.enumerate() {
            match record.segmentation.take() {
                Some(segmentation) => {
                    if segmentations.is_empty() {
                        segmentations.reserve_exact(n);
                    }
                    if segmentations.len() < row {
                        segmentations.resize_with(row, placeholder);
                        mask_missing.reserve_exact(n);
                        mask_missing.resize(row, true);
                    }
                    let (h, w) = match &segmentation {
                        Segmentation::Polygon(_)
                        | Segmentation::PolygonText(_)
                        | Segmentation::Rect(_) => size_of(row, &record),
                        Segmentation::CompressedRle { size, .. }
                        | Segmentation::UncompressedRle { size, .. } => (size[0], size[1]),
                    };
                    segmentations.push((segmentation, h, w));
                    if !mask_missing.is_empty() {
                        mask_missing.push(false);
                    }
                }
                None => {
                    if !segmentations.is_empty() {
                        if mask_missing.is_empty() {
                            mask_missing.reserve_exact(n);
                            mask_missing.resize(row, false);
                        }
                        segmentations.push(placeholder());
                        mask_missing.push(true);
                    }
                }
            }
            if !record.extra.is_empty() {
                if extra.len() < row {
                    extra.resize(row, Extra::new());
                }
                extra.push(std::mem::take(&mut record.extra));
            } else if !extra.is_empty() {
                extra.push(Extra::new());
            }
            labels.push(record.category_id);
            crowd.push(record.iscrowd);
            image_ids.push(record.image_id);
            ids.push(record.id);
            scores.push(record.score);
            boxes.push(record.bbox);
            areas.push(record.area);
            keypoints.push(record.keypoints);
            num_keypoints.push(record.num_keypoints);
            obbs.push(record.obb.map(|obb| *obb));
            group_of.push(record.is_group_of);
        }

        let mut table = ColumnTable::new(n);
        table.insert_full(cols::CATEGORY_ID, ColumnData::U64(labels))?;
        table.insert_full(cols::ISCROWD, ColumnData::Bool(crowd))?;
        table.insert_full(cols::IMAGE_ID, ColumnData::U64(image_ids))?;
        if keep_zero_ids || ids.iter().any(|&id| id != 0) {
            table.insert_full(cols::ID, ColumnData::U64(ids))?;
        }
        scores.finish_into(&mut table, cols::SCORE, ColumnData::F64);
        boxes.finish_into(&mut table, cols::BBOX, ColumnData::Boxes);
        areas.finish_into(&mut table, cols::AREA, ColumnData::F64);
        keypoints.finish_into(&mut table, cols::KEYPOINTS, ColumnData::VecF64);
        num_keypoints.finish_into(&mut table, cols::NUM_KEYPOINTS, ColumnData::U32);
        obbs.finish_into(&mut table, cols::OBB, ColumnData::Obbs);
        group_of.finish_into(&mut table, cols::GROUP_OF, ColumnData::Bool);

        let (mask_originals, mask_reasons) = if segmentations.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let FileMasks {
                masks,
                unreadable: unread,
                originals,
            } = Masks::from_file_segmentations(segmentations, parsed)?;
            let mut unreadable: Vec<bool> = Vec::new();
            let mut reasons = Vec::with_capacity(unread.len());
            if !unread.is_empty() {
                unreadable.resize(masks.len(), false);
                if mask_missing.is_empty() {
                    mask_missing.resize(masks.len(), false);
                }
            }
            for failed in unread {
                unreadable[failed.index] = true;
                mask_missing[failed.index] = true;
                reasons.push((failed.index, failed.reason));
            }
            table.insert(
                cols::MASK,
                ColumnEntry::sparse(
                    ColumnData::Masks(masks),
                    (!mask_missing.is_empty()).then_some(mask_missing),
                ),
            )?;
            if !unreadable.is_empty() {
                table.insert_full(cols::MASK_UNREADABLE, ColumnData::Bool(unreadable))?;
            }
            (originals, reasons)
        };

        Ok(Columns {
            table: Arc::new(table),
            mask_originals,
            mask_reasons,
            extra: (!extra.is_empty()).then_some(extra),
        })
    }

    /// The load warning about the rows whose segmentation could not be read
    /// as a mask: how many there are among these rows, and the first. `None`
    /// when there is no such row.
    fn unreadable_note(&self) -> Option<String> {
        let (row, reason) = self.mask_reasons.first()?;
        Some(format!(
            "{} segmentation(s) could not be read as a mask (first: annotation {row} \
             (id {}, image_id {}): {reason}). Each record keeps its segmentation as given, \
             and its row has no mask.",
            self.mask_reasons.len(),
            self.ids().map_or(0, |ids| ids[*row]),
            self.image_ids().map_or(0, |ids| ids[*row]),
        ))
    }

    /// Whether these rows have the column a run of `iou_type` reads.
    fn has_geometry(&self, iou_type: IouType) -> bool {
        match iou_type {
            IouType::Bbox => self.table.contains(cols::BBOX),
            IouType::Segm => self.table.contains(cols::MASK),
            IouType::Keypoints => self.table.contains(cols::KEYPOINTS),
            IouType::Obb => self.table.contains(cols::OBB),
        }
    }

    /// The names of the optional columns there are, for a value with no rows
    /// to say so in its serialized form: records hold a column only through
    /// their rows.
    fn column_names(&self) -> Vec<String> {
        let has = [
            ("scores", self.table.contains(cols::SCORE)),
            ("boxes", self.table.contains(cols::BBOX)),
            ("masks", self.table.contains(cols::MASK)),
            ("areas", self.table.contains(cols::AREA)),
            ("keypoints", self.table.contains(cols::KEYPOINTS)),
            ("num_keypoints", self.table.contains(cols::NUM_KEYPOINTS)),
            ("obbs", self.table.contains(cols::OBB)),
            ("group_of", self.table.contains(cols::GROUP_OF)),
        ];
        has.iter()
            .filter(|(_, there)| *there)
            .map(|(name, _)| (*name).to_string())
            .collect()
    }

    /// Gives a value with no rows the empty columns `names` lists: the
    /// inverse of [`column_names`](Self::column_names). A value with rows is
    /// left as it is, and a name this build does not know is skipped.
    fn restore_empty_columns(&mut self, names: &[String]) {
        if self.len() > 0 {
            return;
        }
        let table = Arc::make_mut(&mut self.table);
        for name in names {
            match name.as_str() {
                "scores" => {
                    let _ = table.insert_full(cols::SCORE, ColumnData::F64(Vec::new()));
                }
                "boxes" => {
                    let _ = table.insert_full(cols::BBOX, ColumnData::Boxes(Vec::new()));
                }
                "masks" => {
                    let _ = table.insert_full(cols::MASK, ColumnData::Masks(Masks::default()));
                }
                "areas" => {
                    let _ = table.insert_full(cols::AREA, ColumnData::F64(Vec::new()));
                }
                "keypoints" => {
                    let _ = table.insert_full(cols::KEYPOINTS, ColumnData::VecF64(Vec::new()));
                }
                "num_keypoints" => {
                    let _ = table.insert_full(cols::NUM_KEYPOINTS, ColumnData::U32(Vec::new()));
                }
                "obbs" => {
                    let _ = table.insert_full(cols::OBB, ColumnData::Obbs(Vec::new()));
                }
                "group_of" => {
                    let _ = table.insert_full(cols::GROUP_OF, ColumnData::Bool(Vec::new()));
                }
                _ => {}
            }
        }
    }

    fn from_columns(columns: ObjectColumns, role: Role) -> Result<Self> {
        let ObjectColumns {
            image_ids,
            labels,
            boxes,
            masks,
            scores,
            crowd,
            areas,
            keypoints,
            track_ids,
            frame_ids,
            sequence_ids,
            sequence_names,
        } = columns;
        let n = labels.len();
        for (name, len) in [
            ("image_ids", image_ids.as_ref().map(Vec::len)),
            ("boxes", boxes.as_ref().map(|(b, _)| b.len())),
            ("masks", masks.as_ref().map(Masks::len)),
            ("scores", scores.as_ref().map(Vec::len)),
            ("crowd", crowd.as_ref().map(Vec::len)),
            ("areas", areas.as_ref().map(Vec::len)),
            ("keypoints", keypoints.as_ref().map(Vec::len)),
            ("track_ids", track_ids.as_ref().map(Vec::len)),
            ("frame_ids", frame_ids.as_ref().map(Vec::len)),
            ("sequence_ids", sequence_ids.as_ref().map(Vec::len)),
            ("sequence_names", sequence_names.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = len.filter(|&len| len != n) {
                return Err(Error::InvalidInput(format!(
                    "{name} has {len} entries and labels has {n}: every column needs one \
                     entry per object"
                )));
            }
        }
        if let Some(scores) = &scores {
            if role == Role::Annotations {
                return Err(Error::InvalidInput(
                    "annotations have no scores: scores belong to Predictions".into(),
                ));
            }
            if let Some(i) = scores.iter().position(|s| s.is_nan()) {
                let on = image_ids
                    .as_ref()
                    .map(|ids| format!(" (image_id {})", ids[i]))
                    .unwrap_or_default();
                return Err(Error::InvalidInput(format!(
                    "detection {i}{on} has a NaN score. {NAN_SCORE_WHY}"
                )));
            }
        }
        let mut table = ColumnTable::new(n);
        table.insert_full(cols::CATEGORY_ID, ColumnData::U64(labels))?;
        table.insert_full(
            cols::ISCROWD,
            ColumnData::Bool(crowd.unwrap_or_else(|| vec![false; n])),
        )?;
        if let Some(image_ids) = image_ids {
            table.insert_full(cols::IMAGE_ID, ColumnData::U64(image_ids))?;
        }
        if let Some((mut boxes, format)) = boxes {
            if format != BoxFormat::Xywh {
                for b in &mut boxes {
                    *b = format.to_xywh(*b);
                }
            }
            table.insert_full(cols::BBOX, ColumnData::Boxes(boxes))?;
        }
        if let Some(masks) = masks {
            table.insert_full(cols::MASK, ColumnData::Masks(masks))?;
        }
        if let Some(scores) = scores {
            table.insert_full(cols::SCORE, ColumnData::F64(scores))?;
        }
        if let Some(areas) = areas {
            table.insert_full(cols::AREA, ColumnData::F64(areas))?;
        }
        if let Some(keypoints) = keypoints {
            table.insert_full(cols::KEYPOINTS, ColumnData::VecF64(keypoints))?;
        }
        if let Some(track_ids) = track_ids {
            table.insert_full(cols::TRACK_ID, ColumnData::U64(track_ids))?;
        }
        if let Some(frame_ids) = frame_ids {
            table.insert_full(cols::FRAME_ID, ColumnData::U64(frame_ids))?;
        }
        if let Some(sequence_ids) = sequence_ids {
            table.insert_full(cols::SEQUENCE_ID, ColumnData::U64(sequence_ids))?;
        }
        if let Some(sequence_names) = sequence_names {
            table.insert_full(cols::SEQUENCE_NAME, ColumnData::Strings(sequence_names))?;
        }
        Ok(Columns {
            table: Arc::new(table),
            mask_originals: Vec::new(),
            mask_reasons: Vec::new(),
            extra: None,
        })
    }

    fn to_records(&self) -> Vec<Annotation> {
        self.records(true)
    }

    /// [`to_records`](Self::to_records), each record without its
    /// segmentation unless `masks`.
    fn records(&self, masks: bool) -> Vec<Annotation> {
        let record = |i: usize| self.record_at(i, masks);
        // A record copies what its row owns: polygons, a `counts` string
        // encoded from the runs, keypoints.
        let n = self.len();
        if worth_parallel(n) {
            (0..n).into_par_iter().fork_safe().map(record).collect()
        } else {
            (0..n).map(record).collect()
        }
    }

    /// Row `i` as [`records`](Self::records) writes it.
    fn record_at(&self, i: usize, masks: bool) -> Annotation {
        Annotation {
            id: self.ids().map_or(0, |ids| ids[i]),
            image_id: self.image_ids().map_or(0, |ids| ids[i]),
            category_id: self.labels()[i],
            bbox: Self::entry_get(self.boxes_entry(), i).copied(),
            area: Self::entry_get(self.areas_entry(), i).copied(),
            segmentation: if masks { self.segmentation(i) } else { None },
            iscrowd: self.crowd()[i],
            keypoints: Self::entry_get(self.keypoints_entry(), i).cloned(),
            num_keypoints: Self::entry_get(self.num_keypoints_entry(), i).copied(),
            obb: Self::entry_get(self.obbs_entry(), i).map(|obb| Box::new(*obb)),
            score: Self::entry_get(self.scores_entry(), i).copied(),
            is_group_of: Self::entry_get(self.group_of_entry(), i).copied(),
            extra: self
                .extra
                .as_ref()
                .map_or_else(Extra::new, |e| e[i].clone()),
        }
    }

    /// What [`COCO::ann_to_rle`](crate::COCO::ann_to_rle) gives for row
    /// `row`'s record on an image of `h × w`, without the record: a mask the
    /// row holds as its record would is borrowed or rasterized from the
    /// column, and any other row is read as its record is, its kept
    /// segmentation or its box through the same rule
    /// (`coco::mask_on_canvas`). A box with no segmentation is drawn as the
    /// box, which is also the mask `load_res` gives a box result without one.
    fn mask_view_on(&self, row: usize, h: u32, w: u32) -> Option<MaskView<'_>> {
        if self.holds_stored(row)
            && let Some((masks, _)) = self.masks_entry()
        {
            return masks.view_on(row, h, w);
        }
        let record = self.mask_record(row);
        let mask = crate::coco::mask_on_canvas(&record, h, w)?;
        mask.into_rle().map(MaskView::Drawn)
    }

    /// Whether row `row`'s record has a mask drawn on its image's canvas,
    /// as [`COCO::check_mask_dims`](crate::COCO::check_mask_dims) asks of it.
    fn mask_needs_canvas(&self, row: usize) -> bool {
        if self.holds_stored(row)
            && let Some((masks, _)) = self.masks_entry()
        {
            return masks.is_drawn(row);
        }
        crate::COCO::needs_image_dims(&self.mask_record(row))
    }

    /// The `(height, width)` row `row`'s mask was given with, an RLE's own:
    /// `None` for polygons, a box, a mask kept as given, and no mask.
    fn mask_size(&self, row: usize) -> Option<(u32, u32)> {
        if !self.holds_stored(row) {
            return None;
        }
        let (masks, _) = self.masks_entry()?;
        masks.size(row).filter(|_| !masks.is_drawn(row))
    }

    /// Whether any row's record has a segmentation.
    fn has_segmentation(&self) -> bool {
        self.any_segmentation()
    }

    /// What a mask is read from of row `row`'s record: its segmentation and
    /// its box, and nothing else.
    fn mask_record(&self, row: usize) -> Annotation {
        Annotation {
            segmentation: self.segmentation(row),
            bbox: Self::entry_get(self.boxes_entry(), row).copied(),
            ..Default::default()
        }
    }

    /// The rows at `rows`, in that order.
    fn take(&self, rows: &[usize]) -> Result<Self> {
        let mut table = self.table.select(rows)?;
        if table
            .bool_col(cols::MASK_UNREADABLE)
            .is_some_and(|m| !m.contains(&true))
        {
            table.remove(cols::MASK_UNREADABLE);
        }
        Ok(Columns {
            table: Arc::new(table),
            mask_originals: take_tagged(&self.mask_originals, rows),
            mask_reasons: take_tagged(&self.mask_reasons, rows),
            extra: self.extra.as_ref().map(|v| take(v, rows)),
        })
    }

    fn filter_rows(&self, keep: &[bool]) -> Result<Self> {
        if keep.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "the row filter has {} entries and there are {} rows: it needs one entry per row",
                keep.len(),
                self.len()
            )));
        }
        self.take(&kept_rows(keep))
    }

    /// The rows where `keep` is true. `keep` has one entry per row, so the
    /// rows are in range and the fallback is never taken.
    fn keep(&self, keep: &[bool]) -> Self {
        self.take(&kept_rows(keep)).unwrap_or_default()
    }

    /// The rows relabeled by `map`: a row whose label maps to `Some(to)`
    /// gets the label `to`, one whose label maps to `None` is dropped, and
    /// one whose label `map` lacks stays. The one rule behind
    /// [`Predictions::map_labels`] and
    /// [`Dataset::map_labels`](super::dataset::Dataset::map_labels).
    fn map_labels(&self, map: &FxHashMap<u64, Option<u64>>) -> Self {
        let keep: Vec<bool> = self
            .labels()
            .iter()
            .map(|label| map.get(label) != Some(&None))
            .collect();
        let mut columns = if keep.iter().all(|&k| k) {
            self.clone()
        } else {
            self.keep(&keep)
        };
        let table = Arc::make_mut(&mut columns.table);
        if let Some(entry) = table.entry_mut(cols::CATEGORY_ID)
            && let ColumnData::U64(labels) = &mut entry.data
        {
            for label in labels {
                if let Some(Some(to)) = map.get(label) {
                    *label = *to;
                }
            }
        }
        columns
    }

    fn matches(&self, filter: &ObjectFilter) -> Vec<bool> {
        let mut keep = vec![true; self.len()];
        if let Some(wanted) = &filter.image_ids {
            let wanted: FxHashSet<u64> = wanted.iter().copied().collect();
            match self.image_ids() {
                Some(ids) => {
                    for (k, id) in keep.iter_mut().zip(ids) {
                        *k &= wanted.contains(id);
                    }
                }
                None => keep.fill(false),
            }
        }
        if let Some(wanted) = &filter.labels {
            let wanted: FxHashSet<u64> = wanted.iter().copied().collect();
            for (k, label) in keep.iter_mut().zip(self.labels()) {
                *k &= wanted.contains(label);
            }
        }
        keep
    }

    /// An error naming the first number JSON cannot hold: a NaN or an
    /// infinity in a score, a box, an area, a keypoint, an oriented box, or
    /// the polygons or box of a segmentation that could not be read.
    /// `serde_json` writes one as `null`, which reads back as a row with no
    /// value, so serializing would lose it without a word.
    fn check_json(&self) -> std::result::Result<(), String> {
        fn check_slice<T>(
            name: &str,
            values: &[T],
            missing: Option<&[bool]>,
            numbers: impl Fn(&T) -> &[f64],
        ) -> std::result::Result<(), String> {
            for (row, value) in values.iter().enumerate() {
                if missing.is_some_and(|m| m[row]) {
                    continue;
                }
                if let Some(bad) = numbers(value).iter().find(|v| !v.is_finite()) {
                    return Err(format!(
                        "row {row} holds {bad} in {name}, which JSON cannot write: the \
                         serialized form would lose it"
                    ));
                }
            }
            Ok(())
        }
        for (name, entry) in self.table.iter() {
            let display = display_col_name(name);
            let missing = entry.missing.as_deref();
            match &entry.data {
                ColumnData::F64(v) => check_slice(display, v, missing, std::slice::from_ref)?,
                ColumnData::Boxes(v) => check_slice(display, v, missing, |b| b.as_slice())?,
                ColumnData::Obbs(v) => check_slice(display, v, missing, |b| b.as_slice())?,
                ColumnData::VecF64(v) => check_slice(display, v, missing, Vec::as_slice)?,
                _ => {}
            }
        }
        // Only a segmentation that was not read can hold one: `Masks` refuses
        // it, and the record keeps it.
        for (row, segmentation) in &self.mask_originals {
            let bad = match segmentation {
                Segmentation::Polygon(polygons) => {
                    polygons.iter().flatten().find(|v| !v.is_finite())
                }
                Segmentation::Rect(bbox) => bbox.iter().find(|v| !v.is_finite()),
                // Its every number had at most 15 digits.
                Segmentation::PolygonText(_)
                | Segmentation::CompressedRle { .. }
                | Segmentation::UncompressedRle { .. } => None,
            };
            if let Some(bad) = bad {
                return Err(format!(
                    "row {row} holds {bad} in its segmentation, which JSON cannot write: the \
                     serialized form would lose it"
                ));
            }
        }
        Ok(())
    }

    /// Which rows the per-image cap keeps: `k` per image, the highest scores
    /// first, ties in row order. The rule of
    /// [`COCO::cap_detections_per_image`](crate::COCO::cap_detections_per_image),
    /// read off columns.
    fn top_k(&self, k: usize) -> Vec<bool> {
        let n = self.len();
        let image_ids = self.image_ids();
        let image_of = |i: usize| image_ids.map_or(0, |ids| ids[i]);
        let mut per_image: FxHashMap<u64, usize> = FxHashMap::default();
        for i in 0..n {
            *per_image.entry(image_of(i)).or_default() += 1;
        }
        per_image.retain(|_, &mut count| count > k);
        let mut keep = vec![true; n];
        if per_image.is_empty() {
            return keep;
        }
        let scores = self.scores_entry();
        let mut over: FxHashMap<u64, Vec<(f64, usize)>> =
            per_image.into_keys().map(|id| (id, Vec::new())).collect();
        for i in 0..n {
            if let Some(rows) = over.get_mut(&image_of(i)) {
                let score = Self::entry_get(scores, i).copied();
                rows.push((score.unwrap_or(0.0), i));
            }
        }
        for rows in over.values_mut() {
            // Stable, so equal scores stay in row order.
            rows.sort_by_key(|&(score, _)| descending_score_key(score));
            for &(_, row) in rows.iter().skip(k) {
                keep[row] = false;
            }
        }
        keep
    }

    /// The rows of every part, in order. With `image_of`, one image id per
    /// part, the `image_ids` column is made here: every row of part `i` is on
    /// image `image_of[i]`, whatever the part's own column says.
    fn concat_on(parts: &[&Columns], image_of: Option<&[u64]>) -> Result<Self> {
        let live: Vec<&Columns> = parts.iter().copied().filter(|p| p.len() > 0).collect();
        if live.is_empty() {
            let mut empty = parts.first().map(|p| (*p).clone()).unwrap_or_default();
            if image_of.is_some() {
                let table = Arc::make_mut(&mut empty.table);
                let _ = table.insert_full(cols::IMAGE_ID, ColumnData::U64(Vec::new()));
            }
            return Ok(empty);
        }

        let mut all_names: Vec<&str> = Vec::new();
        for part in &live {
            for name in part.table.column_names() {
                if !all_names.contains(&name) {
                    all_names.push(name);
                }
            }
        }
        let total: usize = live.iter().map(|p| p.len()).sum();
        let mut table = ColumnTable::new(total);

        for name in all_names {
            if name == cols::IMAGE_ID && image_of.is_some() {
                continue;
            }
            if name == cols::MASK_UNREADABLE {
                let flags: Vec<_> = live
                    .iter()
                    .map(|p| (p.table.bool_col(cols::MASK_UNREADABLE), p.len()))
                    .collect();
                if let Some(joined) = join_missing(&flags)
                    && joined.contains(&true)
                {
                    table.insert_full(cols::MASK_UNREADABLE, ColumnData::Bool(joined))?;
                }
                continue;
            }
            let entries: Vec<&ColumnEntry> =
                live.iter().filter_map(|p| p.table.entry(name)).collect();
            if entries.len() != live.len() {
                return Err(Error::InvalidInput(format!(
                    "concat: {} of {} parts have a {} column; every part needs it, or none",
                    entries.len(),
                    live.len(),
                    display_col_name(name)
                )));
            }
            table.insert(name.to_owned(), ColumnEntry::concat(&entries)?)?;
        }
        if let Some(image_of) = image_of {
            let image_ids: Vec<u64> = parts
                .iter()
                .zip(image_of)
                .flat_map(|(part, &id)| std::iter::repeat_n(id, part.len()))
                .collect();
            table.insert_full(cols::IMAGE_ID, ColumnData::U64(image_ids))?;
        }

        let mut mask_originals = Vec::new();
        let mut mask_reasons = Vec::new();
        let mut offset = 0usize;
        for part in &live {
            mask_originals.extend(
                part.mask_originals
                    .iter()
                    .map(|(r, s)| (r + offset, s.clone())),
            );
            mask_reasons.extend(
                part.mask_reasons
                    .iter()
                    .map(|(r, s)| (r + offset, s.clone())),
            );
            offset += part.len();
        }
        let extra = live.iter().any(|p| p.extra.is_some()).then(|| {
            let mut out = Vec::new();
            for part in &live {
                match &part.extra {
                    Some(extra) => out.extend_from_slice(extra),
                    None => out.resize(out.len() + part.len(), Extra::new()),
                }
            }
            out
        });

        Ok(Columns {
            table: Arc::new(table),
            mask_originals,
            mask_reasons,
            extra,
        })
    }

    fn has_any_keypoints(&self) -> bool {
        self.keypoints_entry().is_some_and(|(vals, missing)| {
            missing.map_or(!vals.is_empty(), |m| {
                m.iter().take(vals.len()).any(|&miss| !miss)
            })
        })
    }

    fn extra_columns_ref(&self) -> BTreeMap<&str, &ColumnEntry> {
        self.table
            .iter()
            .filter(|(name, _)| !is_record_column(name))
            .collect()
    }
}

/// The indices where `keep` is true.
fn kept_rows(keep: &[bool]) -> Vec<usize> {
    keep.iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect()
}

/// Columns to build [`Annotations`] or [`Predictions`] from, one entry per
/// object in each.
///
/// ```
/// use hotcoco::BoxFormat;
/// use hotcoco::data::{ObjectColumns, Predictions};
///
/// let columns = ObjectColumns::new(vec![1, 3])
///     .image_ids(vec![139, 139])
///     .boxes(vec![[0.0, 0.0, 10.0, 20.0], [5.0, 5.0, 9.0, 9.0]], BoxFormat::Xyxy)
///     .scores(vec![0.9, 0.4]);
/// let pred = Predictions::from_columns(columns)?;
/// assert_eq!(pred.len(), 2);
/// # Ok::<(), hotcoco::Error>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct ObjectColumns {
    /// The image each object is on.
    pub image_ids: Option<Vec<u64>>,
    /// The class of each object: COCO's `category_id`.
    pub labels: Vec<u64>,
    /// One box per object, and how its four numbers are laid out.
    pub boxes: Option<(Vec<[f64; 4]>, BoxFormat)>,
    /// One mask per object.
    pub masks: Option<Masks>,
    /// One score per object. Predictions only.
    pub scores: Option<Vec<f64>>,
    /// Whether each object is a crowd region. False for every object when
    /// not given.
    pub crowd: Option<Vec<bool>>,
    /// The area of each object.
    pub areas: Option<Vec<f64>>,
    /// The keypoints of each object, a flat `[x, y, v, x, y, v, ...]` list.
    pub keypoints: Option<Vec<Vec<f64>>>,
    /// Tracking identity id per object.
    pub track_ids: Option<Vec<u64>>,
    /// 1-based frame index per object.
    pub frame_ids: Option<Vec<u64>>,
    /// Sequence id per object.
    pub sequence_ids: Option<Vec<u64>>,
    /// Sequence name per object.
    pub sequence_names: Option<Vec<String>>,
}

impl ObjectColumns {
    /// Columns for `labels.len()` objects with those labels.
    pub fn new(labels: Vec<u64>) -> Self {
        ObjectColumns {
            labels,
            ..Self::default()
        }
    }

    /// Sets the image each object is on.
    #[must_use]
    pub fn image_ids(mut self, image_ids: Vec<u64>) -> Self {
        self.image_ids = Some(image_ids);
        self
    }

    /// Sets the boxes, laid out as `format` says.
    #[must_use]
    pub fn boxes(mut self, boxes: Vec<[f64; 4]>, format: BoxFormat) -> Self {
        self.boxes = Some((boxes, format));
        self
    }

    /// Sets the masks.
    #[must_use]
    pub fn masks(mut self, masks: Masks) -> Self {
        self.masks = Some(masks);
        self
    }

    /// Sets the scores.
    #[must_use]
    pub fn scores(mut self, scores: Vec<f64>) -> Self {
        self.scores = Some(scores);
        self
    }

    /// Sets which objects are crowd regions.
    #[must_use]
    pub fn crowd(mut self, crowd: Vec<bool>) -> Self {
        self.crowd = Some(crowd);
        self
    }

    /// Sets the areas.
    #[must_use]
    pub fn areas(mut self, areas: Vec<f64>) -> Self {
        self.areas = Some(areas);
        self
    }

    /// Sets the keypoints.
    #[must_use]
    pub fn keypoints(mut self, keypoints: Vec<Vec<f64>>) -> Self {
        self.keypoints = Some(keypoints);
        self
    }

    /// Sets the tracking identity ids.
    #[must_use]
    pub fn track_ids(mut self, track_ids: Vec<u64>) -> Self {
        self.track_ids = Some(track_ids);
        self
    }

    /// Sets the 1-based frame ids.
    #[must_use]
    pub fn frame_ids(mut self, frame_ids: Vec<u64>) -> Self {
        self.frame_ids = Some(frame_ids);
        self
    }

    /// Sets the sequence ids.
    #[must_use]
    pub fn sequence_ids(mut self, sequence_ids: Vec<u64>) -> Self {
        self.sequence_ids = Some(sequence_ids);
        self
    }

    /// Sets the sequence names.
    #[must_use]
    pub fn sequence_names(mut self, sequence_names: Vec<String>) -> Self {
        self.sequence_names = Some(sequence_names);
        self
    }
}

/// Conditions on the rows of [`Annotations`] or [`Predictions`]. Every
/// condition that is set must hold, and a list means any of its entries.
///
/// ```
/// use hotcoco::data::ObjectFilter;
///
/// let people_on_139 = ObjectFilter::new().image_ids([139]).labels([1]);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ObjectFilter {
    /// Keep objects on any of these images.
    pub image_ids: Option<Vec<u64>>,
    /// Keep objects with any of these labels.
    pub labels: Option<Vec<u64>>,
}

impl ObjectFilter {
    /// A filter with no conditions, which keeps every row.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps objects on any of `image_ids`.
    #[must_use]
    pub fn image_ids(mut self, image_ids: impl IntoIterator<Item = u64>) -> Self {
        self.image_ids = Some(image_ids.into_iter().collect());
        self
    }

    /// Keeps objects with any of `labels`.
    #[must_use]
    pub fn labels(mut self, labels: impl IntoIterator<Item = u64>) -> Self {
        self.labels = Some(labels.into_iter().collect());
        self
    }
}

/// The methods [`Annotations`] and [`Predictions`] share, written once.
macro_rules! object_methods {
    ($ty:ident) => {
        impl $ty {
            /// The number of objects.
            pub fn len(&self) -> usize {
                self.columns.len()
            }

            /// Whether there are no objects.
            pub fn is_empty(&self) -> bool {
                self.columns.len() == 0
            }

            /// The underlying open column table.
            pub fn table(&self) -> &ColumnTable {
                &self.columns.table
            }

            /// Looks up any column entry by name.
            pub fn column(&self, name: &str) -> Option<&ColumnEntry> {
                self.columns.table.entry(name)
            }

            /// The tracking identity id per object, when present.
            pub fn track_ids(&self) -> Option<&[u64]> {
                self.columns.table.u64_col(cols::TRACK_ID)
            }

            /// The tracking identity id of object `row`, or `None` when absent
            /// or marked missing (such as a MOTS class-10 ignore row with `id = -1`).
            pub fn track_id_at(&self, row: usize) -> Option<u64> {
                let entry = self.columns.table.entry(cols::TRACK_ID)?;
                if entry.is_missing(row) {
                    return None;
                }
                match &entry.data {
                    ColumnData::U64(v) => v.get(row).copied(),
                    _ => None,
                }
            }

            /// The 1-based frame id per object, when present.
            pub fn frame_ids(&self) -> Option<&[u64]> {
                self.columns.table.u64_col(cols::FRAME_ID)
            }

            /// The sequence id per object, when present.
            pub fn sequence_ids(&self) -> Option<&[u64]> {
                self.columns.table.u64_col(cols::SEQUENCE_ID)
            }

            /// The sequence name per object, when present.
            pub fn sequence_names(&self) -> Option<&[String]> {
                self.columns.table.strings_col(cols::SEQUENCE_NAME)
            }

            /// The image each object is on, or `None` when the objects carry
            /// no image ids.
            pub fn image_ids(&self) -> Option<&[u64]> {
                self.columns.image_ids()
            }

            /// Each object's own id, or `None` when the objects have none.
            pub fn ids(&self) -> Option<&[u64]> {
                self.columns.ids()
            }

            /// The class of each object: COCO's `category_id`.
            pub fn labels(&self) -> &[u64] {
                self.columns.labels()
            }

            /// Whether each object is a crowd region: COCO's `iscrowd`.
            pub fn crowd(&self) -> &[bool] {
                self.columns.crowd()
            }

            /// The boxes laid out as `format` says, or `None` when there is
            /// no box column. A row with no box gives four zeros;
            /// [`boxes_xywh`](Self::boxes_xywh) says which rows those are.
            pub fn boxes(&self, format: BoxFormat) -> Option<Vec<[f64; 4]>> {
                let (boxes, _) = self.columns.boxes_entry()?;
                Some(boxes.iter().map(|&b| from_xywh(format, b)).collect())
            }

            /// The boxes as stored, `[x, y, width, height]`, or `None` when
            /// there is no box column.
            pub fn boxes_xywh(&self) -> Option<Column<'_, [f64; 4]>> {
                self.columns
                    .boxes_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The masks, one per row, or `None` when there is no mask
            /// column. A row with no mask holds an empty 0×0 mask;
            /// [`mask_missing`](Self::mask_missing) says which rows those are.
            pub fn masks(&self) -> Option<&Masks> {
                self.columns.masks_entry().map(|(m, _)| m)
            }

            /// Which rows have no mask, or `None` when every row has one or
            /// there is no mask column. A row has none when its record had
            /// no segmentation, and when it had one that could not be read;
            /// [`mask_unreadable`](Self::mask_unreadable) tells the two
            /// apart.
            pub fn mask_missing(&self) -> Option<&[bool]> {
                self.columns.masks_entry().and_then(|(_, m)| m)
            }

            /// Which rows have a segmentation in their record that could not
            /// be read as a mask, or `None` when there is no such row. Each
            /// of them is also a row of
            /// [`mask_missing`](Self::mask_missing), and
            /// [`to_records`](Self::to_records) gives its segmentation back
            /// as the file held it.
            pub fn mask_unreadable(&self) -> Option<&[bool]> {
                self.columns
                    .table
                    .bool_col(cols::MASK_UNREADABLE)
                    .filter(|m| m.contains(&true))
            }

            /// The area of each object, or `None` when there is no area
            /// column.
            pub fn areas(&self) -> Option<Column<'_, f64>> {
                self.columns
                    .areas_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The keypoints of each object, a flat `[x, y, v, ...]` list, or
            /// `None` when there is no keypoint column.
            pub fn keypoints(&self) -> Option<Column<'_, Vec<f64>>> {
                self.columns
                    .keypoints_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The number of labeled keypoints each record states, or `None`
            /// when no record states one.
            pub fn num_keypoints(&self) -> Option<Column<'_, u32>> {
                self.columns
                    .num_keypoints_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The oriented boxes, `[cx, cy, width, height, angle]` with the
            /// angle in radians, or `None` when there is no such column.
            pub fn obbs(&self) -> Option<Column<'_, [f64; 5]>> {
                self.columns
                    .obbs_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The Open Images group-of flag of each object, or `None` when
            /// there is no such column.
            pub fn group_of(&self) -> Option<Column<'_, bool>> {
                self.columns
                    .group_of_entry()
                    .map(|(values, missing)| Column { values, missing })
            }

            /// The rows at `rows`, in that order. A row may repeat.
            ///
            /// # Errors
            ///
            /// `Error::InvalidInput` for a row that is out of range.
            pub fn select(&self, rows: &[usize]) -> Result<Self> {
                Ok(Self::with(self, self.columns.take(rows)?))
            }

            /// The rows where `keep` is true.
            ///
            /// # Errors
            ///
            /// `Error::InvalidInput` when `keep` does not have one entry per
            /// row.
            pub fn filter_rows(&self, keep: &[bool]) -> Result<Self> {
                Ok(Self::with(self, self.columns.filter_rows(keep)?))
            }

            /// The rows that meet every condition of `filter`. An `image_ids`
            /// condition matches nothing when the objects carry no image ids.
            #[must_use]
            pub fn filter(&self, filter: &ObjectFilter) -> Self {
                let keep = self.columns.matches(filter);
                Self::with(self, self.columns.keep(&keep))
            }

            /// The objects as records, as a COCO file holds them. A column
            /// that is absent leaves its field off every record; without
            /// `ids` or `image_ids`, those fields are 0, and
            /// [`record_keys`](Self::record_keys) says to leave them out of
            /// a written record.
            pub fn to_records(&self) -> Vec<Annotation> {
                self.columns.to_records()
            }

            /// Whether there is the column a run of `iou_type` reads: boxes,
            /// masks, keypoints, or oriented boxes.
            pub fn has_geometry(&self, iou_type: IouType) -> bool {
                self.columns.has_geometry(iou_type)
            }

            /// An error naming the first NaN or infinity among the columns,
            /// which JSON cannot write: `serde_json` writes one as `null`,
            /// which reads back as a row with no value.
            fn check_writable(&self) -> Result<()> {
                self.columns.check_json().map_err(Error::InvalidInput)
            }
        }
    };
}

/// Labeled objects, as equal-length columns: a whole dataset's, or one
/// image's. The module documentation lists the columns.
///
/// Two are equal when they hold the same objects: every column the same, row
/// for row. A mask equals the same pixels in any form.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Annotations {
    columns: Columns,
}

object_methods!(Annotations);

impl Annotations {
    /// A value of `columns`, with whatever else `_like` carries.
    fn with(_like: &Self, columns: Columns) -> Self {
        Annotations { columns }
    }

    /// Annotations built directly from a validated [`ColumnTable`].
    pub(crate) fn from_table(table: ColumnTable) -> Self {
        Annotations {
            columns: Columns {
                table: Arc::new(table),
                mask_originals: Vec::new(),
                mask_reasons: Vec::new(),
                extra: None,
            },
        }
    }

    /// Shared handle to the underlying column table.
    pub(crate) fn shared_table(&self) -> &Arc<ColumnTable> {
        &self.columns.table
    }

    /// Consumes these annotations into their underlying `ColumnTable` (reusing
    /// the allocation in place when uniquely owned) plus preserved metadata.
    pub(crate) fn into_parts(self) -> (ColumnTable, ColumnsMeta) {
        let table = Arc::try_unwrap(self.columns.table).unwrap_or_else(|arc| (*arc).clone());
        let meta = ColumnsMeta {
            mask_originals: self.columns.mask_originals,
            mask_reasons: self.columns.mask_reasons,
            extra: self.columns.extra,
        };
        (table, meta)
    }

    /// Reassembles annotations from a `ColumnTable` and preserved metadata.
    pub(crate) fn from_parts(table: ColumnTable, meta: ColumnsMeta) -> Self {
        Annotations {
            columns: Columns {
                table: Arc::new(table),
                mask_originals: meta.mask_originals,
                mask_reasons: meta.mask_reasons,
                extra: meta.extra,
            },
        }
    }

    /// Annotations from columns.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when a column's length is not `labels`', naming
    /// the column and both lengths, and when `scores` is set: annotations
    /// have none.
    pub fn from_columns(columns: ObjectColumns) -> Result<Self> {
        Columns::from_columns(columns, Role::Annotations).map(|columns| Annotations { columns })
    }

    /// Annotations from records, as a COCO file holds them.
    ///
    /// `sizes` gives an image id's `(height, width)`, the canvas a polygon is
    /// drawn on. A polygon on an image `sizes` does not know keeps `(0, 0)`.
    /// An RLE carries its own size.
    ///
    /// A segmentation that cannot be read as a mask keeps its row, which
    /// [`mask_unreadable`](Self::mask_unreadable) then lists; the module
    /// documentation has the rule. Annotations carry no warnings, so nothing
    /// else says so: [`Dataset`](super::dataset::Dataset) adds the load
    /// warning.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput`, naming the row, for a polygon or box on an
    /// image whose `height * width` exceeds `u32::MAX`.
    pub fn from_records(
        records: Vec<Annotation>,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::from_records_read(records, sizes, false)
    }

    /// [`from_records`](Self::from_records), with `parsed` when the records
    /// were read from a JSON file.
    pub(super) fn from_records_read(
        records: Vec<Annotation>,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
        parsed: bool,
    ) -> Result<Self> {
        let size_of = |_: usize, record: &Annotation| sizes(record.image_id).unwrap_or((0, 0));
        Columns::from_records(records, size_of, true, parsed).map(|columns| Annotations { columns })
    }

    /// The load warning about the rows whose segmentation could not be read
    /// as a mask, counted over these rows: `None` when there is none.
    pub(super) fn unreadable_note(&self) -> Option<String> {
        self.columns.unreadable_note()
    }

    /// Which of the fields every record has a written record of these rows
    /// carries: `id` and `image_id` when there is the column, and `iscrowd`
    /// always, as `0` or `1`. The one rule for writing annotations, to JSON
    /// and to Python dicts alike.
    pub fn record_keys(&self) -> RecordKeys {
        RecordKeys {
            id: self.columns.table.contains(cols::ID),
            image_id: self.columns.table.contains(cols::IMAGE_ID),
            false_iscrowd: true,
        }
    }

    /// An error naming the first NaN or infinity among the columns, which a
    /// saved file would lose.
    pub(super) fn check_saves(&self) -> Result<()> {
        self.check_writable()
    }

    /// An error naming the first NaN or infinity among the columns, which a
    /// JSON form would lose.
    pub(super) fn check_json(&self) -> std::result::Result<(), String> {
        self.columns.check_json()
    }

    /// The rows where `keep` is true; `keep` has one entry per row.
    pub(super) fn keep(&self, keep: &[bool]) -> Self {
        Self::with(self, self.columns.keep(keep))
    }

    /// The rows relabeled by `map`, as [`Predictions::map_labels`] relabels
    /// its own.
    pub(super) fn map_labels(&self, map: &FxHashMap<u64, Option<u64>>) -> Self {
        Self::with(self, self.columns.map_labels(map))
    }

    /// What an evaluation's table holds of these rows as ground truth, row
    /// by row what it reads of [`to_records`](Self::to_records)' records:
    /// each row's area, or `None` for a row without one, its flags, and the
    /// box column.
    pub(super) fn matcher_columns(&self) -> MatcherColumns {
        let c = &self.columns;
        let n = c.len();
        let areas_entry = c.areas_entry();
        let crowd = c.crowd();
        let group_of = c.group_of_entry();
        let num_keypoints = c.num_keypoints_entry();
        let keypoints = c.keypoints_entry();
        let areas = (0..n)
            .map(|i| Columns::entry_get(areas_entry, i).copied())
            .collect();
        let flags = (0..n)
            .map(|i| {
                GtFlags::of_fields(FlagFields {
                    iscrowd: crowd[i],
                    is_group_of: Columns::entry_get(group_of, i).copied(),
                    ignore: c.extra.as_ref().and_then(|extra| extra[i].get("ignore")),
                    num_keypoints: Columns::entry_get(num_keypoints, i).copied(),
                    keypoints: Columns::entry_get(keypoints, i).map(Vec::as_slice),
                })
            })
            .collect();
        let boxes = match c.boxes_entry() {
            Some((values, missing)) => {
                BoxColumn::sparse(values.to_vec(), missing.map(<[bool]>::to_vec))
            }
            None => BoxColumn::sparse(vec![[0.0; 4]; n], Some(vec![true; n])),
        };
        MatcherColumns {
            areas,
            flags,
            boxes,
        }
    }

    /// [`to_records`](Self::to_records) without the segmentations: what an
    /// evaluation that reads no mask reads of each record.
    pub(super) fn to_records_without_masks(&self) -> Vec<Annotation> {
        self.columns.records(false)
    }

    /// Each row's area, `None` for a row without one.
    pub(super) fn given_areas(&self) -> Vec<Option<f64>> {
        let areas = self.columns.areas_entry();
        (0..self.len())
            .map(|i| Columns::entry_get(areas, i).copied())
            .collect()
    }

    /// The rows at `rows`, which are in range.
    pub(super) fn rows(&self, rows: &[u32]) -> Self {
        let rows: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        Self::with(self, self.columns.take(&rows).unwrap_or_default())
    }

    /// What [`COCO::ann_to_rle`](crate::COCO::ann_to_rle) gives for row
    /// `row`'s record on an image of `h × w`, without the record.
    pub(crate) fn mask_view_on(&self, row: usize, h: u32, w: u32) -> Option<MaskView<'_>> {
        self.columns.mask_view_on(row, h, w)
    }

    /// Whether row `row`'s record has a mask drawn on its image's canvas.
    pub(crate) fn mask_needs_canvas(&self, row: usize) -> bool {
        self.columns.mask_needs_canvas(row)
    }

    /// The `(height, width)` row `row`'s mask was given with, an RLE's own.
    pub(crate) fn mask_size(&self, row: usize) -> Option<(u32, u32)> {
        self.columns.mask_size(row)
    }

    /// Whether any row's record has a segmentation.
    pub(crate) fn has_segmentation(&self) -> bool {
        self.columns.has_segmentation()
    }

    /// Concatenates annotation batches end to end.
    pub(super) fn concat_parts(parts: &[&Annotations]) -> Result<Self> {
        let cols: Vec<&Columns> = parts.iter().map(|p| &p.columns).collect();
        Columns::concat_on(&cols, None).map(|columns| Annotations { columns })
    }

    /// Borrowed Seam 1 / open columns outside `types::Annotation` fields.
    pub(super) fn extra_columns_ref(&self) -> BTreeMap<&str, &ColumnEntry> {
        self.columns.extra_columns_ref()
    }

    /// Inserts Seam 1 / open columns onto these annotations.
    pub(super) fn with_extra_columns(
        mut self,
        extra: BTreeMap<String, ColumnEntry>,
    ) -> Result<Self> {
        if extra.is_empty() {
            return Ok(self);
        }
        let table = Arc::make_mut(&mut self.columns.table);
        for (name, entry) in extra {
            table.insert(name, entry)?;
        }
        Ok(self)
    }
}

/// [`Annotations::matcher_columns`]: one entry per row.
pub(super) struct MatcherColumns {
    pub(super) areas: Vec<Option<f64>>,
    pub(super) flags: Vec<GtFlags>,
    pub(super) boxes: BoxColumn,
}

/// A model's objects, as equal-length columns: a whole run's, or one image's.
/// The same columns as [`Annotations`], plus scores.
///
/// ```no_run
/// use hotcoco::data::Predictions;
/// # fn main() -> hotcoco::error::Result<()> {
/// let pred = Predictions::load(std::path::Path::new("detections.json"))?;
/// let capped = pred.top_k(100);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Predictions {
    columns: Columns,
    /// What loading noticed and did not refuse.
    warnings: Vec<String>,
}

object_methods!(Predictions);

/// The same objects, as for [`Annotations`]. What loading noticed is not
/// compared.
impl PartialEq for Predictions {
    fn eq(&self, other: &Self) -> bool {
        self.columns == other.columns
    }
}

impl Predictions {
    /// A value of `columns`, rows of `like`'s, with the load warnings of
    /// `like`: the one about masks that could not be read counts the rows of
    /// `columns`, and goes when none of them is left.
    fn with(like: &Self, columns: Columns) -> Self {
        let mut warnings = like.warnings.clone();
        let (was, now) = (like.columns.unreadable_note(), columns.unreadable_note());
        if was != now
            && let Some(at) = was.and_then(|was| warnings.iter().position(|w| *w == was))
        {
            match now {
                Some(now) => warnings[at] = now,
                None => {
                    warnings.remove(at);
                }
            }
        }
        Predictions { columns, warnings }
    }

    /// Predictions built directly from a validated [`ColumnTable`].
    pub(crate) fn from_table(table: ColumnTable) -> Self {
        Predictions {
            columns: Columns {
                table: Arc::new(table),
                mask_originals: Vec::new(),
                mask_reasons: Vec::new(),
                extra: None,
            },
            warnings: Vec::new(),
        }
    }

    /// Returns a copy with `image_ids` replaced/attached, preserving all Seam 1 columns.
    pub fn with_image_ids(&self, image_ids: Vec<u64>) -> Result<Self> {
        if image_ids.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "image_ids has {} entries and predictions have {}: every column needs one entry per object",
                image_ids.len(),
                self.len()
            )));
        }
        let mut columns = self.columns.clone();
        Arc::make_mut(&mut columns.table)
            .insert_full(cols::IMAGE_ID, ColumnData::U64(image_ids))?;
        Ok(Self::with(self, columns))
    }

    /// Predictions from columns.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when a column's length is not `labels`', naming
    /// the column and both lengths, and for a NaN score.
    pub fn from_columns(columns: ObjectColumns) -> Result<Self> {
        Columns::from_columns(columns, Role::Predictions).map(|columns| Predictions {
            columns,
            warnings: Vec::new(),
        })
    }

    /// Predictions from result records, as a COCO results file holds them.
    /// Scores are optional: either every record has one, or none does.
    ///
    /// `sizes` gives an image id's `(height, width)`, as
    /// [`Annotations::from_records`] reads it.
    ///
    /// A segmentation that cannot be read as a mask keeps its row, with one
    /// load warning for all of them; the module documentation has the rule.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a NaN score, for a score on some records
    /// only, and for a polygon or box on an image whose `height * width`
    /// exceeds `u32::MAX`.
    pub fn from_records(
        records: Vec<Annotation>,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        let size_of = |_: usize, record: &Annotation| sizes(record.image_id).unwrap_or((0, 0));
        Self::from_records_sized(records, size_of, Vec::new(), false)
    }

    /// `parsed` when the records were read from a JSON file.
    fn from_records_sized<R>(
        records: R,
        size_of: impl Fn(usize, &Annotation) -> (u32, u32),
        mut warnings: Vec<String>,
        parsed: bool,
    ) -> Result<Self>
    where
        R: IntoIterator<Item = Annotation>,
        R::IntoIter: ExactSizeIterator,
    {
        let columns = Columns::from_records(records, size_of, false, parsed)?;
        warnings.extend(columns.unreadable_note());
        if let Some((scores, missing)) = columns.scores_entry() {
            let ids = columns.ids();
            let image_ids = columns.image_ids();
            let id = |i: usize| ids.map_or(0, |ids| ids[i]);
            let image_id = |i: usize| image_ids.map_or(0, |ids| ids[i]);
            if let Some(i) = missing.and_then(|m| m.iter().position(|&m| m)) {
                return Err(Error::InvalidInput(format!(
                    "annotation {i} (id {}, image_id {}) has no score, and other records have \
                     one: give every prediction a score, or none",
                    id(i),
                    image_id(i)
                )));
            }
            if let Some(i) = scores.iter().position(|s| s.is_nan()) {
                return Err(nan_score_error("", i, id(i), image_id(i)));
            }
        }
        Ok(Predictions { columns, warnings })
    }

    /// The predictions of a COCO results file: a JSON array of result
    /// records, or an object whose `annotations` are the results. A polygon
    /// in the file keeps the size `(0, 0)`, since a results file has no
    /// images.
    ///
    /// Scores are optional, as in [`from_records`](Self::from_records): a
    /// file in which no record has a score loads, and the evaluator that
    /// ranks predictions is the one to ask for them.
    ///
    /// # Errors
    ///
    /// The file's I/O and JSON errors, and `Error::InvalidInput` for a NaN
    /// score and for a score on some records only, naming the first record
    /// without one. A `NaN` or `Infinity` token elsewhere is read as `null`,
    /// with a load warning.
    pub fn load(path: &Path) -> Result<Self> {
        // A box-only file as small rows, each a record again only as it
        // becomes columns: the same predictions, without holding 200-byte
        // records.
        use crate::json::{BoxResults, BoxRow};
        let (results, warning) = engine::read_results_rows_file(path, "")?;
        let warnings = warning.into_iter().collect();
        match results {
            BoxResults::Rows(rows) => {
                let records = rows.into_iter().map(BoxRow::into_annotation);
                Self::from_records_sized(records, |_, _| (0, 0), warnings, true)
            }
            BoxResults::Records(records) => {
                Self::from_records_sized(records, |_, _| (0, 0), warnings, true)
            }
        }
    }

    /// [`load`](Self::load) by way of full records, which every file can
    /// take: what `load` is held to.
    #[cfg(test)]
    pub(crate) fn load_records(path: &Path) -> Result<Self> {
        let (records, warning) = engine::read_results_file(path, "")?;
        Self::from_records_sized(records, |_, _| (0, 0), warning.into_iter().collect(), true)
    }

    /// What loading noticed and did not refuse.
    pub fn load_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Which of the fields every record has a written record of these rows
    /// carries: `id` and `image_id` when there is the column, and `iscrowd`
    /// only when it is true, since a results file does not write it. The one
    /// rule for writing predictions, to JSON and to Python dicts alike.
    pub fn record_keys(&self) -> RecordKeys {
        RecordKeys {
            id: self.columns.table.contains(cols::ID),
            image_id: self.columns.table.contains(cols::IMAGE_ID),
            false_iscrowd: false,
        }
    }

    /// Writes the predictions as a COCO results file: the bare list of
    /// records [`to_records`](Self::to_records) gives, each with the fields
    /// it holds and [`record_keys`](Self::record_keys) names. A field a
    /// record lacks is left out, not written as `null`.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` naming the first NaN or infinity among the
    /// columns, which JSON cannot write, and `Error::Io` naming the path
    /// when the file cannot be written. Nothing is written for the first.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.check_writable()?;
        let keys = self.record_keys();
        let records = self.to_records();
        let written: Vec<WrittenRecord<'_>> = records
            .iter()
            .map(|record| WrittenRecord { record, keys })
            .collect();
        crate::report::write_json(&written, path, false)
    }

    /// The score of each prediction, or `None` when the predictions have no
    /// scores.
    pub fn scores(&self) -> Option<&[f64]> {
        self.columns.table.f64_col(cols::SCORE)
    }

    /// The `k` highest-scoring rows of each image, in their original order.
    ///
    /// Equal scores keep the earlier row, and predictions without scores
    /// keep each image's first `k` rows: the rule of
    /// [`COCO::cap_detections_per_image`](crate::COCO::cap_detections_per_image).
    /// Without `image_ids`, the rows are one image's.
    #[must_use]
    pub fn top_k(&self, k: usize) -> Self {
        let keep = self.columns.top_k(k);
        if keep.iter().all(|&k| k) {
            return self.clone();
        }
        Self::with(self, self.columns.keep(&keep))
    }

    /// The rows of every part, in order, as one value. A part with no rows
    /// adds nothing and is not checked.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput`, naming the column, when some parts have a
    /// column and others do not.
    pub fn concat(parts: &[&Predictions]) -> Result<Self> {
        Self::joined(parts, None)
    }

    fn joined(parts: &[&Predictions], image_of: Option<&[u64]>) -> Result<Self> {
        let columns: Vec<&Columns> = parts.iter().map(|p| &p.columns).collect();
        // Every part's warnings once, but for the one about masks that could
        // not be read: that one counts rows, and is said of the joined rows.
        let mut warnings: Vec<String> = Vec::new();
        for part in parts {
            let counted = part.columns.unreadable_note();
            for warning in &part.warnings {
                if Some(warning) != counted.as_ref() && !warnings.contains(warning) {
                    warnings.push(warning.clone());
                }
            }
        }
        let columns = Columns::concat_on(&columns, image_of)?;
        warnings.extend(columns.unreadable_note());
        Ok(Predictions { columns, warnings })
    }

    /// The rows of every part, in order, as one value on the images
    /// `image_of` names: every row of part `i` is on image `image_of[i]`.
    /// What [`DetectionEval::update_images`](crate::DetectionEval::update_images)
    /// reads predictions given image by image through.
    ///
    /// # Errors
    ///
    /// As [`concat`](Self::concat), for every column but `image_ids`.
    pub(crate) fn stacked(parts: &[&Predictions], image_of: &[u64]) -> Result<Self> {
        debug_assert_eq!(parts.len(), image_of.len());
        Self::joined(parts, Some(image_of))
    }

    /// The predictions relabeled by `map`, a list of `(from, to)`:
    /// `Some(to)` gives rows labeled `from` the label `to`, and `None` drops
    /// them. A label `map` does not list stays as it is. When `from` is
    /// listed twice, the later entry is used.
    #[must_use]
    pub fn map_labels(&self, map: &[(u64, Option<u64>)]) -> Self {
        let map: FxHashMap<u64, Option<u64>> = map.iter().copied().collect();
        Self::with(self, self.columns.map_labels(&map))
    }

    /// The predictions as the detection evaluator reads them.
    ///
    /// Predictions that are boxes and scores go as box columns, with or
    /// without ids and areas of their own, which pairing with a ground truth
    /// replaces; any others go as records. Both give the evaluator the same
    /// results set.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` without `image_ids`, which pair a prediction
    /// with its image, and without scores, which rank the predictions.
    /// Predictions with no rows need neither.
    pub fn to_engine(&self) -> Result<engine::Predictions> {
        self.engine(None)
    }

    /// [`to_engine`](Self::to_engine) for predictions that are shared: the
    /// same results set, and predictions with a box and a score on every row
    /// and keypoints beside go as box columns too, with their keypoints lent
    /// from this value, not copied into a record each.
    ///
    /// # Errors
    ///
    /// Those of [`to_engine`](Self::to_engine).
    pub fn to_engine_shared(self: &Arc<Self>) -> Result<engine::Predictions> {
        self.engine(Some(self))
    }

    fn engine(&self, shared: Option<&Arc<Self>>) -> Result<engine::Predictions> {
        let c = &self.columns;
        if self.is_empty() {
            // No rows name no image, with the column or without it.
            return engine::Predictions::checked(Vec::new(), self.warnings.clone());
        }
        let Some(image_ids) = c.image_ids() else {
            return Err(Error::InvalidInput(
                "the predictions have no image_ids: an evaluator pairs each prediction with \
                 its image by id"
                    .into(),
            ));
        };
        let labels = c.labels();
        let crowd = c.crowd();
        let has_keypoints = c.has_any_keypoints();
        let has_masks = c.masks_entry().is_some();
        let posed = shared.filter(|_| has_keypoints || has_masks);
        let only_boxes = self.warnings.is_empty()
            && (!has_masks || posed.is_some())
            && (!c.table.contains(cols::KEYPOINTS) || posed.is_some())
            && !c.table.contains(cols::NUM_KEYPOINTS)
            && !c.table.contains(cols::OBB)
            && !c.table.contains(cols::GROUP_OF)
            && c.extra.is_none()
            && !crowd.contains(&true);
        let masked = shared.filter(|_| {
            self.warnings.is_empty()
                && !c.table.contains(cols::BBOX)
                && !c.table.contains(cols::KEYPOINTS)
                && !c.table.contains(cols::NUM_KEYPOINTS)
                && !c.table.contains(cols::OBB)
                && !c.table.contains(cols::GROUP_OF)
                && c.extra.is_none()
                && !crowd.contains(&true)
                && c.has_segmentation_at(0)
        });
        match (c.boxes_entry(), c.scores_entry()) {
            (None, Some((scores, None))) if masked.is_some() => {
                let dets = engine::MaskResults {
                    image_ids: image_ids.to_vec(),
                    category_ids: labels.to_vec(),
                    scores: scores.to_vec(),
                };
                let source: Arc<dyn DetectionSource> =
                    Arc::<Self>::clone(masked.expect("checked in the guard"));
                Ok(engine::Predictions::masked(dets, source))
            }
            (Some((boxes, None)), Some((scores, None))) if only_boxes => {
                let dets = BoxDetections {
                    image_ids: image_ids.to_vec(),
                    category_ids: labels.to_vec(),
                    boxes: boxes.to_vec(),
                    scores: scores.to_vec(),
                };
                match posed {
                    Some(shared) => {
                        let source: Arc<dyn DetectionSource> = Arc::<Self>::clone(shared);
                        engine::Predictions::posed(dets, source)
                    }
                    None => engine::Predictions::from_boxes(dets, BoxFormat::Xywh),
                }
            }
            _ => engine::Predictions::checked(c.to_records(), self.warnings.clone()),
        }
    }
}

/// Predictions lend an evaluator their keypoints, and give it the records it
/// would have been handed.
impl DetectionSource for Predictions {
    fn records(&self) -> Vec<Annotation> {
        self.columns.to_records()
    }

    fn keypoints(&self, row: usize) -> &[f64] {
        Columns::entry_get(self.columns.keypoints_entry(), row).map_or(&[], Vec::as_slice)
    }

    fn image_id(&self, row: usize) -> u64 {
        self.columns.image_ids().map_or(0, |ids| ids[row])
    }

    fn mask_view(&self, row: usize, h: u32, w: u32) -> Option<MaskView<'_>> {
        self.columns.mask_view_on(row, h, w)
    }

    fn mask_needs_canvas(&self, row: usize) -> bool {
        self.columns.mask_needs_canvas(row)
    }

    fn mask_size(&self, row: usize) -> Option<(u32, u32)> {
        self.columns.mask_size(row)
    }

    fn record(&self, row: usize) -> Annotation {
        self.columns.record_at(row, true)
    }

    fn mask_result(&self, row: usize, known: bool) -> (Option<f64>, Option<[f64; 4]>) {
        let c = &self.columns;
        let area = Columns::entry_get(c.areas_entry(), row).copied();
        let bbox = Columns::entry_get(c.boxes_entry(), row).copied();
        if !known {
            return (area, bbox);
        }
        if c.holds_stored(row)
            && let Some((masks, _)) = c.masks_entry()
        {
            return match (masks.stored_rle(row), bbox) {
                (Some(rle), None) => match rle.area_and_bbox() {
                    Ok((area, bbox)) => (Some(area as f64), Some(bbox)),
                    Err(_) => (area, bbox),
                },
                (Some(rle), Some(bbox)) => (
                    rle.area().map_or(area, |area| Some(area as f64)),
                    Some(bbox),
                ),
                (None, bbox) => (area, bbox),
            };
        }
        let mut record = Annotation {
            area,
            ..self.columns.mask_record(row)
        };
        crate::coco::derive_mask_result(&mut record);
        (record.area, record.bbox)
    }

    fn has_geometry(&self, iou_type: IouType) -> bool {
        let c = &self.columns;
        match iou_type {
            IouType::Bbox => c.table.contains(cols::BBOX),
            IouType::Keypoints => c.has_any_keypoints(),
            IouType::Segm => c.has_segmentation(),
            IouType::Obb => false,
        }
    }
}

/// What is written for a [`Predictions`]: its records, and what records do
/// not hold.
#[derive(Deserialize)]
struct PredictionsRepr {
    records: Vec<Annotation>,
    /// Whether there is an `image_ids` column; records always carry the field.
    image_ids: bool,
    /// `(row, h, w)` for each polygon or box segmentation drawn on a canvas
    /// other than 0×0.
    sizes: Vec<(usize, u32, u32)>,
    #[serde(default)]
    warnings: Vec<String>,
    /// The optional columns there are, written when there are no rows:
    /// records hold a column only through their rows.
    #[serde(default)]
    columns: Vec<String>,
    /// Seam 1 / open columns outside `types::Annotation` fields.
    #[serde(default)]
    extra_columns: BTreeMap<String, ColumnEntry>,
}

/// The `columns` a repr carries for `columns`: its names when it has no rows.
fn empty_columns(columns: &Columns) -> Vec<String> {
    if columns.len() == 0 {
        columns.column_names()
    } else {
        Vec::new()
    }
}

/// `(row, h, w)` for each polygon or box segmentation of `records` that
/// `masks` draws on a canvas other than 0×0.
fn canvas_sizes(records: &[Annotation], masks: Option<&Masks>) -> Vec<(usize, u32, u32)> {
    records
        .iter()
        .enumerate()
        .filter_map(|(row, record)| match record.segmentation {
            Some(
                Segmentation::Polygon(_) | Segmentation::PolygonText(_) | Segmentation::Rect(_),
            ) => {
                let (h, w) = masks?.size(row)?;
                ((h, w) != (0, 0)).then_some((row, h, w))
            }
            _ => None,
        })
        .collect()
}

/// The canvas of each row, from the `(row, h, w)` list [`canvas_sizes`]
/// wrote; `(0, 0)` for a row it does not list.
fn canvas_of(sizes: &[(usize, u32, u32)]) -> impl Fn(usize, &Annotation) -> (u32, u32) {
    let sizes: FxHashMap<usize, (u32, u32)> =
        sizes.iter().map(|&(row, h, w)| (row, (h, w))).collect();
    move |row, _| sizes.get(&row).copied().unwrap_or((0, 0))
}

/// Metadata carried beside `Annotations`' `ColumnTable`.
pub(crate) struct ColumnsMeta {
    mask_originals: Vec<(usize, Segmentation)>,
    mask_reasons: Vec<(usize, String)>,
    extra: Option<Vec<Extra>>,
}

#[derive(Serialize)]
struct PredictionsWriteRepr<'a> {
    records: Vec<Annotation>,
    image_ids: bool,
    sizes: Vec<(usize, u32, u32)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    columns: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    extra_columns: BTreeMap<&'a str, &'a ColumnEntry>,
}

impl Serialize for Predictions {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.columns
            .check_json()
            .map_err(serde::ser::Error::custom)?;
        let records = self.to_records();
        let sizes = canvas_sizes(&records, self.masks());
        PredictionsWriteRepr {
            records,
            image_ids: self.columns.table.contains(cols::IMAGE_ID),
            sizes,
            warnings: self.warnings.clone(),
            columns: empty_columns(&self.columns),
            extra_columns: self.columns.extra_columns_ref(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Predictions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let repr = PredictionsRepr::deserialize(deserializer)?;
        let size_of = canvas_of(&repr.sizes);
        let mut predictions =
            Predictions::from_records_sized(repr.records, size_of, Vec::new(), false)
                .map_err(serde::de::Error::custom)?;
        // The warnings of the load, which already say what reading the
        // records again would.
        predictions.warnings = repr.warnings;
        {
            let table = Arc::make_mut(&mut predictions.columns.table);
            if !repr.image_ids {
                table.remove(cols::IMAGE_ID);
            }
        }
        predictions.columns.restore_empty_columns(&repr.columns);
        {
            let table = Arc::make_mut(&mut predictions.columns.table);
            for (name, entry) in repr.extra_columns {
                table
                    .insert(name, entry)
                    .map_err(serde::de::Error::custom)?;
            }
        }
        Ok(predictions)
    }
}

/// What is written for an [`Annotations`]: its records, and what records do
/// not hold.
#[derive(Deserialize)]
struct AnnotationsRepr {
    records: Vec<Annotation>,
    /// Whether there is an `image_ids` column; records always carry the field.
    image_ids: bool,
    /// Whether there is an `ids` column; records always carry the field.
    ids: bool,
    /// `(row, h, w)` for each polygon or box segmentation drawn on a canvas
    /// other than 0×0.
    sizes: Vec<(usize, u32, u32)>,
    /// As [`PredictionsRepr`]'s.
    #[serde(default)]
    columns: Vec<String>,
    /// Seam 1 / open columns outside `types::Annotation` fields.
    #[serde(default)]
    extra_columns: BTreeMap<String, ColumnEntry>,
}

#[derive(Serialize)]
struct AnnotationsWriteRepr<'a> {
    records: Vec<Annotation>,
    image_ids: bool,
    ids: bool,
    sizes: Vec<(usize, u32, u32)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    columns: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    extra_columns: BTreeMap<&'a str, &'a ColumnEntry>,
}

impl Serialize for Annotations {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.check_json().map_err(serde::ser::Error::custom)?;
        let records = self.to_records();
        let sizes = canvas_sizes(&records, self.masks());
        AnnotationsWriteRepr {
            records,
            image_ids: self.columns.table.contains(cols::IMAGE_ID),
            ids: self.columns.table.contains(cols::ID),
            sizes,
            columns: empty_columns(&self.columns),
            extra_columns: self.columns.extra_columns_ref(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Annotations {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let repr = AnnotationsRepr::deserialize(deserializer)?;
        let mut columns = Columns::from_records(repr.records, canvas_of(&repr.sizes), true, false)
            .map_err(serde::de::Error::custom)?;
        {
            let table = Arc::make_mut(&mut columns.table);
            if !repr.image_ids {
                table.remove(cols::IMAGE_ID);
            }
            if !repr.ids {
                table.remove(cols::ID);
            }
        }
        columns.restore_empty_columns(&repr.columns);
        {
            let table = Arc::make_mut(&mut columns.table);
            for (name, entry) in repr.extra_columns {
                table
                    .insert(name, entry)
                    .map_err(serde::de::Error::custom)?;
            }
        }
        Ok(Annotations { columns })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::Predictions;

    /// `n` box records, each spelled by `record(i)`, as a results file.
    fn file(
        dir: &tempfile::TempDir,
        name: &str,
        n: usize,
        record: impl Fn(usize) -> String,
    ) -> std::path::PathBuf {
        let body: Vec<String> = (0..n).map(record).collect();
        let path = dir.path().join(name);
        std::fs::write(&path, format!("[{}]", body.join(", "))).unwrap();
        path
    }

    fn outcome(p: Result<Predictions, crate::error::Error>) -> String {
        match p {
            Ok(p) => format!("{p:?}"),
            Err(e) => format!("error: {e}"),
        }
    }

    /// A file of small rows loads to the predictions its full records give,
    /// warnings and errors included, whatever else the file holds: the rows
    /// are a shortcut, never a different reading. 3000 records, so the
    /// parallel stream cuts the file.
    #[test]
    fn rows_load_what_records_load() {
        let dir = tempfile::tempdir().unwrap();
        let plain = |i: usize| {
            format!(
                r#"{{"image_id": {}, "category_id": {}, "bbox": [{}.25, 2, 3.5, 4], "score": 0.{}}}"#,
                i % 7 + 1,
                i % 3 + 1,
                i,
                i % 97 + 1
            )
        };
        let seg = r#""segmentation": {"size": [4, 4], "counts": "04"}"#;
        type Spelling = Box<dyn Fn(usize) -> String>;
        let cases: Vec<(&str, Spelling)> = vec![
            ("plain", Box::new(plain)),
            (
                "ids",
                Box::new(move |i| plain(i).replacen('{', &format!(r#"{{"id": {}, "#, i + 1), 1)),
            ),
            (
                "areas and crowd",
                Box::new(move |i| {
                    plain(i).replacen(
                        '{',
                        &format!(r#"{{"area": {i}.5, "iscrowd": {}, "#, i % 2),
                        1,
                    )
                }),
            ),
            (
                "no scores",
                Box::new(|i| {
                    format!(r#"{{"image_id": 1, "category_id": 1, "bbox": [{i}, 2, 3, 4]}}"#)
                }),
            ),
            (
                "some scores",
                Box::new(move |i| {
                    if i == 2000 {
                        plain(i)
                            .replace(r#", "score": 0.1"#, "")
                            .replace(r#", "score": 0.2"#, "")
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "null box",
                Box::new(move |i| {
                    if i % 5 == 0 {
                        plain(i).replace(&format!("[{i}.25, 2, 3.5, 4]"), "null")
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "NaN box",
                Box::new(move |i| {
                    if i == 1500 {
                        plain(i).replace("3.5", "NaN")
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "NaN score",
                Box::new(move |i| {
                    if i == 2500 {
                        r#"{"image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4], "score": NaN}"#
                            .to_string()
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "mask later",
                Box::new(move |i| {
                    if i == 2900 {
                        plain(i).replacen('{', &format!("{{{seg}, "), 1)
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "mask first",
                Box::new(move |i| {
                    if i == 0 {
                        plain(i).replacen('{', &format!("{{{seg}, "), 1)
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "extra key later",
                Box::new(move |i| {
                    if i == 1700 {
                        plain(i).replacen('{', r#"{"note": "x", "#, 1)
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "keypoints later",
                Box::new(move |i| {
                    if i == 1800 {
                        plain(i).replacen('{', r#"{"keypoints": [1, 2, 2], "#, 1)
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "bad record later",
                Box::new(move |i| {
                    if i == 2200 {
                        plain(i).replace("0.", "0..")
                    } else {
                        plain(i)
                    }
                }),
            ),
            (
                "unknown image id kind",
                Box::new(move |i| {
                    if i == 2300 {
                        plain(i).replace("\"image_id\": ", "\"image_id\": -")
                    } else {
                        plain(i)
                    }
                }),
            ),
        ];
        let mut rows_taken = 0;
        for (name, record) in &cases {
            let path = file(&dir, name, 3000, record);
            let rows = crate::predictions::read_results_rows_file(&path, "")
                .map_or(true, |(r, _)| matches!(r, crate::json::BoxResults::Rows(_)));
            rows_taken += usize::from(rows);
            assert_eq!(
                outcome(Predictions::load(&path)),
                outcome(Predictions::load_records(&path)),
                "{name}"
            );
        }
        // The shortcut ran, and was turned down, or the test proves nothing.
        assert!(rows_taken >= 6 && rows_taken < cases.len(), "{rows_taken}");
        for text in [
            "[]",
            "  [ ]  ",
            "[{}]",
            "{\"annotations\": []}",
            "[1]",
            "",
            "[{\"image_id\": 1",
        ] {
            let path = dir.path().join("small.json");
            std::fs::write(&path, text).unwrap();
            assert_eq!(
                outcome(Predictions::load(&path)),
                outcome(Predictions::load_records(&path)),
                "{text}"
            );
        }
    }
}
