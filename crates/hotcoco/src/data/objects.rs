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
//! | `labels`, `crowd` | Always present. `labels` are 0 where [`has_labels`] says there are none. |
//! | `image_ids`, `ids`, `scores` | Present for every row, or absent. |
//! | boxes, masks, areas, keypoints, `num_keypoints`, oriented boxes, `group_of` | Absent, or present with some rows marked missing. |
//! | `track_ids`, `sequence_ids`, `frame_ids`, `visibility`, `ignore` | As above. The columns of a video. |
//!
//! [`has_labels`]: Predictions::has_labels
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
//! [`types::Annotation`] records are the file
//! format. `from_records` followed by `to_records` gives back the records it
//! was given: the same order, the same fields present or absent on each row,
//! the same unknown keys, and each segmentation in the form it had.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::masks::{FileMasks, Masks};
use super::video::{VideoFields, by_frame};
use crate::coco::{DetectionSource, NAN_SCORE_WHY, nan_score_error, no_labels};
use crate::error::{Error, Result};
use crate::id_names::{IdNames, reading};
use crate::mask::MaskView;
use crate::params::IouType;
use crate::predictions::{self as engine, BoxDetections, BoxFormat};
use crate::primitives::greedy::descending_score_key;
use crate::primitives::sim::{self, ForkSafe, worth_parallel};
use crate::table::{BoxColumn, FlagFields, GtFlags};
use crate::table::{TrackClasses, TrackRow};
use crate::types::{self, Annotation, Extra, Lacking, Segmentation, frame_key};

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

/// An [`Annotation`] record written with the fields `keys` names and its ids
/// as `names` has them: what the record's own `Serialize` writes under
/// [`RecordKeys::ALL`], when every id is a number.
#[derive(Debug, Clone, Copy)]
pub(super) struct WrittenRecord<'a> {
    pub(super) record: &'a Annotation,
    pub(super) keys: RecordKeys,
    /// Whether the rows have labels, which `category_id` holds.
    pub(super) labeled: bool,
    pub(super) names: &'a IdNames,
}

impl Serialize for WrittenRecord<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let keys = types::WrittenFields {
            id: self.keys.id,
            lacking: Lacking {
                labels: !self.labeled,
                image_ids: !self.keys.image_id,
            },
            false_iscrowd: self.keys.false_iscrowd,
        };
        self.record.serialize_fields(keys, self.names, serializer)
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

/// An optional column: a value per row and, when some rows have none, a flag
/// per row. `missing` is `None` when every row has a value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Sparse<T> {
    values: Vec<T>,
    missing: Option<Vec<bool>>,
}

impl<T: Clone + Default> Sparse<T> {
    pub(super) fn full(values: Vec<T>) -> Self {
        Sparse {
            values,
            missing: None,
        }
    }

    /// The column of one `Option` per row, or `None` when no row has a value.
    pub(super) fn of_rows(rows: impl ExactSizeIterator<Item = Option<T>>) -> Option<Self> {
        let mut column = Fill::new(rows.len());
        rows.for_each(|value| column.push(value));
        column.finish()
    }

    /// A column of `rows` rows, none with a value.
    fn absent(rows: usize) -> Self {
        Sparse {
            values: vec![T::default(); rows],
            missing: (rows > 0).then(|| vec![true; rows]),
        }
    }

    /// The values there are, without the rows that have none.
    fn present(&self) -> impl Iterator<Item = &T> {
        (0..self.values.len()).filter_map(|i| self.get(i))
    }

    fn view(&self) -> Column<'_, T> {
        Column {
            values: &self.values,
            missing: self.missing.as_deref(),
        }
    }

    fn get(&self, i: usize) -> Option<&T> {
        self.view().get(i)
    }

    /// The rows at `rows`, which the caller has checked are in range.
    fn take(&self, rows: &[usize]) -> Self {
        Sparse {
            values: take(&self.values, rows),
            missing: self
                .missing
                .as_ref()
                .map(|m| take(m, rows))
                .filter(|m| m.contains(&true)),
        }
    }

    fn concat(parts: &[&Self]) -> Self {
        let flags: Vec<_> = parts
            .iter()
            .map(|p| (p.missing.as_ref(), p.values.len()))
            .collect();
        Sparse {
            values: parts
                .iter()
                .flat_map(|p| p.values.iter().cloned())
                .collect(),
            missing: join_missing(&flags),
        }
    }
}

/// Whether two optional columns of `rows` rows hold the same values: a row
/// with no value equals only a row with none, so a column that is absent
/// equals one whose every row is missing.
fn same_column<T: PartialEq>(a: Option<&Sparse<T>>, b: Option<&Sparse<T>>, rows: usize) -> bool {
    fn at<T>(column: Option<&Sparse<T>>, i: usize) -> Option<&T> {
        let column = column?;
        let missing = column.missing.as_ref().is_some_and(|m| m[i]);
        if missing { None } else { column.values.get(i) }
    }
    (0..rows).all(|i| at(a, i) == at(b, i))
}

/// Builds a [`Sparse`] from one `Option` per row, allocating nothing until
/// the first row that has a value.
pub(super) struct Fill<T> {
    n: usize,
    /// How many rows there will be, reserved when the first value arrives.
    rows: usize,
    values: Vec<T>,
    missing: Vec<bool>,
}

impl<T: Clone + Default> Fill<T> {
    /// A builder of a column of `rows` rows.
    pub(super) fn new(rows: usize) -> Self {
        Fill {
            n: 0,
            rows,
            values: Vec::new(),
            missing: Vec::new(),
        }
    }

    pub(super) fn push(&mut self, value: Option<T>) {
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

    /// The column, or `None` when no row had a value.
    pub(super) fn finish(self) -> Option<Sparse<T>> {
        if self.values.is_empty() {
            return None;
        }
        Some(Sparse {
            values: self.values,
            missing: (!self.missing.is_empty()).then_some(self.missing),
        })
    }
}

/// `values` at `rows`, which the caller has checked are in range.
fn take<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&i| values[i].clone()).collect()
}

/// The missing flags of parts laid end to end, each given as its flags and
/// its length. `None` when no part has a missing row.
fn join_missing(parts: &[(Option<&Vec<bool>>, usize)]) -> Option<Vec<bool>> {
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

/// The mask column: the batch, which rows have no mask, and the
/// segmentations the batch would not write back as they were read.
#[derive(Debug, Clone)]
struct MaskColumn {
    masks: Masks,
    /// The rows with no mask in `masks`: the record had no segmentation, or
    /// had one that could not be read.
    missing: Option<Vec<bool>>,
    /// The rows of `missing` whose record has a segmentation that could not
    /// be read. `None` when there is no such row.
    unreadable: Option<Vec<bool>>,
    /// `(row, segmentation)` in row order, for each row whose record held an
    /// uncompressed RLE, runs that stop short of the canvas, a `counts`
    /// string that is not the one the encoder writes for the canonical runs,
    /// or a segmentation that could not be read. [`Masks`] hands the first
    /// three back as a canonical, compressed RLE and has no mask for the
    /// last; the record keeps its own.
    originals: Vec<(usize, Segmentation)>,
    /// `(row, why)` in row order, for each row of `unreadable`: what the
    /// check [`Masks`] makes said of its segmentation.
    reasons: Vec<(usize, String)>,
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

/// The flags at `rows`, or `None` when none of them is set.
fn take_flags(flags: Option<&Vec<bool>>, rows: &[usize]) -> Option<Vec<bool>> {
    flags
        .map(|flags| take(flags, rows))
        .filter(|flags| flags.contains(&true))
}

/// The same masks, row for row: a row with no mask equals only a row with
/// none, and the form a mask arrived in does not matter, as for [`Masks`].
/// Two segmentations that could not be read are both rows with no mask.
impl PartialEq for MaskColumn {
    fn eq(&self, other: &Self) -> bool {
        let flag = |flags: &Option<Vec<bool>>, i: usize| flags.as_ref().is_some_and(|f| f[i]);
        self.masks.len() == other.masks.len()
            && (0..self.masks.len()).all(|i| flag(&self.missing, i) == flag(&other.missing, i))
            && self.masks == other.masks
    }
}

impl MaskColumn {
    /// Whether row `row`'s record holds the batch's own mask: the row has a
    /// mask, and no segmentation was kept for it as it was given.
    fn holds_stored(&self, row: usize) -> bool {
        let missing =
            (self.missing.as_ref()).is_some_and(|missing| missing.get(row) == Some(&true));
        !missing
            && (self.originals)
                .binary_search_by_key(&row, |(row, _)| *row)
                .is_err()
    }

    /// Whether row `row`'s record has a segmentation.
    fn has_segmentation_at(&self, row: usize) -> bool {
        let missing =
            (self.missing.as_ref()).is_some_and(|missing| missing.get(row) == Some(&true));
        row < self.masks.len()
            && (!missing
                || (self.originals)
                    .binary_search_by_key(&row, |(row, _)| *row)
                    .is_ok())
    }

    /// Whether any row's record has a segmentation.
    fn any_segmentation(&self) -> bool {
        !self.originals.is_empty()
            || self
                .missing
                .as_ref()
                .map_or(!self.masks.is_empty(), |missing| missing.contains(&false))
    }

    /// Row `row`'s segmentation as its record held it, `None` for a row with
    /// no mask.
    fn segmentation(&self, row: usize) -> Option<Segmentation> {
        // In row order, a row once.
        if let Ok(at) = self.originals.binary_search_by_key(&row, |(row, _)| *row) {
            return Some(self.originals[at].1.clone());
        }
        let missing = self.missing.as_ref().and_then(|missing| missing.get(row));
        if missing == Some(&true) {
            return None;
        }
        self.masks.segmentation(row)
    }

    fn take(&self, rows: &[usize]) -> Result<Self> {
        Ok(MaskColumn {
            masks: self.masks.select(rows)?,
            missing: take_flags(self.missing.as_ref(), rows),
            unreadable: take_flags(self.unreadable.as_ref(), rows),
            originals: take_tagged(&self.originals, rows),
            reasons: take_tagged(&self.reasons, rows),
        })
    }

    fn concat(parts: &[&Self]) -> Self {
        let batches: Vec<&Masks> = parts.iter().map(|p| &p.masks).collect();
        let flags: Vec<_> = parts
            .iter()
            .map(|p| (p.missing.as_ref(), p.masks.len()))
            .collect();
        let unreadable: Vec<_> = parts
            .iter()
            .map(|p| (p.unreadable.as_ref(), p.masks.len()))
            .collect();
        let mut originals = Vec::new();
        let mut reasons = Vec::new();
        let mut offset = 0;
        for part in parts {
            originals.extend(part.originals.iter().map(|(r, s)| (r + offset, s.clone())));
            reasons.extend(part.reasons.iter().map(|(r, s)| (r + offset, s.clone())));
            offset += part.masks.len();
        }
        MaskColumn {
            masks: Masks::concat(&batches),
            missing: join_missing(&flags),
            unreadable: join_missing(&unreadable),
            originals,
            reasons,
        }
    }
}

/// The columns [`Annotations`] and [`Predictions`] share.
#[derive(Debug, Clone, Default)]
struct Columns {
    /// The texts of the labels, image ids, and ids that were text, and maybe
    /// of others: the rows of a dataset share the dataset's.
    names: IdNames,
    /// All 0 when `unlabeled`.
    labels: Vec<u64>,
    /// Whether the objects have no labels, as a tracker's of one class.
    unlabeled: bool,
    crowd: Vec<bool>,
    image_ids: Option<Vec<u64>>,
    ids: Option<Vec<u64>>,
    /// Full on a `Predictions`. On `Annotations` it has no accessor and only
    /// carries a `score` that annotation records held back to the records.
    scores: Option<Sparse<f64>>,
    boxes: Option<Sparse<[f64; 4]>>,
    masks: Option<MaskColumn>,
    areas: Option<Sparse<f64>>,
    keypoints: Option<Sparse<Vec<f64>>>,
    num_keypoints: Option<Sparse<u32>>,
    obbs: Option<Sparse<[f64; 5]>>,
    group_of: Option<Sparse<bool>>,
    track_ids: Option<Sparse<u64>>,
    /// The sequence and the frame each object is in. On `Predictions`, they
    /// name its image in place of `image_ids`; on the `Annotations` of a
    /// dataset, they are read from the images.
    sequence_ids: Option<Sparse<u64>>,
    frame_ids: Option<Sparse<u64>>,
    /// `Annotations` only, as `ignore` is.
    visibility: Option<Sparse<f64>>,
    ignore: Option<Sparse<bool>>,
    /// `None` when no row has an unknown key.
    extra: Option<Vec<Extra>>,
}

/// The same objects: every column the same, row for row. A column neither
/// side has a value in is the same absent or empty, and a NaN equals
/// nothing, itself included.
impl PartialEq for Columns {
    fn eq(&self, other: &Self) -> bool {
        let rows = self.labels.len();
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
        self.labels == other.labels
            && self.unlabeled == other.unlabeled
            && self.crowd == other.crowd
            && self.image_ids == other.image_ids
            && self.ids == other.ids
            && same_column(self.scores.as_ref(), other.scores.as_ref(), rows)
            && same_column(self.boxes.as_ref(), other.boxes.as_ref(), rows)
            && same_column(self.areas.as_ref(), other.areas.as_ref(), rows)
            && same_column(self.keypoints.as_ref(), other.keypoints.as_ref(), rows)
            && same_column(
                self.num_keypoints.as_ref(),
                other.num_keypoints.as_ref(),
                rows,
            )
            && same_column(self.obbs.as_ref(), other.obbs.as_ref(), rows)
            && same_column(self.group_of.as_ref(), other.group_of.as_ref(), rows)
            && same_column(self.track_ids.as_ref(), other.track_ids.as_ref(), rows)
            && same_column(
                self.sequence_ids.as_ref(),
                other.sequence_ids.as_ref(),
                rows,
            )
            && same_column(self.frame_ids.as_ref(), other.frame_ids.as_ref(), rows)
            && same_column(self.visibility.as_ref(), other.visibility.as_ref(), rows)
            && same_column(self.ignore.as_ref(), other.ignore.as_ref(), rows)
            && match (&self.masks, &other.masks) {
                (Some(a), Some(b)) => a == b,
                (None, None) => true,
                (Some(only), None) | (None, Some(only)) => !only.any_segmentation(),
            }
            && (0..rows).all(extra)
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Annotations,
    Predictions,
}

impl Columns {
    fn len(&self) -> usize {
        self.labels.len()
    }

    /// The columns of `records`. `size_of(row, record)` is the `(h, w)` a
    /// polygon or box segmentation is drawn on; an RLE carries its own. For
    /// `Predictions`, records whose ids are all 0, as a results file's are,
    /// give no `ids` column. `lacking` says which of the fields every record
    /// has these were read without.
    ///
    /// [`unreadable_note`](Self::unreadable_note) is the load warning about
    /// segmentations that could not be read, when there are any. `parsed`
    /// says the records were read from JSON, whose reader refuses a number
    /// that is not finite (see `read_file_mask`). `names` has the texts of the
    /// records' ids.
    fn from_records<R>(
        records: R,
        names: IdNames,
        size_of: impl Fn(usize, &Annotation) -> (u32, u32),
        (role, lacking): (Role, Lacking),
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
        let mut video = VideoFields::new(n, role, lacking, names);
        let mut extra: Vec<Extra> = Vec::new();
        let mut segmentations: Vec<(Segmentation, u32, u32)> = Vec::new();
        let mut mask_missing: Vec<bool> = Vec::new();

        for (row, mut record) in records.enumerate() {
            match record.segmentation.take() {
                Some(segmentation) => {
                    if segmentations.is_empty() {
                        // The first mask: every row from here on has an
                        // entry, a placeholder where it has none.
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
            let kept = video.push(row, std::mem::take(&mut record.extra))?;
            if !kept.is_empty() {
                if extra.len() < row {
                    extra.resize(row, Extra::new());
                }
                extra.push(kept);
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

        let masks = if segmentations.is_empty() {
            None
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
            Some(MaskColumn {
                masks,
                missing: (!mask_missing.is_empty()).then_some(mask_missing),
                unreadable: (!unreadable.is_empty()).then_some(unreadable),
                originals,
                reasons,
            })
        };
        let ids = (role == Role::Annotations || ids.iter().any(|&id| id != 0)).then_some(ids);
        let columns = Columns {
            names: video.names,
            labels,
            unlabeled: lacking.labels,
            crowd,
            image_ids: (!lacking.image_ids).then_some(image_ids),
            ids,
            scores: scores.finish(),
            boxes: boxes.finish(),
            masks,
            areas: areas.finish(),
            keypoints: keypoints.finish(),
            num_keypoints: num_keypoints.finish(),
            obbs: obbs.finish(),
            group_of: group_of.finish(),
            track_ids: video.track_ids.finish(),
            sequence_ids: video.sequence_ids.finish(),
            frame_ids: video.frame_ids.finish(),
            visibility: video.visibility.finish(),
            ignore: video.ignore.finish(),
            extra: (!extra.is_empty()).then_some(extra),
        };
        columns.check_id_kinds()?;
        Ok(columns)
    }

    /// An error for a column of ids that are not all numbers or all text.
    fn check_id_kinds(&self) -> Result<()> {
        let column = |ids: &Option<Vec<u64>>| ids.clone().unwrap_or_default();
        if self.names.is_empty() {
            return Ok(());
        }
        self.names
            .check_one_kind("the labels", self.labels.iter().copied())?;
        self.names
            .check_one_kind("the image ids", column(&self.image_ids))?;
        self.names
            .check_one_kind("the annotation ids", column(&self.ids))?;
        for (what, ids) in [
            ("the track ids", &self.track_ids),
            ("the sequence ids", &self.sequence_ids),
        ] {
            if let Some(ids) = ids {
                self.names.check_one_kind(what, ids.present().copied())?;
            }
        }
        Ok(())
    }

    /// Every id of these rows, of any kind.
    fn every_id(&self) -> impl Iterator<Item = u64> + '_ {
        let listed = [self.image_ids.as_ref(), self.ids.as_ref()];
        let listed = listed.into_iter().flatten().flatten().chain(&self.labels);
        let sparse = [self.track_ids.as_ref(), self.sequence_ids.as_ref()];
        let sparse = sparse.into_iter().flatten().flat_map(Sparse::present);
        listed.chain(sparse).copied()
    }

    /// The texts these rows use, and no others: what they are pickled with.
    fn own_names(&self) -> IdNames {
        self.names.only(self.every_id())
    }

    /// The load warning about the rows whose segmentation could not be read
    /// as a mask: how many there are among these rows, and the first. `None`
    /// when there is no such row.
    fn unreadable_note(&self) -> Option<String> {
        let reasons = &self.masks.as_ref()?.reasons;
        let (row, reason) = reasons.first()?;
        Some(format!(
            "{} segmentation(s) could not be read as a mask (first: annotation {row} \
             (id {}, image_id {}): {reason}). Each record keeps its segmentation as given, \
             and its row has no mask.",
            reasons.len(),
            self.names
                .show(self.ids.as_ref().map_or(0, |ids| ids[*row])),
            self.names
                .show(self.image_ids.as_ref().map_or(0, |ids| ids[*row])),
        ))
    }

    /// Whether these rows have the column a run of `iou_type` reads.
    fn has_geometry(&self, iou_type: IouType) -> bool {
        match iou_type {
            IouType::Bbox => self.boxes.is_some(),
            IouType::Segm => self.masks.is_some(),
            IouType::Keypoints => self.keypoints.is_some(),
            IouType::Obb => self.obbs.is_some(),
        }
    }

    /// The names of the optional columns there are, for a value with no rows
    /// to say so in its serialized form: records hold a column only through
    /// their rows.
    fn column_names(&self) -> Vec<String> {
        let has = [
            ("scores", self.scores.is_some()),
            ("boxes", self.boxes.is_some()),
            ("masks", self.masks.is_some()),
            ("areas", self.areas.is_some()),
            ("keypoints", self.keypoints.is_some()),
            ("num_keypoints", self.num_keypoints.is_some()),
            ("obbs", self.obbs.is_some()),
            ("group_of", self.group_of.is_some()),
            ("track_ids", self.track_ids.is_some()),
            ("sequence_ids", self.sequence_ids.is_some()),
            ("frame_ids", self.frame_ids.is_some()),
            ("visibility", self.visibility.is_some()),
            ("ignore", self.ignore.is_some()),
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
        fn empty<T: Clone + Default>() -> Sparse<T> {
            Sparse::full(Vec::new())
        }
        for name in names {
            match name.as_str() {
                "scores" => self.scores = Some(empty()),
                "boxes" => self.boxes = Some(empty()),
                "masks" => {
                    self.masks = Some(MaskColumn {
                        masks: Masks::default(),
                        missing: None,
                        unreadable: None,
                        originals: Vec::new(),
                        reasons: Vec::new(),
                    });
                }
                "areas" => self.areas = Some(empty()),
                "keypoints" => self.keypoints = Some(empty()),
                "num_keypoints" => self.num_keypoints = Some(empty()),
                "obbs" => self.obbs = Some(empty()),
                "group_of" => self.group_of = Some(empty()),
                "track_ids" => self.track_ids = Some(empty()),
                "sequence_ids" => self.sequence_ids = Some(empty()),
                "frame_ids" => self.frame_ids = Some(empty()),
                "visibility" => self.visibility = Some(empty()),
                "ignore" => self.ignore = Some(empty()),
                _ => {}
            }
        }
    }

    fn from_columns(columns: ObjectColumns, role: Role) -> Result<Self> {
        let ObjectColumns {
            id_names: names,
            image_ids,
            labels,
            unlabeled,
            boxes,
            masks,
            scores,
            crowd,
            areas,
            keypoints,
            group_of,
            track_ids,
            sequence_ids,
            frame_ids,
            visibility,
            ignore,
        } = columns;
        let lens = [
            ("labels", (!unlabeled).then_some(labels.len())),
            ("image_ids", image_ids.as_ref().map(Vec::len)),
            ("boxes", boxes.as_ref().map(|(b, _)| b.len())),
            ("masks", masks.as_ref().map(Masks::len)),
            ("scores", scores.as_ref().map(Vec::len)),
            ("crowd", crowd.as_ref().map(Vec::len)),
            ("areas", areas.as_ref().map(Vec::len)),
            ("keypoints", keypoints.as_ref().map(Vec::len)),
            ("group_of", group_of.as_ref().map(Vec::len)),
            ("track_ids", track_ids.as_ref().map(Vec::len)),
            ("sequence_ids", sequence_ids.as_ref().map(Vec::len)),
            ("frame_ids", frame_ids.as_ref().map(Vec::len)),
            ("visibility", visibility.as_ref().map(Vec::len)),
            ("ignore", ignore.as_ref().map(Vec::len)),
        ];
        // The labels say how many objects there are, and without them the
        // first column there is.
        let mut lens = lens.iter().filter_map(|&(name, len)| Some((name, len?)));
        let Some((first, n)) = lens.next() else {
            return Err(Error::InvalidInput(
                "objects without labels need another column, which says how many there are".into(),
            ));
        };
        if let Some((name, len)) = lens.find(|&(_, len)| len != n) {
            return Err(Error::InvalidInput(format!(
                "{name} has {len} entries and {first} has {n}: every column needs one \
                 entry per object"
            )));
        }
        by_frame(
            role,
            image_ids.is_some(),
            sequence_ids.is_some(),
            frame_ids.is_some(),
        )?;
        if role == Role::Predictions && (visibility.is_some() || ignore.is_some()) {
            return Err(Error::InvalidInput(
                "predictions have no visibility and no ignore: both belong to Annotations".into(),
            ));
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
                    .map(|ids| format!(" (image_id {})", names.show(ids[i])))
                    .unwrap_or_default();
                return Err(Error::InvalidInput(format!(
                    "detection {i}{on} has a NaN score. {NAN_SCORE_WHY}"
                )));
            }
        }
        let boxes = boxes.map(|(mut boxes, format)| {
            if format != BoxFormat::Xywh {
                for b in &mut boxes {
                    *b = format.to_xywh(*b);
                }
            }
            Sparse::full(boxes)
        });
        let columns = Columns {
            names,
            crowd: crowd.unwrap_or_else(|| vec![false; n]),
            labels: if unlabeled { vec![0; n] } else { labels },
            unlabeled,
            image_ids,
            ids: None,
            scores: scores.map(Sparse::full),
            boxes,
            masks: masks.map(|masks| MaskColumn {
                masks,
                missing: None,
                unreadable: None,
                originals: Vec::new(),
                reasons: Vec::new(),
            }),
            areas: areas.map(Sparse::full),
            keypoints: keypoints.map(Sparse::full),
            num_keypoints: None,
            obbs: None,
            group_of: group_of.map(Sparse::full),
            track_ids: track_ids.map(Sparse::full),
            sequence_ids: sequence_ids.map(Sparse::full),
            frame_ids: frame_ids.map(Sparse::full),
            visibility: visibility.map(Sparse::full),
            ignore: ignore.map(Sparse::full),
            extra: None,
        };
        columns.check_id_kinds()?;
        Ok(columns)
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
        let column = self.masks.as_ref().filter(|_| masks);
        Annotation {
            id: self.ids.as_ref().map_or(0, |ids| ids[i]),
            image_id: self.image_ids.as_ref().map_or(0, |ids| ids[i]),
            category_id: self.labels[i],
            bbox: self.boxes.as_ref().and_then(|c| c.get(i).copied()),
            area: self.areas.as_ref().and_then(|c| c.get(i).copied()),
            segmentation: column.and_then(|masks| masks.segmentation(i)),
            iscrowd: self.crowd[i],
            keypoints: self.keypoints.as_ref().and_then(|c| c.get(i).cloned()),
            num_keypoints: self.num_keypoints.as_ref().and_then(|c| c.get(i).copied()),
            obb: self
                .obbs
                .as_ref()
                .and_then(|c| c.get(i))
                .map(|obb| Box::new(*obb)),
            score: self.scores.as_ref().and_then(|c| c.get(i).copied()),
            is_group_of: self.group_of.as_ref().and_then(|c| c.get(i).copied()),
            extra: self.extra_at(i),
        }
    }

    /// The keys outside the COCO schema of row `i`'s record: those its
    /// columns were read from, then the unknown ones. Where a row names its
    /// image by id, the image says which sequence and frame it is.
    fn extra_at(&self, i: usize) -> Extra {
        fn at<T: Copy + Default>(column: Option<&Sparse<T>>, i: usize) -> Option<T> {
            column?.get(i).copied()
        }
        let unknown = self.extra.as_ref().map(|rows| &rows[i]);
        let id = |id: u64| match self.names.text(id) {
            Some(text) => serde_json::Value::from(text),
            None => serde_json::Value::from(id),
        };
        let framed = self.image_ids.is_none();
        let sequence = at(self.sequence_ids.as_ref(), i).filter(|_| framed);
        let frame = at(self.frame_ids.as_ref(), i).filter(|_| framed);
        let read = [
            (frame_key::SEQUENCE, sequence.map(id)),
            (frame_key::FRAME, frame.map(serde_json::Value::from)),
            (frame_key::TRACK, at(self.track_ids.as_ref(), i).map(id)),
            (
                frame_key::VISIBILITY,
                at(self.visibility.as_ref(), i).map(serde_json::Value::from),
            ),
            (
                frame_key::IGNORE,
                at(self.ignore.as_ref(), i).map(|on| u8::from(on).into()),
            ),
        ];
        if read.iter().all(|(_, value)| value.is_none()) {
            return unknown.cloned().unwrap_or_default();
        }
        (read.into_iter())
            .filter_map(|(key, value)| Some((key.to_owned(), value?)))
            .chain(unknown.into_iter().flatten().cloned())
            .collect()
    }

    /// What [`COCO::ann_to_rle`](crate::COCO::ann_to_rle) gives for row
    /// `row`'s record on an image of `h × w`, without the record: a mask the
    /// row holds as its record would is borrowed or rasterized from the
    /// column, and any other row is read as its record is, its kept
    /// segmentation or its box through the same rule
    /// (`coco::mask_on_canvas`). A box with no segmentation is drawn as the
    /// box, which is also the mask `load_res` gives a box result without one.
    fn mask_view_on(&self, row: usize, h: u32, w: u32) -> Option<MaskView<'_>> {
        if let Some(column) = self
            .masks
            .as_ref()
            .filter(|column| column.holds_stored(row))
        {
            return column.masks.view_on(row, h, w);
        }
        let record = self.mask_record(row);
        let mask = crate::coco::mask_on_canvas(&record, h, w)?;
        mask.into_rle().map(MaskView::Drawn)
    }

    /// Whether row `row`'s record has a mask drawn on its image's canvas,
    /// as [`COCO::check_mask_dims`](crate::COCO::check_mask_dims) asks of it.
    fn mask_needs_canvas(&self, row: usize) -> bool {
        if let Some(column) = self
            .masks
            .as_ref()
            .filter(|column| column.holds_stored(row))
        {
            return column.masks.is_drawn(row);
        }
        crate::COCO::needs_image_dims(&self.mask_record(row))
    }

    /// The `(height, width)` row `row`'s mask was given with, an RLE's own:
    /// `None` for polygons, a box, a mask kept as given, and no mask.
    fn mask_size(&self, row: usize) -> Option<(u32, u32)> {
        let column = (self.masks.as_ref()).filter(|column| column.holds_stored(row))?;
        (column.masks.size(row)).filter(|_| !column.masks.is_drawn(row))
    }

    /// Whether any row's record has a segmentation.
    fn has_segmentation(&self) -> bool {
        (self.masks.as_ref()).is_some_and(MaskColumn::any_segmentation)
    }

    /// What a mask is read from of row `row`'s record: its segmentation and
    /// its box, and nothing else.
    fn mask_record(&self, row: usize) -> Annotation {
        Annotation {
            segmentation: self
                .masks
                .as_ref()
                .and_then(|masks| masks.segmentation(row)),
            bbox: self
                .boxes
                .as_ref()
                .and_then(|boxes| boxes.get(row).copied()),
            ..Default::default()
        }
    }

    /// The rows at `rows`, in that order.
    fn take(&self, rows: &[usize]) -> Result<Self> {
        let n = self.len();
        if let Some(bad) = rows.iter().find(|&&i| i >= n) {
            return Err(Error::InvalidInput(format!(
                "row {bad} is out of range for {n} rows"
            )));
        }
        Ok(Columns {
            names: self.names.clone(),
            labels: take(&self.labels, rows),
            unlabeled: self.unlabeled,
            crowd: take(&self.crowd, rows),
            image_ids: self.image_ids.as_ref().map(|v| take(v, rows)),
            ids: self.ids.as_ref().map(|v| take(v, rows)),
            scores: self.scores.as_ref().map(|c| c.take(rows)),
            boxes: self.boxes.as_ref().map(|c| c.take(rows)),
            masks: self.masks.as_ref().map(|c| c.take(rows)).transpose()?,
            areas: self.areas.as_ref().map(|c| c.take(rows)),
            keypoints: self.keypoints.as_ref().map(|c| c.take(rows)),
            num_keypoints: self.num_keypoints.as_ref().map(|c| c.take(rows)),
            obbs: self.obbs.as_ref().map(|c| c.take(rows)),
            group_of: self.group_of.as_ref().map(|c| c.take(rows)),
            track_ids: self.track_ids.as_ref().map(|c| c.take(rows)),
            sequence_ids: self.sequence_ids.as_ref().map(|c| c.take(rows)),
            frame_ids: self.frame_ids.as_ref().map(|c| c.take(rows)),
            visibility: self.visibility.as_ref().map(|c| c.take(rows)),
            ignore: self.ignore.as_ref().map(|c| c.take(rows)),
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
            .labels
            .iter()
            .map(|label| map.get(label) != Some(&None))
            .collect();
        let mut columns = if keep.iter().all(|&k| k) {
            self.clone()
        } else {
            self.keep(&keep)
        };
        for label in &mut columns.labels {
            if let Some(Some(to)) = map.get(label) {
                *label = *to;
            }
        }
        columns
    }

    /// [`map_labels`](Self::map_labels) onto labels whose texts are in
    /// `names`.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when some of the labels are then numbers and
    /// others text, and when the objects have no labels.
    fn map_named_labels(&self, map: &FxHashMap<u64, Option<u64>>, names: &IdNames) -> Result<Self> {
        if self.unlabeled && self.len() > 0 {
            return Err(Error::InvalidInput(
                "map_labels: the objects have no labels to map".into(),
            ));
        }
        let mut columns = self.map_labels(map);
        columns.names.join(names)?;
        (columns.names).check_one_kind("the labels", columns.labels.iter().copied())?;
        Ok(columns)
    }

    fn matches(&self, filter: &ObjectFilter) -> Vec<bool> {
        let mut keep = vec![true; self.len()];
        if let Some(wanted) = &filter.image_ids {
            let wanted: FxHashSet<u64> = wanted.iter().copied().collect();
            match &self.image_ids {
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
            for (k, label) in keep.iter_mut().zip(&self.labels) {
                *k &= !self.unlabeled && wanted.contains(label);
            }
        }
        for (wanted, column) in [
            (&filter.sequence_ids, &self.sequence_ids),
            (&filter.track_ids, &self.track_ids),
        ] {
            let Some(wanted) = wanted else { continue };
            let wanted: FxHashSet<u64> = wanted.iter().copied().collect();
            for (i, k) in keep.iter_mut().enumerate() {
                let id = column.as_ref().and_then(|ids| ids.get(i));
                *k &= id.is_some_and(|id| wanted.contains(id));
            }
        }
        keep
    }

    /// An error for a condition of `filter` that these rows cannot answer,
    /// which [`matches`](Self::matches) lets nothing meet, or that does not
    /// say which objects it means.
    fn check_filter(&self, filter: &ObjectFilter) -> Result<()> {
        if filter.labels.is_some() && self.unlabeled && self.len() > 0 {
            return Err(Error::InvalidInput(
                "filter: the objects have no labels to filter by".into(),
            ));
        }
        if filter.track_ids.is_none() || filter.sequence_ids.is_some() {
            return Ok(());
        }
        // A track id means one object within its sequence only.
        let mut sequences = self.sequence_ids.iter().flat_map(Sparse::present);
        let first = sequences.next();
        match sequences.find(|&id| Some(id) != first) {
            Some(other) => Err(Error::InvalidInput(format!(
                "filter: track_ids needs sequence_ids here, because a track id is only one \
                 object within its sequence, and these objects are in more than one, such as \
                 {} and {}",
                self.names.show(*first.unwrap_or(other)),
                self.names.show(*other)
            ))),
            None => Ok(()),
        }
    }

    /// An error naming the first number JSON cannot hold: a NaN or an
    /// infinity in a score, a box, an area, a keypoint, an oriented box, or
    /// the polygons or box of a segmentation that could not be read.
    /// `serde_json` writes one as `null`, which reads back as a row with no
    /// value, so serializing would lose it without a word.
    fn check_json(&self) -> std::result::Result<(), String> {
        fn column<T>(
            name: &str,
            column: Option<&Sparse<T>>,
            numbers: impl Fn(&T) -> &[f64],
        ) -> std::result::Result<(), String>
        where
            T: Clone + Default,
        {
            let Some(column) = column else { return Ok(()) };
            for row in 0..column.values.len() {
                let Some(value) = column.get(row) else {
                    continue;
                };
                if let Some(bad) = numbers(value).iter().find(|v| !v.is_finite()) {
                    return Err(format!(
                        "row {row} holds {bad} in {name}, which JSON cannot write: the \
                         serialized form would lose it"
                    ));
                }
            }
            Ok(())
        }
        column("scores", self.scores.as_ref(), std::slice::from_ref)?;
        column("boxes", self.boxes.as_ref(), |b| b.as_slice())?;
        column("areas", self.areas.as_ref(), std::slice::from_ref)?;
        column("visibility", self.visibility.as_ref(), std::slice::from_ref)?;
        column("keypoints", self.keypoints.as_ref(), Vec::as_slice)?;
        column("obbs", self.obbs.as_ref(), |b| b.as_slice())?;
        // Only a segmentation that was not read can hold one: `Masks` refuses
        // it, and the record keeps it.
        let kept = self.masks.iter().flat_map(|masks| &masks.originals);
        for (row, segmentation) in kept {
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
        let image_of = |i: usize| self.image_ids.as_ref().map_or(0, |ids| ids[i]);
        let mut per_image: FxHashMap<u64, usize> = FxHashMap::default();
        for i in 0..n {
            *per_image.entry(image_of(i)).or_default() += 1;
        }
        per_image.retain(|_, &mut count| count > k);
        let mut keep = vec![true; n];
        if per_image.is_empty() {
            return keep;
        }
        let mut over: FxHashMap<u64, Vec<(f64, usize)>> =
            per_image.into_keys().map(|id| (id, Vec::new())).collect();
        for i in 0..n {
            if let Some(rows) = over.get_mut(&image_of(i)) {
                let score = self.scores.as_ref().and_then(|s| s.get(i).copied());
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
    /// image `image_of[i]`, whatever the part's own column says. The texts of
    /// `image_of` are the caller's to know.
    fn concat_on(parts: &[&Columns], image_of: Option<&[u64]>) -> Result<Self> {
        let live: Vec<&Columns> = parts.iter().copied().filter(|p| p.len() > 0).collect();
        if live.is_empty() {
            let mut empty = parts.first().map(|p| (*p).clone()).unwrap_or_default();
            if image_of.is_some() {
                empty.image_ids = Some(Vec::new());
            }
            return Ok(empty);
        }
        let image_ids = match image_of {
            Some(image_of) => Some(
                parts
                    .iter()
                    .zip(image_of)
                    .flat_map(|(part, &id)| std::iter::repeat_n(id, part.len()))
                    .collect(),
            ),
            None => agree("image_ids", &live, |p| p.image_ids.as_ref())?.map(|v| join(&v)),
        };
        let mut names = IdNames::default();
        for part in &live {
            names.join_some(&part.names, part.every_id())?;
        }
        let labels = agree("labels", &live, |p| (!p.unlabeled).then_some(&p.labels))?;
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
        let columns = Columns {
            names,
            unlabeled: labels.is_none(),
            labels: match labels {
                Some(labels) => join(&labels),
                None => vec![0; live.iter().map(|p| p.len()).sum()],
            },
            crowd: join(&live.iter().map(|p| &p.crowd).collect::<Vec<_>>()),
            image_ids,
            ids: agree("ids", &live, |p| p.ids.as_ref())?.map(|v| join(&v)),
            scores: agree("scores", &live, |p| p.scores.as_ref())?.map(|v| Sparse::concat(&v)),
            boxes: agree("boxes", &live, |p| p.boxes.as_ref())?.map(|v| Sparse::concat(&v)),
            masks: agree("masks", &live, |p| p.masks.as_ref())?.map(|v| MaskColumn::concat(&v)),
            areas: agree("areas", &live, |p| p.areas.as_ref())?.map(|v| Sparse::concat(&v)),
            keypoints: agree("keypoints", &live, |p| p.keypoints.as_ref())?
                .map(|v| Sparse::concat(&v)),
            num_keypoints: agree("num_keypoints", &live, |p| p.num_keypoints.as_ref())?
                .map(|v| Sparse::concat(&v)),
            obbs: agree("obbs", &live, |p| p.obbs.as_ref())?.map(|v| Sparse::concat(&v)),
            group_of: agree("group_of", &live, |p| p.group_of.as_ref())?
                .map(|v| Sparse::concat(&v)),
            track_ids: agree("track_ids", &live, |p| p.track_ids.as_ref())?
                .map(|v| Sparse::concat(&v)),
            sequence_ids: agree("sequence_ids", &live, |p| p.sequence_ids.as_ref())?
                .map(|v| Sparse::concat(&v)),
            frame_ids: agree("frame_ids", &live, |p| p.frame_ids.as_ref())?
                .map(|v| Sparse::concat(&v)),
            visibility: agree("visibility", &live, |p| p.visibility.as_ref())?
                .map(|v| Sparse::concat(&v)),
            ignore: agree("ignore", &live, |p| p.ignore.as_ref())?.map(|v| Sparse::concat(&v)),
            extra,
        };
        if image_of.is_none() {
            columns.check_id_kinds()?;
        }
        Ok(columns)
    }
}

/// The indices where `keep` is true.
fn kept_rows(keep: &[bool]) -> Vec<usize> {
    keep.iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect()
}

fn join<T: Clone>(parts: &[&Vec<T>]) -> Vec<T> {
    parts.iter().flat_map(|p| p.iter().cloned()).collect()
}

/// One column from every part, `None` when no part has it.
///
/// # Errors
///
/// `Error::InvalidInput`, naming the column, when only some parts have it.
fn agree<'a, T>(
    name: &str,
    parts: &[&'a Columns],
    get: impl Fn(&'a Columns) -> Option<&'a T>,
) -> Result<Option<Vec<&'a T>>> {
    let got: Vec<&T> = parts.iter().filter_map(|p| get(p)).collect();
    if got.is_empty() {
        Ok(None)
    } else if got.len() == parts.len() {
        Ok(Some(got))
    } else {
        Err(Error::InvalidInput(format!(
            "concat: {} of {} parts have a {name} column; every part needs it, or none",
            got.len(),
            parts.len()
        )))
    }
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
    /// The texts of the ids below that were written as text.
    pub id_names: IdNames,
    /// The image each object is on.
    pub image_ids: Option<Vec<u64>>,
    /// The class of each object: COCO's `category_id`.
    pub labels: Vec<u64>,
    /// Whether the objects have no labels, as a tracker's of one class:
    /// `labels` is then not read.
    pub unlabeled: bool,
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
    /// Whether each object is an Open Images group-of box: one box around
    /// several instances.
    pub group_of: Option<Vec<bool>>,
    /// The track each object is a part of, which is the same object only
    /// within its sequence.
    pub track_ids: Option<Vec<u64>>,
    /// The sequence each object is in, which with `frame_ids` names its image
    /// in place of `image_ids`. Predictions only.
    pub sequence_ids: Option<Vec<u64>>,
    /// The number each object's frame has in its sequence. Predictions only.
    pub frame_ids: Option<Vec<u64>>,
    /// How much of each object can be seen, from 0 to 1. Annotations only.
    pub visibility: Option<Vec<f64>>,
    /// Whether each object is one its file says to leave out. Annotations
    /// only.
    pub ignore: Option<Vec<bool>>,
}

impl ObjectColumns {
    /// Columns for `labels.len()` objects with those labels.
    pub fn new(labels: Vec<u64>) -> Self {
        ObjectColumns {
            labels,
            ..Self::default()
        }
    }

    /// Columns for objects without labels, all of one class: the first column
    /// set says how many there are.
    pub fn unlabeled() -> Self {
        ObjectColumns {
            unlabeled: true,
            ..Self::default()
        }
    }

    /// Sets the texts of the ids and labels that are text: each is the
    /// id [`IdNames::add`] gave its text.
    #[must_use]
    pub fn id_names(mut self, id_names: IdNames) -> Self {
        self.id_names = id_names;
        self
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

    /// Sets which objects are Open Images group-of boxes.
    #[must_use]
    pub fn group_of(mut self, group_of: Vec<bool>) -> Self {
        self.group_of = Some(group_of);
        self
    }

    /// Sets the track each object is a part of.
    #[must_use]
    pub fn track_ids(mut self, track_ids: Vec<u64>) -> Self {
        self.track_ids = Some(track_ids);
        self
    }

    /// Sets the sequence each object is in, which goes with
    /// [`frame_ids`](Self::frame_ids).
    #[must_use]
    pub fn sequence_ids(mut self, sequence_ids: Vec<u64>) -> Self {
        self.sequence_ids = Some(sequence_ids);
        self
    }

    /// Sets the number each object's frame has in its sequence.
    #[must_use]
    pub fn frame_ids(mut self, frame_ids: Vec<u64>) -> Self {
        self.frame_ids = Some(frame_ids);
        self
    }

    /// Sets how much of each object can be seen, from 0 to 1.
    #[must_use]
    pub fn visibility(mut self, visibility: Vec<f64>) -> Self {
        self.visibility = Some(visibility);
        self
    }

    /// Sets which objects their file says to leave out.
    #[must_use]
    pub fn ignore(mut self, ignore: Vec<bool>) -> Self {
        self.ignore = Some(ignore);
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
    /// Keep objects in any of these sequences.
    pub sequence_ids: Option<Vec<u64>>,
    /// Keep objects of any of these tracks, in every sequence that has one:
    /// name the sequences too where there is more than one.
    pub track_ids: Option<Vec<u64>>,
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

    /// Keeps objects in any of `sequence_ids`.
    #[must_use]
    pub fn sequence_ids(mut self, sequence_ids: impl IntoIterator<Item = u64>) -> Self {
        self.sequence_ids = Some(sequence_ids.into_iter().collect());
        self
    }

    /// Keeps objects of any of `track_ids`.
    #[must_use]
    pub fn track_ids(mut self, track_ids: impl IntoIterator<Item = u64>) -> Self {
        self.track_ids = Some(track_ids.into_iter().collect());
        self
    }
}

/// The columns a tracking evaluator reads.
pub(super) struct TrackColumns<'a> {
    columns: &'a Columns,
    /// The texts of the ids that are text.
    pub(super) names: &'a IdNames,
}

impl<'a> TrackColumns<'a> {
    fn of(columns: &'a Columns, what: &str) -> Result<Self> {
        let missing = |column: &str, why: &str| {
            let what = if what.is_empty() { "the objects" } else { what };
            Err(Error::InvalidInput(format!(
                "{what} have no {column}: {why}"
            )))
        };
        if columns.len() > 0 && columns.track_ids.is_none() {
            return missing(
                "track_ids",
                "a tracking evaluator follows each object by its track",
            );
        }
        if columns.len() > 0 && columns.boxes.is_none() {
            return missing("boxes", "a tracking evaluator matches boxes");
        }
        Ok(TrackColumns {
            columns,
            names: &columns.names,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.columns.len()
    }

    pub(super) fn classes(&self) -> TrackClasses {
        match self.columns.labels.first() {
            _ if self.columns.unlabeled => TrackClasses::None,
            None => TrackClasses::None,
            Some(&label) if self.names.text(label).is_some() => TrackClasses::Texts,
            Some(_) => TrackClasses::Numbers,
        }
    }

    /// Row `row`, in the frame at position `frame`. `named` is what a message
    /// calls it.
    pub(super) fn row(
        &self,
        row: usize,
        frame: usize,
        named: impl Fn(&IdNames) -> String,
    ) -> Result<TrackRow> {
        let columns = self.columns;
        let missing = |what: &str, why: &str| {
            let object = named(self.names);
            Error::InvalidInput(format!("{object} has no {what}: {why}"))
        };
        let id = columns.track_ids.as_ref().and_then(|ids| ids.get(row));
        let xywh = columns.boxes.as_ref().and_then(|boxes| boxes.get(row));
        let ignored = columns.ignore.as_ref().and_then(|ignore| ignore.get(row));
        Ok(TrackRow {
            frame,
            id: *id.ok_or_else(|| {
                missing(
                    "track_id",
                    "a tracking evaluator follows each object by its track",
                )
            })?,
            xywh: *xywh.ok_or_else(|| missing("box", "a tracking evaluator matches boxes"))?,
            class: i64::try_from(columns.labels[row]).unwrap_or(i64::MAX),
            // As MOTChallenge marks a row to leave out.
            conf: if ignored == Some(&true) { 0.0 } else { 1.0 },
        })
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

            /// The texts of the ids that were written as text.
            pub fn id_names(&self) -> &IdNames {
                &self.columns.names
            }

            /// The image each object is on, or `None` when the objects carry
            /// no image ids.
            pub fn image_ids(&self) -> Option<&[u64]> {
                self.columns.image_ids.as_deref()
            }

            /// Each object's own id, or `None` when the objects have none.
            pub fn ids(&self) -> Option<&[u64]> {
                self.columns.ids.as_deref()
            }

            /// The class of each object: COCO's `category_id`. All 0 when
            /// the objects have none ([`has_labels`](Self::has_labels)).
            pub fn labels(&self) -> &[u64] {
                &self.columns.labels
            }

            /// Whether the objects have labels. Those of a tracker or a
            /// dataset of one class can come without.
            pub fn has_labels(&self) -> bool {
                !self.columns.unlabeled
            }

            /// The track each object is a part of, or `None` when no object
            /// has one. A track is one object within its sequence only.
            pub fn track_ids(&self) -> Option<Column<'_, u64>> {
                self.columns.track_ids.as_ref().map(Sparse::view)
            }

            /// The sequence each object is in, or `None` when there is no such
            /// column.
            pub fn sequence_ids(&self) -> Option<Column<'_, u64>> {
                self.columns.sequence_ids.as_ref().map(Sparse::view)
            }

            /// The number of the frame each object is in, or `None` when there
            /// is no such column.
            pub fn frame_ids(&self) -> Option<Column<'_, u64>> {
                self.columns.frame_ids.as_ref().map(Sparse::view)
            }

            /// Whether each object is a crowd region: COCO's `iscrowd`.
            pub fn crowd(&self) -> &[bool] {
                &self.columns.crowd
            }

            /// The boxes laid out as `format` says, or `None` when there is
            /// no box column. A row with no box gives four zeros;
            /// [`boxes_xywh`](Self::boxes_xywh) says which rows those are.
            pub fn boxes(&self, format: BoxFormat) -> Option<Vec<[f64; 4]>> {
                let boxes = self.columns.boxes.as_ref()?;
                Some(boxes.values.iter().map(|&b| from_xywh(format, b)).collect())
            }

            /// The boxes as stored, `[x, y, width, height]`, or `None` when
            /// there is no box column.
            pub fn boxes_xywh(&self) -> Option<Column<'_, [f64; 4]>> {
                self.columns.boxes.as_ref().map(Sparse::view)
            }

            /// The masks, one per row, or `None` when there is no mask
            /// column. A row with no mask holds an empty 0×0 mask;
            /// [`mask_missing`](Self::mask_missing) says which rows those are.
            pub fn masks(&self) -> Option<&Masks> {
                self.columns.masks.as_ref().map(|m| &m.masks)
            }

            /// Which rows have no mask, or `None` when every row has one or
            /// there is no mask column. A row has none when its record had
            /// no segmentation, and when it had one that could not be read;
            /// [`mask_unreadable`](Self::mask_unreadable) tells the two
            /// apart.
            pub fn mask_missing(&self) -> Option<&[bool]> {
                self.columns.masks.as_ref()?.missing.as_deref()
            }

            /// Which rows have a segmentation in their record that could not
            /// be read as a mask, or `None` when there is no such row. Each
            /// of them is also a row of
            /// [`mask_missing`](Self::mask_missing), and
            /// [`to_records`](Self::to_records) gives its segmentation back
            /// as the file held it.
            pub fn mask_unreadable(&self) -> Option<&[bool]> {
                self.columns.masks.as_ref()?.unreadable.as_deref()
            }

            /// The area of each object, or `None` when there is no area
            /// column.
            pub fn areas(&self) -> Option<Column<'_, f64>> {
                self.columns.areas.as_ref().map(Sparse::view)
            }

            /// The keypoints of each object, a flat `[x, y, v, ...]` list, or
            /// `None` when there is no keypoint column.
            pub fn keypoints(&self) -> Option<Column<'_, Vec<f64>>> {
                self.columns.keypoints.as_ref().map(Sparse::view)
            }

            /// The number of labeled keypoints each record states, or `None`
            /// when no record states one.
            pub fn num_keypoints(&self) -> Option<Column<'_, u32>> {
                self.columns.num_keypoints.as_ref().map(Sparse::view)
            }

            /// The oriented boxes, `[cx, cy, width, height, angle]` with the
            /// angle in radians, or `None` when there is no such column.
            pub fn obbs(&self) -> Option<Column<'_, [f64; 5]>> {
                self.columns.obbs.as_ref().map(Sparse::view)
            }

            /// The Open Images group-of flag of each object, or `None` when
            /// there is no such column.
            pub fn group_of(&self) -> Option<Column<'_, bool>> {
                self.columns.group_of.as_ref().map(Sparse::view)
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
            /// condition matches nothing when the objects carry no image ids,
            /// and the same goes for the other columns;
            /// [`check_filter`](Self::check_filter) says so first.
            #[must_use]
            pub fn filter(&self, filter: &ObjectFilter) -> Self {
                let keep = self.columns.matches(filter);
                Self::with(self, self.columns.keep(&keep))
            }

            /// An error for a condition of `filter` that needs a word first: one
            /// on the labels of objects without any, and one on the tracks of
            /// more than one sequence that does not name the sequences.
            ///
            /// # Errors
            ///
            /// `Error::InvalidInput`, as above.
            pub fn check_filter(&self, filter: &ObjectFilter) -> Result<()> {
                self.columns.check_filter(filter)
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

            /// What a tracking evaluator reads of these objects, which `what`
            /// names in messages.
            ///
            /// # Errors
            ///
            /// `Error::InvalidInput` for objects without tracks or without
            /// boxes.
            pub(super) fn track_columns(&self, what: &str) -> Result<TrackColumns<'_>> {
                TrackColumns::of(&self.columns, what)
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
        Self::from_records_read(
            records,
            IdNames::default(),
            sizes,
            Lacking::default(),
            false,
        )
    }

    /// [`from_records`](Self::from_records) of records whose ids can be text:
    /// `names` has their texts.
    ///
    /// # Errors
    ///
    /// Those of [`from_records`](Self::from_records), and
    /// `Error::InvalidInput` when some of the labels, the image ids, or the
    /// ids are numbers and others text.
    pub fn from_named_records(
        records: Vec<Annotation>,
        names: IdNames,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::from_records_read(records, names, sizes, Lacking::default(), false)
    }

    /// [`from_named_records`](Self::from_named_records), with what the
    /// records came without, and `parsed` when they were read from a JSON
    /// file.
    pub(super) fn from_records_read(
        records: Vec<Annotation>,
        names: IdNames,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
        lacking: Lacking,
        parsed: bool,
    ) -> Result<Self> {
        let size_of = |_: usize, record: &Annotation| sizes(record.image_id).unwrap_or((0, 0));
        // An annotation is on the image it names, in every file.
        let lacking = Lacking {
            image_ids: false,
            ..lacking
        };
        let role = (Role::Annotations, lacking);
        Columns::from_records(records, names, size_of, role, parsed)
            .map(|columns| Annotations { columns })
    }

    /// These objects under `ids`, one per row.
    pub(super) fn with_ids(mut self, ids: Vec<u64>) -> Self {
        self.columns.ids = Some(ids);
        self
    }

    /// These objects in the frames `frame_of(image id)` gives as a sequence
    /// and a number, which a dataset knows of them and they do not.
    pub(super) fn placed(mut self, frame_of: impl Fn(u64) -> Option<(u64, u64)> + Sync) -> Self {
        let images = self.columns.image_ids.as_deref().unwrap_or_default();
        // A video dataset without objects has the columns too.
        let column = |part: fn((u64, u64)) -> u64| {
            Sparse::of_rows(images.iter().map(|&id| frame_of(id).map(part)))
                .unwrap_or_else(|| Sparse::absent(images.len()))
        };
        let (sequence_ids, frame_ids) =
            sim::join(|| column(|place| place.0), || column(|place| place.1));
        self.columns.sequence_ids = Some(sequence_ids);
        self.columns.frame_ids = Some(frame_ids);
        self
    }

    /// How much of each object can be seen, from 0 to 1, or `None` when no
    /// object says.
    pub fn visibility(&self) -> Option<Column<'_, f64>> {
        self.columns.visibility.as_ref().map(Sparse::view)
    }

    /// Whether each object is one its file says to leave out, or `None` when
    /// no object says.
    pub fn ignore(&self) -> Option<Column<'_, bool>> {
        self.columns.ignore.as_ref().map(Sparse::view)
    }

    /// Every id of these rows, of any kind.
    pub(super) fn every_id(&self) -> impl Iterator<Item = u64> + '_ {
        self.columns.every_id()
    }

    /// Which rows meet every condition of `filter`.
    pub(super) fn matches(&self, filter: &ObjectFilter) -> Vec<bool> {
        self.columns.matches(filter)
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
            id: self.columns.ids.is_some(),
            image_id: self.columns.image_ids.is_some(),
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
    pub(super) fn map_labels(
        &self,
        map: &FxHashMap<u64, Option<u64>>,
        names: &IdNames,
    ) -> Result<Self> {
        Ok(Self::with(self, self.columns.map_named_labels(map, names)?))
    }

    /// What an evaluation's table holds of these rows as ground truth, row
    /// by row what it reads of [`to_records`](Self::to_records)' records:
    /// each row's area, or `None` for a row without one, its flags, and the
    /// box column.
    pub(super) fn matcher_columns(&self) -> MatcherColumns {
        static LEFT_OUT: serde_json::Value = serde_json::Value::Bool(true);
        static KEPT: serde_json::Value = serde_json::Value::Bool(false);
        let c = &self.columns;
        let n = c.len();
        // The column holds the values that are plainly a yes or a no, and the
        // record keeps any other.
        let ignore = |i: usize| {
            let read = c.ignore.as_ref().and_then(|ignore| ignore.get(i));
            match read {
                Some(&on) => Some(if on { &LEFT_OUT } else { &KEPT }),
                None => c.extra.as_ref().and_then(|extra| extra[i].get("ignore")),
            }
        };
        let areas = (0..n)
            .map(|i| c.areas.as_ref().and_then(|areas| areas.get(i).copied()))
            .collect();
        let flags = (0..n)
            .map(|i| {
                GtFlags::of_fields(FlagFields {
                    iscrowd: c.crowd[i],
                    is_group_of: c.group_of.as_ref().and_then(|g| g.get(i).copied()),
                    ignore: ignore(i),
                    num_keypoints: c.num_keypoints.as_ref().and_then(|k| k.get(i).copied()),
                    keypoints: (c.keypoints.as_ref())
                        .and_then(|k| k.get(i))
                        .map(Vec::as_slice),
                })
            })
            .collect();
        let boxes = match &c.boxes {
            Some(boxes) => BoxColumn::sparse(boxes.values.clone(), boxes.missing.clone()),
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
        let areas = self.columns.areas.as_ref();
        (0..self.len())
            .map(|i| areas.and_then(|areas| areas.get(i).copied()))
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
        Self::from_named_records(records, IdNames::default(), sizes)
    }

    /// [`from_records`](Self::from_records) of records whose ids can be text:
    /// `names` has their texts.
    ///
    /// # Errors
    ///
    /// Those of [`from_records`](Self::from_records), and
    /// `Error::InvalidInput` when some of the labels, the image ids, or the
    /// ids are numbers and others text.
    pub fn from_named_records(
        records: Vec<Annotation>,
        names: IdNames,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        Self::from_records_lacking(records, names, Lacking::default(), sizes)
    }

    /// [`from_named_records`](Self::from_named_records) of records that all
    /// came without some field: without labels, or with a `video_id` and a
    /// `frame_index` in place of an `image_id`.
    ///
    /// # Errors
    ///
    /// Those of [`from_named_records`](Self::from_named_records).
    pub fn from_records_lacking(
        records: Vec<Annotation>,
        names: IdNames,
        lacking: Lacking,
        sizes: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        let size_of = |_: usize, record: &Annotation| sizes(record.image_id).unwrap_or((0, 0));
        Self::from_records_sized(records, names, size_of, lacking, (Vec::new(), false))
    }

    /// `warnings` is what the load noticed, and `parsed` whether the records
    /// were read from a JSON file.
    fn from_records_sized<R>(
        records: R,
        names: IdNames,
        size_of: impl Fn(usize, &Annotation) -> (u32, u32),
        lacking: Lacking,
        (mut warnings, parsed): (Vec<String>, bool),
    ) -> Result<Self>
    where
        R: IntoIterator<Item = Annotation>,
        R::IntoIter: ExactSizeIterator,
    {
        let role = (Role::Predictions, lacking);
        let columns = Columns::from_records(records, names, size_of, role, parsed)?;
        warnings.extend(columns.unreadable_note());
        let names = &columns.names;
        if let Some(scores) = &columns.scores {
            let id = |i: usize| columns.ids.as_ref().map_or(0, |ids| ids[i]);
            let image_id = |i: usize| columns.image_ids.as_ref().map_or(0, |ids| ids[i]);
            if let Some(i) = scores
                .missing
                .as_ref()
                .and_then(|m| m.iter().position(|&m| m))
            {
                return Err(Error::InvalidInput(format!(
                    "annotation {i} (id {}, image_id {}) has no score, and other records have \
                     one: give every prediction a score, or none",
                    names.show(id(i)),
                    names.show(image_id(i))
                )));
            }
            if let Some(i) = scores.values.iter().position(|s| s.is_nan()) {
                return Err(names.tell_error(nan_score_error("", i, id(i), image_id(i))));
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
        let ((results, lacking, warning), names) =
            reading(|| engine::read_native_results_file(path))?;
        let read = (warning.into_iter().collect(), true);
        match results {
            BoxResults::Rows(rows) => {
                let records = rows.into_iter().map(BoxRow::into_annotation);
                Self::from_records_sized(records, names, |_, _| (0, 0), lacking, read)
            }
            BoxResults::Records(records) => {
                Self::from_records_sized(records, names, |_, _| (0, 0), lacking, read)
            }
        }
    }

    /// [`load`](Self::load) by way of full records, which every file can
    /// take: what `load` is held to.
    #[cfg(test)]
    pub(crate) fn load_records(path: &Path) -> Result<Self> {
        let ((records, warning), names) = reading(|| engine::read_results_file(path, ""))?;
        let read = (warning.into_iter().collect(), true);
        Self::from_records_sized(records, names, |_, _| (0, 0), Lacking::default(), read)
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
            id: self.columns.ids.is_some(),
            image_id: self.columns.image_ids.is_some(),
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
            .map(|record| WrittenRecord {
                record,
                keys,
                labeled: self.has_labels(),
                names: self.id_names(),
            })
            .collect();
        crate::report::write_json(&written, path, false)
    }

    /// The score of each prediction, or `None` when the predictions have no
    /// scores.
    pub fn scores(&self) -> Option<&[f64]> {
        self.columns.scores.as_ref().map(|s| s.values.as_slice())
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

    /// These predictions on the images `image_ids`, one per row, in place of
    /// the sequence and frame each names. `names` has the texts of the image
    /// ids.
    pub(super) fn with_image_ids(&self, image_ids: Vec<u64>, names: &IdNames) -> Result<Self> {
        let mut out = self.clone();
        (out.columns.names).join_some(names, image_ids.iter().copied())?;
        out.columns.image_ids = Some(image_ids);
        out.columns.sequence_ids = None;
        out.columns.frame_ids = None;
        Ok(out)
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

    /// [`map_labels`](Self::map_labels) onto labels that can be text: `names`
    /// has their texts.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when some of the labels are then numbers and
    /// others text.
    pub fn map_named_labels(&self, map: &[(u64, Option<u64>)], names: &IdNames) -> Result<Self> {
        let map: FxHashMap<u64, Option<u64>> = map.iter().copied().collect();
        Ok(Self::with(
            self,
            self.columns.map_named_labels(&map, names)?,
        ))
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
    /// with its image, without scores, which rank the predictions, and
    /// without labels. Predictions with no rows need none of them.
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
        let names = &self.columns.names;
        let predictions = self.unnamed_engine(shared);
        (predictions.map(|predictions| predictions.named(names))).map_err(|e| names.tell_error(e))
    }

    /// [`engine`](Self::engine), knowing every id as a number.
    fn unnamed_engine(&self, shared: Option<&Arc<Self>>) -> Result<engine::Predictions> {
        let c = &self.columns;
        if self.is_empty() {
            // No rows name no image, with the column or without it.
            return engine::Predictions::checked(Vec::new(), self.warnings.clone());
        }
        let Some(image_ids) = &c.image_ids else {
            return Err(Error::InvalidInput(
                "the predictions have no image_ids: an evaluator pairs each prediction with \
                 its image by id"
                    .into(),
            ));
        };
        if c.unlabeled {
            return Err(no_labels("the predictions have"));
        }
        // Ids and areas are no bar: pairing a box result with a ground
        // truth numbers it anew and gives it its box's area, as `load_res`
        // does, whatever the record held.
        // Nor are keypoints and masks, for a caller that shares the
        // predictions: a box on every row makes them box results to
        // `load_res`, which then leaves the keypoints and the segmentations
        // as they are, and draws a row without one as its box.
        let has_keypoints = (c.keypoints.as_ref()).is_some_and(|keypoints| {
            (0..keypoints.values.len()).any(|i| keypoints.get(i).is_some())
        });
        let posed = shared.filter(|_| has_keypoints || c.masks.is_some());
        let only_boxes = self.warnings.is_empty()
            && (c.masks.is_none() || posed.is_some())
            && (c.keypoints.is_none() || posed.is_some())
            && c.num_keypoints.is_none()
            && c.obbs.is_none()
            && c.group_of.is_none()
            && c.extra.is_none()
            && !c.crowd.contains(&true);
        // Mask results, the first with a segmentation and none with a box,
        // for a caller that shares the predictions: `load_res` derives each
        // one's area and box from its mask, and the evaluator lends the
        // masks.
        let masked = shared.filter(|_| {
            self.warnings.is_empty()
                && c.boxes.is_none()
                && c.keypoints.is_none()
                && c.num_keypoints.is_none()
                && c.obbs.is_none()
                && c.group_of.is_none()
                && c.extra.is_none()
                && !c.crowd.contains(&true)
                && (c.masks.as_ref()).is_some_and(|masks| masks.has_segmentation_at(0))
        });
        match (&c.boxes, &c.scores) {
            (None, Some(scores)) if masked.is_some() && scores.missing.is_none() => {
                let dets = engine::MaskResults {
                    image_ids: image_ids.clone(),
                    category_ids: c.labels.clone(),
                    scores: scores.values.clone(),
                };
                let source: Arc<dyn DetectionSource> =
                    Arc::<Self>::clone(masked.expect("checked in the guard"));
                Ok(engine::Predictions::masked(dets, source))
            }
            (Some(boxes), Some(scores))
                if only_boxes && boxes.missing.is_none() && scores.missing.is_none() =>
            {
                let dets = BoxDetections {
                    image_ids: image_ids.clone(),
                    category_ids: c.labels.clone(),
                    boxes: boxes.values.clone(),
                    scores: scores.values.clone(),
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
        let column = self.columns.keypoints.as_ref();
        column
            .and_then(|column| column.get(row))
            .map_or(&[], Vec::as_slice)
    }

    fn image_id(&self, row: usize) -> u64 {
        (self.columns.image_ids.as_ref()).map_or(0, |ids| ids[row])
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
        let area = c.areas.as_ref().and_then(|areas| areas.get(row).copied());
        let bbox = c.boxes.as_ref().and_then(|boxes| boxes.get(row).copied());
        if !known {
            return (area, bbox);
        }
        if let Some(column) = c.masks.as_ref().filter(|column| column.holds_stored(row)) {
            // The record holds what the column does: the string the encoder
            // writes for these runs, or polygons or a box, from which nothing
            // is derived. A stored RLE passed its checks, so it reads.
            return match (column.masks.stored_rle(row), bbox) {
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
            IouType::Bbox => c.boxes.is_some(),
            IouType::Keypoints => (c.keypoints.as_ref())
                .is_some_and(|column| (0..column.values.len()).any(|i| column.get(i).is_some())),
            IouType::Segm => c.has_segmentation(),
            IouType::Obb => false,
        }
    }
}

/// What is written for a [`Predictions`]: its records, and what records do
/// not hold.
#[derive(Serialize, Deserialize)]
struct PredictionsRepr {
    /// The texts of the ids that were text: the records hold numbers.
    #[serde(default, skip_serializing_if = "IdNames::is_empty")]
    names: IdNames,
    records: Vec<Annotation>,
    /// Whether there is an `image_ids` column; records always carry the field.
    image_ids: bool,
    /// Whether the rows have no labels; records always carry the field.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    unlabeled: bool,
    /// `(row, h, w)` for each polygon or box segmentation drawn on a canvas
    /// other than 0×0.
    sizes: Vec<(usize, u32, u32)>,
    warnings: Vec<String>,
    /// The optional columns there are, written when there are no rows:
    /// records hold a column only through their rows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    columns: Vec<String>,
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

impl Serialize for Predictions {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.columns
            .check_json()
            .map_err(serde::ser::Error::custom)?;
        let records = self.to_records();
        let sizes = canvas_sizes(&records, self.masks());
        PredictionsRepr {
            names: self.columns.own_names(),
            records,
            image_ids: self.columns.image_ids.is_some(),
            unlabeled: self.columns.unlabeled,
            sizes,
            warnings: self.warnings.clone(),
            columns: empty_columns(&self.columns),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Predictions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let repr = PredictionsRepr::deserialize(deserializer)?;
        let size_of = canvas_of(&repr.sizes);
        let lacking = Lacking {
            labels: repr.unlabeled,
            image_ids: !repr.image_ids,
        };
        let read = (Vec::new(), false);
        let mut predictions =
            Predictions::from_records_sized(repr.records, repr.names, size_of, lacking, read)
                .map_err(serde::de::Error::custom)?;
        // The warnings of the load, which already say what reading the
        // records again would.
        predictions.warnings = repr.warnings;
        predictions.columns.restore_empty_columns(&repr.columns);
        Ok(predictions)
    }
}

/// What is written for an [`Annotations`]: its records, and what records do
/// not hold.
#[derive(Serialize, Deserialize)]
struct AnnotationsRepr {
    /// As [`PredictionsRepr`]'s.
    #[serde(default, skip_serializing_if = "IdNames::is_empty")]
    names: IdNames,
    records: Vec<Annotation>,
    /// Whether there is an `image_ids` column; records always carry the field.
    image_ids: bool,
    /// Whether there is an `ids` column; records always carry the field.
    ids: bool,
    /// As [`PredictionsRepr`]'s.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    unlabeled: bool,
    /// The sequence and the frame of each row, which a record leaves to its
    /// image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frames: Option<(Sparse<u64>, Sparse<u64>)>,
    /// `(row, h, w)` for each polygon or box segmentation drawn on a canvas
    /// other than 0×0.
    sizes: Vec<(usize, u32, u32)>,
    /// As [`PredictionsRepr`]'s.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    columns: Vec<String>,
}

impl Serialize for Annotations {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.check_json().map_err(serde::ser::Error::custom)?;
        let records = self.to_records();
        let sizes = canvas_sizes(&records, self.masks());
        AnnotationsRepr {
            names: self.columns.own_names(),
            records,
            image_ids: self.columns.image_ids.is_some(),
            ids: self.columns.ids.is_some(),
            unlabeled: self.columns.unlabeled,
            frames: (self.columns.sequence_ids.clone()).zip(self.columns.frame_ids.clone()),
            sizes,
            columns: empty_columns(&self.columns),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Annotations {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let repr = AnnotationsRepr::deserialize(deserializer)?;
        let sizes = canvas_of(&repr.sizes);
        let lacking = Lacking {
            labels: repr.unlabeled,
            image_ids: false,
        };
        let role = (Role::Annotations, lacking);
        let mut columns = Columns::from_records(repr.records, repr.names, sizes, role, false)
            .map_err(serde::de::Error::custom)?;
        if let Some((sequence_ids, frame_ids)) = repr.frames {
            columns.sequence_ids = Some(sequence_ids);
            columns.frame_ids = Some(frame_ids);
        }
        if !repr.image_ids {
            columns.image_ids = None;
        }
        if !repr.ids {
            columns.ids = None;
        }
        columns.restore_empty_columns(&repr.columns);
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
