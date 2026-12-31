//! Open column store: unit and child tables shared across data types and evaluators.
//!
//! [`ColumnTable`] maps column names (`&'static str` or owned `String`) to
//! equal-length typed [`ColumnEntry`] values ([`ColumnData`] plus an optional
//! per-row `missing` bitmap). [`ColumnStore`] pairs a unit table (images or
//! frames) with named [`ChildTable`]s (such as `"objects"`).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::masks::Masks;
use crate::error::{Error, Result};

/// Standard column names used across [`Annotations`](super::Annotations),
/// [`Predictions`](super::Predictions), [`Sequence`](super::Sequence),
/// [`Dataset`](super::Dataset), and evaluator tables.
pub mod cols {
    /// Object category / class id (`ColumnData::U64`).
    pub const CATEGORY_ID: &str = "category_id";
    /// Crowd / ignore flag (`ColumnData::Bool`).
    pub const ISCROWD: &str = "iscrowd";
    /// Image id (`ColumnData::U64`).
    pub const IMAGE_ID: &str = "image_id";
    /// Annotation id (`ColumnData::U64`).
    pub const ID: &str = "id";
    /// Detection score (`ColumnData::F64`).
    pub const SCORE: &str = "score";
    /// Axis-aligned bounding box `[x, y, w, h]` (`ColumnData::Boxes`).
    pub const BBOX: &str = "bbox";
    /// Object area (`ColumnData::F64`).
    pub const AREA: &str = "area";
    /// Keypoints `[x, y, v, ...]` (`ColumnData::VecF64`).
    pub const KEYPOINTS: &str = "keypoints";
    /// Labeled keypoint count (`ColumnData::U32`).
    pub const NUM_KEYPOINTS: &str = "num_keypoints";
    /// Oriented bounding box `[cx, cy, w, h, angle]` (`ColumnData::Obbs`).
    pub const OBB: &str = "obb";
    /// Open Images group-of flag (`ColumnData::Bool`).
    pub const GROUP_OF: &str = "group_of";
    /// Batch of segmentation masks (`ColumnData::Masks`).
    pub const MASK: &str = "mask";
    /// Per-row flag for segmentations that failed mask validation (`ColumnData::Bool`).
    pub const MASK_UNREADABLE: &str = "mask_unreadable";
    /// Tracking identity id (`ColumnData::U64`).
    pub const TRACK_ID: &str = "track_id";
    /// 1-based frame index within a sequence (`ColumnData::U64`).
    pub const FRAME_ID: &str = "frame_id";
    /// Sequence id (`ColumnData::U64`).
    pub const SEQUENCE_ID: &str = "sequence_id";
    /// Sequence name (`ColumnData::Strings`).
    pub const SEQUENCE_NAME: &str = "sequence_name";
    /// Raw benchmark class id (such as MOT17 `1..=13` or `-1` in tracker files) (`ColumnData::I64`).
    pub const RAW_CLASS_ID: &str = "raw_class_id";
    /// MOTChallenge `zero_marked` ignore flag (`ColumnData::Bool`).
    pub const ZERO_MARKED: &str = "zero_marked";
    /// MOTChallenge confidence value (`ColumnData::F64`).
    pub const CONF: &str = "conf";
    /// MOTChallenge visibility ratio (`ColumnData::F64`).
    pub const VISIBILITY: &str = "visibility";
    /// Frame / image width (`ColumnData::U32`).
    pub const WIDTH: &str = "width";
    /// Frame / image height (`ColumnData::U32`).
    pub const HEIGHT: &str = "height";
    /// 1-based frame index on a unit table (`ColumnData::U64`).
    pub const FRAME_INDEX: &str = "frame_index";
}

/// Typed storage for one column in a [`ColumnTable`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColumnData {
    /// Unsigned 64-bit integers.
    U64(Vec<u64>),
    /// Unsigned 32-bit integers.
    U32(Vec<u32>),
    /// Signed 64-bit integers.
    I64(Vec<i64>),
    /// 64-bit floating-point values.
    F64(Vec<f64>),
    /// Booleans.
    Bool(Vec<bool>),
    /// `[x, y, w, h]` boxes.
    Boxes(Vec<[f64; 4]>),
    /// `[cx, cy, w, h, angle]` oriented boxes.
    Obbs(Vec<[f64; 5]>),
    /// Per-row variable-length `f64` vectors (e.g., keypoints).
    VecF64(Vec<Vec<f64>>),
    /// Batch of segmentation masks.
    Masks(Masks),
    /// Strings.
    Strings(Vec<String>),
}

impl ColumnData {
    /// Number of rows stored in this column.
    pub fn len(&self) -> usize {
        match self {
            ColumnData::U64(v) => v.len(),
            ColumnData::U32(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::F64(v) => v.len(),
            ColumnData::Bool(v) => v.len(),
            ColumnData::Boxes(v) => v.len(),
            ColumnData::Obbs(v) => v.len(),
            ColumnData::VecF64(v) => v.len(),
            ColumnData::Masks(m) => m.len(),
            ColumnData::Strings(v) => v.len(),
        }
    }

    /// Whether the column has zero rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Variant name used in error messages.
    pub fn kind_name(&self) -> &'static str {
        match self {
            ColumnData::U64(_) => "U64",
            ColumnData::U32(_) => "U32",
            ColumnData::I64(_) => "I64",
            ColumnData::F64(_) => "F64",
            ColumnData::Bool(_) => "Bool",
            ColumnData::Boxes(_) => "Boxes",
            ColumnData::Obbs(_) => "Obbs",
            ColumnData::VecF64(_) => "VecF64",
            ColumnData::Masks(_) => "Masks",
            ColumnData::Strings(_) => "Strings",
        }
    }

    /// Gathers the rows at `rows`, in order.
    pub fn select(&self, rows: &[usize]) -> Result<Self> {
        let n = self.len();
        if let Some(&bad) = rows.iter().find(|&&r| r >= n) {
            return Err(Error::InvalidInput(format!(
                "row {bad} is out of range for {n} rows"
            )));
        }
        Ok(match self {
            ColumnData::U64(v) => ColumnData::U64(take_slice(v, rows)),
            ColumnData::U32(v) => ColumnData::U32(take_slice(v, rows)),
            ColumnData::I64(v) => ColumnData::I64(take_slice(v, rows)),
            ColumnData::F64(v) => ColumnData::F64(take_slice(v, rows)),
            ColumnData::Bool(v) => ColumnData::Bool(take_slice(v, rows)),
            ColumnData::Boxes(v) => ColumnData::Boxes(take_slice(v, rows)),
            ColumnData::Obbs(v) => ColumnData::Obbs(take_slice(v, rows)),
            ColumnData::VecF64(v) => ColumnData::VecF64(take_slice(v, rows)),
            ColumnData::Masks(m) => ColumnData::Masks(m.select(rows)?),
            ColumnData::Strings(v) => ColumnData::Strings(take_slice(v, rows)),
        })
    }

    /// Returns an empty column of the same variant.
    #[must_use]
    pub fn empty_like(&self) -> Self {
        match self {
            ColumnData::U64(_) => ColumnData::U64(Vec::new()),
            ColumnData::U32(_) => ColumnData::U32(Vec::new()),
            ColumnData::I64(_) => ColumnData::I64(Vec::new()),
            ColumnData::F64(_) => ColumnData::F64(Vec::new()),
            ColumnData::Bool(_) => ColumnData::Bool(Vec::new()),
            ColumnData::Boxes(_) => ColumnData::Boxes(Vec::new()),
            ColumnData::Obbs(_) => ColumnData::Obbs(Vec::new()),
            ColumnData::VecF64(_) => ColumnData::VecF64(Vec::new()),
            ColumnData::Masks(_) => ColumnData::Masks(Masks::new()),
            ColumnData::Strings(_) => ColumnData::Strings(Vec::new()),
        }
    }

    /// Concatenates matching column variants end to end.
    pub fn concat(parts: &[&Self]) -> Result<Self> {
        let Some(&first) = parts.first() else {
            return Ok(ColumnData::U64(Vec::new()));
        };
        for part in &parts[1..] {
            if std::mem::discriminant(*part) != std::mem::discriminant(first) {
                return Err(Error::InvalidInput(format!(
                    "concat: column type mismatch ({} vs {})",
                    first.kind_name(),
                    part.kind_name()
                )));
            }
        }
        Ok(match first {
            ColumnData::U64(_) => ColumnData::U64(concat_vecs(parts, |d| match d {
                ColumnData::U64(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::U32(_) => ColumnData::U32(concat_vecs(parts, |d| match d {
                ColumnData::U32(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::I64(_) => ColumnData::I64(concat_vecs(parts, |d| match d {
                ColumnData::I64(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::F64(_) => ColumnData::F64(concat_vecs(parts, |d| match d {
                ColumnData::F64(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::Bool(_) => ColumnData::Bool(concat_vecs(parts, |d| match d {
                ColumnData::Bool(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::Boxes(_) => ColumnData::Boxes(concat_vecs(parts, |d| match d {
                ColumnData::Boxes(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::Obbs(_) => ColumnData::Obbs(concat_vecs(parts, |d| match d {
                ColumnData::Obbs(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::VecF64(_) => ColumnData::VecF64(concat_vecs(parts, |d| match d {
                ColumnData::VecF64(v) => v,
                _ => unreachable!(),
            })),
            ColumnData::Masks(_) => {
                let masks: Vec<&Masks> = parts
                    .iter()
                    .map(|d| match d {
                        ColumnData::Masks(m) => m,
                        _ => unreachable!(),
                    })
                    .collect();
                ColumnData::Masks(Masks::concat(&masks))
            }
            ColumnData::Strings(_) => ColumnData::Strings(concat_vecs(parts, |d| match d {
                ColumnData::Strings(v) => v,
                _ => unreachable!(),
            })),
        })
    }
}

fn take_slice<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&i| values[i].clone()).collect()
}

fn concat_vecs<'a, T: Clone + 'a>(
    parts: &[&'a ColumnData],
    extract: impl Fn(&'a ColumnData) -> &'a Vec<T>,
) -> Vec<T> {
    let total: usize = parts.iter().map(|p| extract(p).len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(extract(p));
    }
    out
}

/// One column in a [`ColumnTable`]: its data plus an optional per-row missing flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnEntry {
    /// Column payload.
    pub data: ColumnData,
    /// Optional per-row `true` when the row has no value.
    pub missing: Option<Vec<bool>>,
}

impl ColumnEntry {
    /// A full column where every row holds a value.
    pub fn full(data: ColumnData) -> Self {
        Self {
            data,
            missing: None,
        }
    }

    /// A sparse column where `missing` flags rows without a value.
    ///
    /// Normalizes an all-`false` `missing` vector to `None`.
    pub fn sparse(data: ColumnData, missing: Option<Vec<bool>>) -> Self {
        Self {
            data,
            missing: missing.filter(|m| m.contains(&true)),
        }
    }

    /// Number of rows in the entry.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the entry has zero rows.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Whether row `i` is missing (or out of range).
    pub fn is_missing(&self, i: usize) -> bool {
        i >= self.data.len()
            || self
                .missing
                .as_ref()
                .is_some_and(|m| m.get(i).copied().unwrap_or(true))
    }

    /// Gathers the rows at `rows`, in order.
    pub fn select(&self, rows: &[usize]) -> Result<Self> {
        let data = self.data.select(rows)?;
        let missing = self
            .missing
            .as_ref()
            .map(|m| take_slice(m, rows))
            .filter(|m| m.contains(&true));
        Ok(Self { data, missing })
    }

    /// Concatenates entries end to end.
    pub fn concat(parts: &[&Self]) -> Result<Self> {
        let data_parts: Vec<&ColumnData> = parts.iter().map(|p| &p.data).collect();
        let data = ColumnData::concat(&data_parts)?;
        let missing = if parts.iter().all(|p| p.missing.is_none()) {
            None
        } else {
            let total: usize = parts.iter().map(|p| p.len()).sum();
            let mut out = Vec::with_capacity(total);
            for part in parts {
                match &part.missing {
                    Some(m) => out.extend_from_slice(m),
                    None => out.resize(out.len() + part.len(), false),
                }
            }
            Some(out).filter(|m| m.contains(&true))
        };
        Ok(Self { data, missing })
    }
}

/// A table of equal-length named columns.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ColumnTable {
    len: usize,
    columns: BTreeMap<Cow<'static, str>, ColumnEntry>,
}

/// A borrowed typed slice column paired with its optional per-row missing bitmap.
pub type SparseSlice<'a, T> = (&'a [T], Option<&'a [bool]>);

impl ColumnTable {
    /// Creates an empty column table with row count `len`.
    pub fn new(len: usize) -> Self {
        Self {
            len,
            columns: BTreeMap::new(),
        }
    }

    /// Number of rows in the table.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the table has zero rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Looks up a column entry by name.
    pub fn entry(&self, name: &str) -> Option<&ColumnEntry> {
        self.columns.get(name)
    }

    /// Looks up a mutable column entry by name.
    pub fn entry_mut(&mut self, name: &str) -> Option<&mut ColumnEntry> {
        self.columns.get_mut(name)
    }

    /// Whether column `name` is present.
    pub fn contains(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Names of all columns in sorted order.
    pub fn column_names(&self) -> Vec<&str> {
        self.columns.keys().map(AsRef::as_ref).collect()
    }

    /// Iterates `(name, entry)` pairs in column name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ColumnEntry)> {
        self.columns.iter().map(|(k, v)| (k.as_ref(), v))
    }

    /// Inserts or replaces a column, checking that its length matches `self.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `entry.len() != self.len()` or if
    /// `entry.missing` has a mismatched length.
    pub fn insert(&mut self, name: impl Into<Cow<'static, str>>, entry: ColumnEntry) -> Result<()> {
        let name = name.into();
        if entry.len() != self.len {
            return Err(Error::InvalidInput(format!(
                "column '{name}' has {} rows, expected {}",
                entry.len(),
                self.len
            )));
        }
        if let Some(m) = &entry.missing
            && m.len() != self.len
        {
            return Err(Error::InvalidInput(format!(
                "column '{name}' missing bitmap has {} rows, expected {}",
                m.len(),
                self.len
            )));
        }
        self.columns.insert(name, entry);
        Ok(())
    }

    /// Inserts a full (non-sparse) column, checking length equality.
    pub fn insert_full(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        data: ColumnData,
    ) -> Result<()> {
        self.insert(name, ColumnEntry::full(data))
    }

    /// Removes and returns a column by name.
    pub fn remove(&mut self, name: &str) -> Option<ColumnEntry> {
        self.columns.remove(name)
    }

    /// Gathers the rows at `rows`, preserving every column in the table.
    pub fn select(&self, rows: &[usize]) -> Result<Self> {
        if let Some(&bad) = rows.iter().find(|&&r| r >= self.len) {
            return Err(Error::InvalidInput(format!(
                "row {bad} is out of range for {} rows",
                self.len
            )));
        }
        let mut columns = BTreeMap::new();
        for (name, entry) in &self.columns {
            columns.insert(name.clone(), entry.select(rows)?);
        }
        Ok(Self {
            len: rows.len(),
            columns,
        })
    }

    /// Keeps only the rows where `keep[i]` is `true`.
    pub fn filter(&self, keep: &[bool]) -> Result<Self> {
        if keep.len() != self.len {
            return Err(Error::InvalidInput(format!(
                "the row filter has {} entries and there are {} rows: it needs one entry per row",
                keep.len(),
                self.len
            )));
        }
        let rows: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect();
        self.select(&rows)
    }

    /// Concatenates tables end to end. Empty tables are ignored unless all
    /// tables are empty, in which case the first table's schema is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when non-empty tables disagree on which
    /// columns are present or on a column's type.
    pub fn concat(parts: &[&Self]) -> Result<Self> {
        let live: Vec<&Self> = parts.iter().copied().filter(|p| !p.is_empty()).collect();
        if live.is_empty() {
            return Ok(parts
                .first()
                .map(|p| {
                    let mut empty = ColumnTable::new(0);
                    for (name, entry) in &p.columns {
                        empty
                            .columns
                            .insert(name.clone(), ColumnEntry::full(entry.data.empty_like()));
                    }
                    empty
                })
                .unwrap_or_default());
        }
        let mut all_names: Vec<Cow<'static, str>> = Vec::new();
        for part in &live {
            for name in part.columns.keys() {
                if !all_names.contains(name) {
                    all_names.push(name.clone());
                }
            }
        }
        let total: usize = live.iter().map(|p| p.len).sum();
        let mut out = ColumnTable::new(total);
        for name in all_names {
            let entries: Vec<&ColumnEntry> = live
                .iter()
                .filter_map(|p| p.columns.get(name.as_ref()))
                .collect();
            if entries.len() != live.len() {
                return Err(Error::InvalidInput(format!(
                    "concat: {} of {} parts have a {name} column; every part needs it, or none",
                    entries.len(),
                    live.len()
                )));
            }
            out.columns.insert(name, ColumnEntry::concat(&entries)?);
        }
        Ok(out)
    }

    /// Borrows a `U64` column slice when present.
    pub fn u64_col(&self, name: &str) -> Option<&[u64]> {
        match &self.entry(name)?.data {
            ColumnData::U64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrows a `U64` column slice and its optional missing flags.
    pub fn u64_entry(&self, name: &str) -> Option<(&[u64], Option<&[bool]>)> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::U64(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `U32` column slice when present.
    pub fn u32_col(&self, name: &str) -> Option<&[u32]> {
        match &self.entry(name)?.data {
            ColumnData::U32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrows a `U32` column slice and its optional missing flags.
    pub fn u32_entry(&self, name: &str) -> Option<(&[u32], Option<&[bool]>)> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::U32(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows an `I64` column slice when present.
    pub fn i64_col(&self, name: &str) -> Option<&[i64]> {
        match &self.entry(name)?.data {
            ColumnData::I64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrows an `F64` column slice when present.
    pub fn f64_col(&self, name: &str) -> Option<&[f64]> {
        match &self.entry(name)?.data {
            ColumnData::F64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrows an `F64` column slice and its optional missing flags.
    pub fn f64_entry(&self, name: &str) -> Option<(&[f64], Option<&[bool]>)> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::F64(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `Bool` column slice when present.
    pub fn bool_col(&self, name: &str) -> Option<&[bool]> {
        match &self.entry(name)?.data {
            ColumnData::Bool(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrows a `Bool` column slice and its optional missing flags.
    pub fn bool_entry(&self, name: &str) -> Option<(&[bool], Option<&[bool]>)> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::Bool(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `Boxes` column slice and its optional missing flags.
    pub fn boxes_col(&self, name: &str) -> Option<SparseSlice<'_, [f64; 4]>> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::Boxes(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows an `Obbs` column slice and its optional missing flags.
    pub fn obbs_col(&self, name: &str) -> Option<SparseSlice<'_, [f64; 5]>> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::Obbs(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `VecF64` column slice and its optional missing flags.
    pub fn vec_f64_col(&self, name: &str) -> Option<SparseSlice<'_, Vec<f64>>> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::VecF64(v) => Some((v.as_slice(), entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `Masks` column and its optional missing flags.
    pub fn masks_col(&self, name: &str) -> Option<(&Masks, Option<&[bool]>)> {
        let entry = self.entry(name)?;
        match &entry.data {
            ColumnData::Masks(m) => Some((m, entry.missing.as_deref())),
            _ => None,
        }
    }

    /// Borrows a `Strings` column slice when present.
    pub fn strings_col(&self, name: &str) -> Option<&[String]> {
        match &self.entry(name)?.data {
            ColumnData::Strings(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

mod arc_table_serde {
    use super::ColumnTable;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;

    pub(super) fn serialize<S: Serializer>(
        value: &Arc<ColumnTable>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.as_ref().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<ColumnTable>, D::Error> {
        ColumnTable::deserialize(deserializer).map(Arc::new)
    }
}

/// A named child table in a [`ColumnStore`], optionally linking each child row
/// to a unit row in `0..U`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChildTable {
    #[serde(with = "arc_table_serde")]
    table: Arc<ColumnTable>,
    unit_idx: Option<Vec<u32>>,
}

impl ChildTable {
    /// Creates a child table from an owned [`ColumnTable`] and optional unit indices.
    pub fn new(table: ColumnTable, unit_idx: Option<Vec<u32>>) -> Result<Self> {
        Self::from_shared(Arc::new(table), unit_idx)
    }

    /// Creates a child table sharing an [`Arc<ColumnTable>`].
    pub fn from_shared(table: Arc<ColumnTable>, unit_idx: Option<Vec<u32>>) -> Result<Self> {
        if let Some(idx) = &unit_idx
            && idx.len() != table.len()
        {
            return Err(Error::InvalidInput(format!(
                "child table unit_idx has {} entries, expected {}",
                idx.len(),
                table.len()
            )));
        }
        Ok(Self { table, unit_idx })
    }

    /// The underlying [`ColumnTable`].
    pub fn table(&self) -> &ColumnTable {
        &self.table
    }

    /// Mutable access to the underlying [`ColumnTable`], cloning on write if shared.
    pub fn table_mut(&mut self) -> &mut ColumnTable {
        Arc::make_mut(&mut self.table)
    }

    /// Shared handle to the underlying [`ColumnTable`].
    pub fn shared_table(&self) -> &Arc<ColumnTable> {
        &self.table
    }

    /// Optional per-row index into the parent unit table.
    pub fn unit_idx(&self) -> Option<&[u32]> {
        self.unit_idx.as_deref()
    }
}

/// A unit table paired with named [`ChildTable`]s.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ColumnStore {
    units: ColumnTable,
    children: BTreeMap<Cow<'static, str>, ChildTable>,
}

impl ColumnStore {
    /// Creates a store from its unit table and no child tables.
    pub fn new(units: ColumnTable) -> Self {
        Self {
            units,
            children: BTreeMap::new(),
        }
    }

    /// The unit table (images or frames).
    pub fn units(&self) -> &ColumnTable {
        &self.units
    }

    /// Mutable access to the unit table.
    pub fn units_mut(&mut self) -> &mut ColumnTable {
        &mut self.units
    }

    /// Looks up a child table by name (for example, `"objects"`).
    pub fn child(&self, name: &str) -> Option<&ChildTable> {
        self.children.get(name)
    }

    /// Looks up a mutable child table by name.
    pub fn child_mut(&mut self, name: &str) -> Option<&mut ChildTable> {
        self.children.get_mut(name)
    }

    /// Inserts or replaces a named child table.
    pub fn insert_child(&mut self, name: impl Into<Cow<'static, str>>, child: ChildTable) {
        self.children.insert(name.into(), child);
    }

    /// Iterates `(name, child_table)` pairs.
    pub fn children(&self) -> impl Iterator<Item = (&str, &ChildTable)> {
        self.children.iter().map(|(k, v)| (k.as_ref(), v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_table_insert_select_filter_and_concat() {
        let mut t1 = ColumnTable::new(2);
        t1.insert_full(cols::CATEGORY_ID, ColumnData::U64(vec![1, 2]))
            .expect("insert category_id");
        t1.insert(
            cols::BBOX,
            ColumnEntry::sparse(
                ColumnData::Boxes(vec![[0.0, 0.0, 1.0, 1.0], [0.0; 4]]),
                Some(vec![false, true]),
            ),
        )
        .expect("insert bbox");
        t1.insert_full(cols::TRACK_ID, ColumnData::U64(vec![10, 20]))
            .expect("insert track_id");

        let bad = ColumnTable::new(2).insert_full(cols::CATEGORY_ID, ColumnData::U64(vec![1]));
        assert!(bad.is_err());

        let picked = t1.select(&[1, 0]).expect("select");
        assert_eq!(picked.u64_col(cols::TRACK_ID).expect("track_id"), &[20, 10]);
        assert_eq!(
            picked
                .boxes_col(cols::BBOX)
                .expect("bbox")
                .1
                .expect("missing"),
            &[true, false]
        );

        let filtered = t1.filter(&[true, false]).expect("filter");
        assert_eq!(filtered.len(), 1);
        assert!(filtered.boxes_col(cols::BBOX).expect("bbox").1.is_none());

        let joined = ColumnTable::concat(&[&t1, &filtered]).expect("concat");
        assert_eq!(joined.len(), 3);
        assert_eq!(
            joined.u64_col(cols::TRACK_ID).expect("track_id"),
            &[10, 20, 10]
        );
        assert_eq!(
            joined
                .boxes_col(cols::BBOX)
                .expect("bbox")
                .1
                .expect("missing"),
            &[false, true, false]
        );
    }
}
