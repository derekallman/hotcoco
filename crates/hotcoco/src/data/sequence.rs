//! A video or tracking sequence: ordered frames paired with per-object annotations.
//!
//! [`Sequence`] is backed by Seam 1's [`ColumnStore`]: a unit table of
//! `num_frames` frames and a named `"objects"` child table holding the
//! sequence's [`Annotations`], indexed by 1-based `frame_id` through
//! [`GroupIndex<u64>`].

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use super::classes::Classes;
use super::dataset::{Image, ImageKeys};
use super::index::GroupIndex;
use super::objects::Annotations;
use super::store::{ChildTable, ColumnData, ColumnStore, ColumnTable, cols};
use crate::error::{Error, Result};
use crate::types;

/// A single video / tracking sequence: `num_frames` frames and the
/// [`Annotations`] on them.
#[derive(Debug, Clone, Serialize)]
pub struct Sequence {
    id: u64,
    name: String,
    num_frames: usize,
    width: Option<u32>,
    height: Option<u32>,
    frame_rate: Option<f64>,
    annotations: Annotations,
    classes: Classes,
    frames: Vec<Image>,
    #[serde(default)]
    neg_category_ids: Vec<u64>,
    #[serde(default)]
    not_exhaustive_category_ids: Vec<u64>,
    #[serde(skip)]
    frame_index: GroupIndex<u64>,
    #[serde(skip)]
    store: OnceLock<ColumnStore>,
}

/// Validates that `num_frames` fits `u32` and that a per-frame `Vec` table of
/// `num_frames + 1` entries can be reserved without OOM-aborting or wrapping.
pub(crate) fn validate_frame_count(context: &str, num_frames: usize) -> Result<()> {
    let err = || {
        Error::InvalidInput(format!(
            "{context}: {num_frames} frames are more than memory can index"
        ))
    };
    u32::try_from(num_frames).map_err(|_| err())?;
    let len = num_frames.checked_add(1).ok_or_else(err)?;
    let mut probe: Vec<Vec<usize>> = Vec::new();
    probe.try_reserve_exact(len).map_err(|_| err())?;
    Ok(())
}

fn validate_sequence_invariants(
    name: &str,
    num_frames: usize,
    annotations: &Annotations,
) -> Result<()> {
    validate_frame_count(&format!("sequence {name:?}"), num_frames)?;
    if annotations.is_empty() {
        return Ok(());
    }
    if num_frames == 0 {
        return Err(Error::InvalidInput(format!(
            "sequence {name:?}: non-empty annotations require num_frames > 0"
        )));
    }
    let frame_entry = annotations.column(cols::FRAME_ID).ok_or_else(|| {
        Error::InvalidInput(format!(
            "sequence {name:?}: annotations must carry a frame_ids column"
        ))
    })?;
    let frame_ids = match &frame_entry.data {
        ColumnData::U64(v) => v.as_slice(),
        _ => {
            return Err(Error::InvalidInput(format!(
                "sequence {name:?}: frame_ids column must hold unsigned integers"
            )));
        }
    };
    if let Some(i) = (0..annotations.len()).find(|&i| frame_entry.is_missing(i)) {
        return Err(Error::InvalidInput(format!(
            "sequence {name:?}: row {i} is missing frame_id"
        )));
    }
    if let Some(&bad) = frame_ids.iter().find(|&&f| f < 1 || f > num_frames as u64) {
        return Err(Error::InvalidInput(format!(
            "sequence {name:?}: frame_id {bad} is out of range for {num_frames} frames (expected 1..={num_frames})"
        )));
    }

    let crowd = annotations.crowd();
    if let Some(first_fg) = crowd.iter().position(|&c| !c) {
        let track_entry = annotations.column(cols::TRACK_ID).ok_or_else(|| {
            Error::InvalidInput(format!(
                "sequence {name:?}: non-crowd annotations (row {first_fg}) require a track_ids column"
            ))
        })?;
        if !matches!(track_entry.data, ColumnData::U64(_)) {
            return Err(Error::InvalidInput(format!(
                "sequence {name:?}: track_ids column must hold unsigned integers"
            )));
        }
        if let Some(i) = (0..annotations.len()).find(|&i| !crowd[i] && track_entry.is_missing(i)) {
            return Err(Error::InvalidInput(format!(
                "sequence {name:?}: non-crowd row {i} is missing track_id"
            )));
        }
    }
    Ok(())
}

impl PartialEq for Sequence {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.num_frames == other.num_frames
            && self.width == other.width
            && self.height == other.height
            && self.frame_rate == other.frame_rate
            && self.annotations == other.annotations
            && self.classes == other.classes
            && self.frames == other.frames
            && self.neg_category_ids == other.neg_category_ids
            && self.not_exhaustive_category_ids == other.not_exhaustive_category_ids
    }
}

impl Sequence {
    /// Builds a sequence from its name, frame count, and object annotations.
    ///
    /// Non-empty `annotations` must carry `frame_ids` in `1..=num_frames`
    /// (`num_frames > 0`) and `track_ids` on every non-crowd (`!crowd[i]`) row;
    /// `crowd == true` ignore rows do not require a `track_id`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when `annotations` is non-empty and
    /// `num_frames == 0`, when `frame_ids` or non-crowd `track_ids` are missing,
    /// or when any `frame_id` lies outside `1..=num_frames`.
    pub fn new(
        name: impl Into<String>,
        num_frames: usize,
        annotations: Annotations,
    ) -> Result<Self> {
        let name = name.into();
        validate_sequence_invariants(&name, num_frames, &annotations)?;

        let id = 1u64;
        let frames = build_frames(&name, num_frames)?;
        let frame_index = build_frame_index(&annotations);

        Ok(Self {
            id,
            name,
            num_frames,
            width: None,
            height: None,
            frame_rate: None,
            annotations,
            classes: Classes::default(),
            frames,
            neg_category_ids: Vec::new(),
            not_exhaustive_category_ids: Vec::new(),
            frame_index,
            store: OnceLock::new(),
        })
    }

    /// Builds a sequence preserving explicit frame [`Image`] entries (their
    /// real image ids, file names, dimensions, and federated lists) and an
    /// explicit sequence `id`.
    ///
    /// Used by COCO-video / TAO / BURST loaders that must not renumber frame
    /// ids from 1.
    pub(crate) fn from_frames(
        id: u64,
        name: impl Into<String>,
        frames: Vec<Image>,
        annotations: Annotations,
    ) -> Result<Self> {
        let name = name.into();
        validate_sequence_invariants(&name, frames.len(), &annotations)?;
        let mut seen_ids = rustc_hash::FxHashSet::with_capacity_and_hasher(
            frames.len(),
            rustc_hash::FxBuildHasher,
        );
        for frame in &frames {
            if !seen_ids.insert(frame.id()) {
                return Err(Error::InvalidInput(format!(
                    "sequence {name:?}: duplicate frame image id {}",
                    frame.id()
                )));
            }
        }
        let frame_index = build_frame_index(&annotations);
        let num_frames = frames.len();
        Ok(Self {
            id,
            name,
            num_frames,
            width: None,
            height: None,
            frame_rate: None,
            annotations,
            classes: Classes::default(),
            frames,
            neg_category_ids: Vec::new(),
            not_exhaustive_category_ids: Vec::new(),
            frame_index,
            store: OnceLock::new(),
        })
    }

    /// Sets the sequence-level `width` and `height` without altering per-frame
    /// [`Image`] records.
    #[must_use]
    pub(crate) fn with_sequence_dims(mut self, width: Option<u32>, height: Option<u32>) -> Self {
        self.width = width;
        self.height = height;
        self.store.take();
        self
    }

    /// Sets the sequence's frame dimensions (`width`, `height`) and updates its frame images.
    #[must_use]
    pub fn with_dims(mut self, width: Option<u32>, height: Option<u32>) -> Self {
        self.width = width;
        self.height = height;
        let w = width.unwrap_or(0);
        let h = height.unwrap_or(0);
        let given = ImageKeys::default()
            .with(ImageKeys::WIDTH, width.is_some())
            .with(ImageKeys::HEIGHT, height.is_some());
        for frame in &mut self.frames {
            frame.set_dims(w, h, given);
        }
        self.store.take();
        self
    }

    /// Sets the sequence's frame rate in frames per second.
    #[must_use]
    pub fn with_frame_rate(mut self, frame_rate: Option<f64>) -> Self {
        self.frame_rate = frame_rate;
        self
    }

    /// Sets the sequence's class list.
    #[must_use]
    pub fn with_classes(mut self, classes: Classes) -> Self {
        self.classes = classes;
        self
    }

    /// Sets the federated `neg_category_ids` (categories confirmed absent in
    /// this sequence).
    #[must_use]
    pub fn with_neg_category_ids(mut self, ids: Vec<u64>) -> Self {
        self.neg_category_ids = ids;
        self
    }

    /// Sets the federated `not_exhaustive_category_ids` (categories not
    /// exhaustively annotated in this sequence).
    #[must_use]
    pub fn with_not_exhaustive_category_ids(mut self, ids: Vec<u64>) -> Self {
        self.not_exhaustive_category_ids = ids;
        self
    }

    /// The sequence's numeric id (1 by default, or assigned by [`Dataset::from_sequences`](super::Dataset::from_sequences)).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The sequence's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The total number of frames in the sequence.
    pub fn num_frames(&self) -> usize {
        self.num_frames
    }

    /// Frame width in pixels, if known.
    pub fn width(&self) -> Option<u32> {
        self.width
    }

    /// Frame height in pixels, if known.
    pub fn height(&self) -> Option<u32> {
        self.height
    }

    /// Frame rate in Hz, if known.
    pub fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }

    /// The object annotations in this sequence.
    pub fn annotations(&self) -> &Annotations {
        &self.annotations
    }

    /// The class list associated with this sequence.
    pub fn classes(&self) -> &Classes {
        &self.classes
    }

    /// Federated evaluation: categories confirmed absent in this sequence.
    pub fn neg_category_ids(&self) -> &[u64] {
        &self.neg_category_ids
    }

    /// Federated evaluation: categories not exhaustively annotated in this sequence.
    pub fn not_exhaustive_category_ids(&self) -> &[u64] {
        &self.not_exhaustive_category_ids
    }

    /// Synthesized frame [`Image`] entries, always of length `num_frames`.
    pub fn frames(&self) -> &[Image] {
        &self.frames
    }

    /// Index from 1-based `frame_id` (`1..=num_frames`) to annotation row indices.
    pub fn frame_index(&self) -> &GroupIndex<u64> {
        &self.frame_index
    }

    /// The underlying Seam 1 [`ColumnStore`] (unit table = frames, child `"objects"` = annotations).
    ///
    /// Materialized lazily on first access so sequences that never inspect the
    /// column store avoid duplicating frame metadata.
    pub fn store(&self) -> &ColumnStore {
        self.store.get_or_init(|| {
            build_store(
                self.id,
                self.num_frames,
                self.width,
                self.height,
                &self.annotations,
            )
            .expect("Sequence invariants validated at construction")
        })
    }

    /// Number of frames (alias for [`num_frames`](Self::num_frames)).
    pub fn len(&self) -> usize {
        self.num_frames
    }

    /// Whether the sequence has zero frames.
    pub fn is_empty(&self) -> bool {
        self.num_frames == 0
    }

    /// Merges class lists across `sequences`, preserving first-seen class order
    /// and checking that no two sequences define different names for the same
    /// category id.
    ///
    /// If every non-empty sequence carries an identical [`Classes`], that list
    /// is returned directly. Returns an empty [`Classes`] if all sequences have
    /// empty class lists.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if two sequences define different names
    /// for the same category id.
    pub fn merge_classes(sequences: &[Sequence]) -> Result<Classes> {
        let mut non_empty = sequences
            .iter()
            .map(Sequence::classes)
            .filter(|c| !c.is_empty());
        let Some(first) = non_empty.next() else {
            return Ok(Classes::default());
        };
        if non_empty.clone().all(|c| c == first) {
            return Ok(first.clone());
        }
        let mut cats: Vec<types::Category> = Vec::new();
        let mut by_id: rustc_hash::FxHashMap<u64, usize> = rustc_hash::FxHashMap::default();
        for classes in std::iter::once(first).chain(non_empty) {
            for cat in classes.to_categories() {
                if let Some(&idx) = by_id.get(&cat.id) {
                    if cats[idx].name != cat.name {
                        return Err(Error::InvalidInput(format!(
                            "sequences disagree on class {} ({:?} vs {:?}); pass classes explicitly",
                            cat.id, cats[idx].name, cat.name
                        )));
                    }
                } else {
                    by_id.insert(cat.id, cats.len());
                    cats.push(cat);
                }
            }
        }
        Classes::from_categories(cats)
    }

    /// A dataset of this sequence alone. Its frames keep their image ids,
    /// which [`Dataset::from_sequences`](super::Dataset::from_sequences)
    /// would number from 1.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the sequence has more annotations than a
    /// dataset can index.
    pub fn to_dataset(&self) -> Result<super::Dataset> {
        super::Dataset::from_numbered_sequences(self.classes.clone(), vec![self.clone()])
    }

    /// Updates this sequence's id and frame image ids after combining sequences into a `Dataset`.
    pub(super) fn renumber(&mut self, seq_id: u64, frame_offset: u64) {
        self.id = seq_id;
        for (i, frame) in self.frames.iter_mut().enumerate() {
            frame.set_id(frame_offset + i as u64 + 1);
        }
        self.store.take();
    }

    /// Replaces this sequence's annotations and classes (used by `Dataset::rebuilt` / `map_labels`).
    pub(super) fn with_filtered_annotations(
        &self,
        annotations: Annotations,
        classes: Classes,
    ) -> Self {
        let frame_index = build_frame_index(&annotations);
        Self {
            id: self.id,
            name: self.name.clone(),
            num_frames: self.num_frames,
            width: self.width,
            height: self.height,
            frame_rate: self.frame_rate,
            annotations,
            classes,
            frames: self.frames.clone(),
            neg_category_ids: self.neg_category_ids.clone(),
            not_exhaustive_category_ids: self.not_exhaustive_category_ids.clone(),
            frame_index,
            store: OnceLock::new(),
        }
    }
}

/// One [`Image`] per frame, with ids from 1 and no size.
fn build_frames(name: &str, num_frames: usize) -> Result<Vec<Image>> {
    let mut frames = Vec::new();
    frames.try_reserve_exact(num_frames).map_err(|_| {
        Error::InvalidInput(format!(
            "sequence {name:?}: {num_frames} frames are more than memory can hold"
        ))
    })?;
    frames.extend((1..=num_frames as u64).map(|id| {
        Image::of(
            types::Image {
                id,
                ..Default::default()
            },
            ImageKeys::default(),
        )
    }));
    Ok(frames)
}

fn build_frame_index(annotations: &Annotations) -> GroupIndex<u64> {
    match annotations.frame_ids() {
        Some(frame_ids) if !annotations.is_empty() => {
            GroupIndex::build(annotations.len(), |i| frame_ids[i])
        }
        _ => GroupIndex::default(),
    }
}

fn build_store(
    seq_id: u64,
    num_frames: usize,
    width: Option<u32>,
    height: Option<u32>,
    annotations: &Annotations,
) -> Result<ColumnStore> {
    let mut units = ColumnTable::new(num_frames);
    let frame_indices: Vec<u64> = (1..=num_frames as u64).collect();
    units.insert_full(cols::FRAME_INDEX, ColumnData::U64(frame_indices))?;
    units.insert_full(cols::SEQUENCE_ID, ColumnData::U64(vec![seq_id; num_frames]))?;
    units.insert_full(
        cols::WIDTH,
        ColumnData::U32(vec![width.unwrap_or(0); num_frames]),
    )?;
    units.insert_full(
        cols::HEIGHT,
        ColumnData::U32(vec![height.unwrap_or(0); num_frames]),
    )?;

    let unit_idx = annotations
        .frame_ids()
        .map(|fids| {
            fids.iter()
                .map(|&f| {
                    let zero = f
                        .checked_sub(1)
                        .ok_or_else(|| Error::InvalidInput(format!("frame_id {f} must be >= 1")))?;
                    u32::try_from(zero)
                        .map_err(|_| Error::InvalidInput(format!("frame_id {f} exceeds u32 range")))
                })
                .collect::<Result<Vec<u32>>>()
        })
        .transpose()?;
    let child = ChildTable::from_shared(Arc::clone(annotations.shared_table()), unit_idx)?;
    let mut store = ColumnStore::new(units);
    store.insert_child("objects", child);
    Ok(store)
}

#[derive(Deserialize)]
struct SequenceRepr {
    id: u64,
    name: String,
    num_frames: usize,
    width: Option<u32>,
    height: Option<u32>,
    frame_rate: Option<f64>,
    annotations: Annotations,
    classes: Classes,
    frames: Vec<Image>,
    #[serde(default)]
    neg_category_ids: Vec<u64>,
    #[serde(default)]
    not_exhaustive_category_ids: Vec<u64>,
}

impl<'de> Deserialize<'de> for Sequence {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let repr = SequenceRepr::deserialize(deserializer)?;
        validate_sequence_invariants(&repr.name, repr.num_frames, &repr.annotations)
            .map_err(serde::de::Error::custom)?;
        if repr.width == Some(0) {
            return Err(serde::de::Error::custom(format!(
                "sequence {:?}: width must be positive, got 0",
                repr.name
            )));
        }
        if repr.height == Some(0) {
            return Err(serde::de::Error::custom(format!(
                "sequence {:?}: height must be positive, got 0",
                repr.name
            )));
        }
        let frame_index = build_frame_index(&repr.annotations);
        Ok(Self {
            id: repr.id,
            name: repr.name,
            num_frames: repr.num_frames,
            width: repr.width,
            height: repr.height,
            frame_rate: repr.frame_rate,
            annotations: repr.annotations,
            classes: repr.classes,
            frames: repr.frames,
            neg_category_ids: repr.neg_category_ids,
            not_exhaustive_category_ids: repr.not_exhaustive_category_ids,
            frame_index,
            store: OnceLock::new(),
        })
    }
}
