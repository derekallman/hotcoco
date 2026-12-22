//! The sequences of a video dataset, and the keys a record names its frame
//! and its track by.
//!
//! A COCO file holds a video dataset when its top level has a `videos` list.
//! Every image is then a frame: its `video_id` names its sequence, and its
//! `frame_index` is the frame's number there, or the frames are numbered from
//! 0 in file order. An annotation's `track_id` says which object of the
//! sequence it is.
//!
//! Without a `videos` list, a `video_id` or `frame_index` on an image is an
//! unknown key like any other.

use rustc_hash::FxHashMap;
use serde_json::Value;

use super::dataset::Image;
use super::objects::{Fill, Role};
use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::types::{Extra, Lacking, deserialize_id, deserialize_uint, frame_key};

/// An error unless predictions name their images in one way: by `image_ids`,
/// or by `sequence_ids` and `frame_ids` together. Annotations take neither of
/// the two, because a dataset reads them from its images.
pub(super) fn by_frame(role: Role, image: bool, sequence: bool, frame: bool) -> Result<()> {
    let why = match (role, sequence, frame) {
        (_, false, false) => return Ok(()),
        (Role::Annotations, ..) => {
            "annotations take no sequence_ids and no frame_ids: a dataset reads both from the \
             image each object is on"
        }
        _ if image => {
            "predictions name their images by image_ids or by sequence_ids and frame_ids, and \
             these have both"
        }
        (Role::Predictions, true, true) => return Ok(()),
        _ => "sequence_ids and frame_ids go together: it takes both to name an image",
    };
    Err(Error::InvalidInput(why.into()))
}

/// The id `value` spells: a number by the rule of every id, or text, which
/// `names` then has.
fn id_of(value: &Value, names: &mut IdNames) -> std::result::Result<u64, String> {
    match value {
        Value::String(text) => names.add(text).map_err(|e| e.to_string()),
        other => deserialize_id(other).map_err(|e| e.to_string()),
    }
}

/// Whether `value` is how a file says there is no track: `null`, or a
/// negative number, as a detection that no tracker took has.
fn is_no_track(value: &Value) -> bool {
    value.is_null() || value.as_i64().is_some_and(|id| id < 0)
}

/// Reads the columns of a video from the unknown keys of records, row by row.
pub(super) struct VideoFields {
    role: Role,
    /// Whether the records name their images by sequence and frame. Records
    /// that have an `image_id` keep a `video_id` as an unknown key.
    by_frame: bool,
    /// The texts of the ids read so far, and those it was made with.
    pub(super) names: IdNames,
    pub(super) track_ids: Fill<u64>,
    pub(super) sequence_ids: Fill<u64>,
    pub(super) frame_ids: Fill<u64>,
    pub(super) visibility: Fill<f64>,
    pub(super) ignore: Fill<bool>,
}

impl VideoFields {
    pub(super) fn new(rows: usize, role: Role, lacking: Lacking, names: IdNames) -> Self {
        VideoFields {
            role,
            by_frame: lacking.image_ids,
            names,
            track_ids: Fill::new(rows),
            sequence_ids: Fill::new(rows),
            frame_ids: Fill::new(rows),
            visibility: Fill::new(rows),
            ignore: Fill::new(rows),
        }
    }

    /// Reads row `row` from `extra`, its record's unknown keys, and gives back
    /// those that are in no column.
    ///
    /// A `visibility` that is no number and an `ignore` that is neither a bool
    /// nor 0 or 1 are left as they are: other formats use both names.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput`, naming the record and the key, for a `track_id`,
    /// `video_id`, or `frame_index` that is no id.
    pub(super) fn push(&mut self, row: usize, extra: Extra) -> Result<Extra> {
        let ours = self.role == Role::Annotations;
        let by_frame = self.by_frame;
        let reads = |key: &str, value: &Value| match key {
            frame_key::TRACK => !is_no_track(value),
            frame_key::SEQUENCE | frame_key::FRAME => by_frame,
            frame_key::VISIBILITY => ours && value.is_number(),
            frame_key::IGNORE => {
                ours && (value.is_boolean() || matches!(value.as_u64(), Some(0 | 1)))
            }
            _ => false,
        };
        let (mut track, mut sequence, mut frame) = (None, None, None);
        let (mut visibility, mut ignore) = (None, None);
        let kept = if extra.iter().any(|(key, value)| reads(key, value)) {
            let mut kept = Vec::with_capacity(extra.len());
            for (key, value) in extra {
                if !reads(&key, &value) {
                    kept.push((key, value));
                    continue;
                }
                let named = |why: String| self.role.error(row, &key, &why);
                match key.as_str() {
                    frame_key::TRACK => {
                        track = Some(id_of(&value, &mut self.names).map_err(named)?);
                    }
                    frame_key::SEQUENCE => {
                        sequence = Some(id_of(&value, &mut self.names).map_err(named)?);
                    }
                    frame_key::FRAME => {
                        frame = Some(
                            deserialize_uint(&value)
                                .map_err(|e: serde_json::Error| named(e.to_string()))?,
                        );
                    }
                    frame_key::VISIBILITY => visibility = value.as_f64(),
                    _ => ignore = Some(value.as_bool().unwrap_or(value.as_u64() == Some(1))),
                }
            }
            kept.into_iter().collect()
        } else {
            extra
        };
        self.track_ids.push(track);
        self.sequence_ids.push(sequence);
        self.frame_ids.push(frame);
        self.visibility.push(visibility);
        self.ignore.push(ignore);
        Ok(kept)
    }
}

impl Role {
    /// The error for the value under `key` of the record at `row`.
    fn error(self, row: usize, key: &str, why: &str) -> Error {
        let list = match self {
            Role::Annotations => "annotations",
            Role::Predictions => "records",
        };
        field_error(list, row, key, why)
    }
}

/// The error for the value under `key` of the record at `at` in `list`, in
/// the words a bad field of any record gets.
fn field_error(list: &str, at: usize, key: &str, why: &str) -> Error {
    Error::InvalidInput(format!("{list}[{at}]: field '{key}': {why}"))
}

/// One video of a dataset: its facts, as the `videos` list of the file has
/// them. Its frames are the images whose
/// [`sequence_id`](super::dataset::Image::sequence_id) is its id, which
/// [`Dataset::frames_of`](super::dataset::Dataset::frames_of) gives in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Sequence {
    id: u64,
    name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    frame_rate: Option<f64>,
    /// `neg_category_ids`, `None` when the file does not have the key.
    absent: Option<Vec<u64>>,
    /// `not_exhaustive_category_ids`, as above.
    partial: Option<Vec<u64>>,
    extra: Extra,
}

impl Sequence {
    /// A sequence with the id `id` and nothing else known.
    pub(super) fn new(id: u64) -> Self {
        Sequence {
            id,
            name: None,
            width: None,
            height: None,
            frame_rate: None,
            absent: None,
            partial: None,
            extra: Extra::new(),
        }
    }

    /// The sequence of one entry of a `videos` list. `names` gets the texts of
    /// its ids.
    ///
    /// # Errors
    ///
    /// The key of the value that cannot be read, and why; `id` when there is
    /// none.
    fn read(record: Extra, names: &mut IdNames) -> std::result::Result<Self, (String, String)> {
        let mut out = Sequence::new(0);
        let mut has_id = false;
        let mut extra = Vec::new();
        for (key, value) in record {
            let result = match key.as_str() {
                "id" => {
                    has_id = true;
                    id_of(&value, names).map(|id| out.id = id)
                }
                _ if value.is_null() => {
                    extra.push((key, value));
                    continue;
                }
                "name" => match value {
                    Value::String(name) => {
                        out.name = Some(name);
                        Ok(())
                    }
                    other => Err(format!("expected a string, got {other}")),
                },
                "width" => whole(&value).map(|width| out.width = Some(width)),
                "height" => whole(&value).map(|height| out.height = Some(height)),
                "frame_rate" => match value.as_f64() {
                    Some(rate) => {
                        out.frame_rate = Some(rate);
                        Ok(())
                    }
                    None => Err(format!("expected a number, got {value}")),
                },
                "neg_category_ids" => ids_of(&value, names).map(|ids| out.absent = Some(ids)),
                "not_exhaustive_category_ids" => {
                    ids_of(&value, names).map(|ids| out.partial = Some(ids))
                }
                _ => {
                    extra.push((key, value));
                    continue;
                }
            };
            result.map_err(|why| (key, why))?;
        }
        if !has_id {
            return Err(("id".into(), "missing".into()));
        }
        out.extra = extra.into_iter().collect();
        Ok(out)
    }

    /// The sequence as the entry of a `videos` list, its ids as `names` has
    /// them: the inverse of [`read`](Self::read).
    pub(super) fn record(&self, names: &IdNames) -> Extra {
        let id = |&id: &u64| match names.text(id) {
            Some(text) => Value::from(text),
            None => Value::from(id),
        };
        let ids = |ids: &Vec<u64>| ids.iter().map(id).collect::<Value>();
        [
            ("id", Some(id(&self.id))),
            ("name", self.name.as_deref().map(Value::from)),
            ("width", self.width.map(Value::from)),
            ("height", self.height.map(Value::from)),
            ("frame_rate", self.frame_rate.map(Value::from)),
            ("neg_category_ids", self.absent.as_ref().map(ids)),
            (
                "not_exhaustive_category_ids",
                self.partial.as_ref().map(ids),
            ),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), value?)))
        .chain(self.extra.iter().cloned())
        .collect()
    }

    /// The sequence's id, which its images carry as `video_id`.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The sequence's name, or `None` when the file gives none.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// The width in pixels, or `None` when the file gives none or gives 0.
    pub fn width(&self) -> Option<u32> {
        self.width.filter(|&width| width != 0)
    }

    /// The height in pixels, or `None` when the file gives none or gives 0.
    pub fn height(&self) -> Option<u32> {
        self.height.filter(|&height| height != 0)
    }

    /// The frames per second, or `None` when the file does not say.
    pub fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }

    /// The classes known to be absent from this sequence. The file key is
    /// `neg_category_ids`.
    pub fn absent_labels(&self) -> &[u64] {
        self.absent.as_deref().unwrap_or_default()
    }

    /// The classes not fully marked in this sequence. The file key is
    /// `not_exhaustive_category_ids`.
    pub fn partial_labels(&self) -> &[u64] {
        self.partial.as_deref().unwrap_or_default()
    }

    /// Every other key of the sequence's record, in file order.
    pub fn extra(&self) -> &Extra {
        &self.extra
    }

    /// The two lists of labels, for a caller that relabels them.
    pub(super) fn label_lists(&mut self) -> [&mut Option<Vec<u64>>; 2] {
        [&mut self.absent, &mut self.partial]
    }
}

/// A size in pixels.
fn whole(value: &Value) -> std::result::Result<u32, String> {
    deserialize_uint(value).map_err(|e: serde_json::Error| e.to_string())
}

fn ids_of(value: &Value, names: &mut IdNames) -> std::result::Result<Vec<u64>, String> {
    match value {
        Value::Array(ids) => ids.iter().map(|id| id_of(id, names)).collect(),
        other => Err(format!("expected a list of ids, got {other}")),
    }
}

/// The sequences of a `videos` list, whose ids are all different. `names` gets
/// the texts of their ids.
///
/// # Errors
///
/// `Error::InvalidInput`, naming the entry and the key, for a value that
/// cannot be read, for an entry without an `id`, and for two entries with one
/// id.
pub(super) fn read_sequences(videos: Vec<Extra>, names: &mut IdNames) -> Result<Vec<Sequence>> {
    let mut seen = FxHashMap::default();
    let mut sequences = Vec::with_capacity(videos.len());
    for (at, video) in videos.into_iter().enumerate() {
        let sequence = Sequence::read(video, names).map_err(|(key, why)| {
            if key == "id" && why == "missing" {
                Error::InvalidInput(format!("videos[{at}]: dict missing 'id'"))
            } else {
                field_error("videos", at, &key, &why)
            }
        })?;
        if let Some(first) = seen.insert(sequence.id, at) {
            return Err(Error::InvalidInput(format!(
                "videos[{first}] and videos[{at}] both have the id {}: each sequence needs its \
                 own",
                names.show(sequence.id)
            )));
        }
        sequences.push(sequence);
    }
    names.check_one_kind("the video ids", sequences.iter().map(Sequence::id))?;
    Ok(sequences)
}

/// Gives each of `images` its place in one of `sequences`, read from its
/// `video_id` and `frame_index`. In a sequence whose images have no
/// `frame_index`, a frame's number is its position, from 0 in file order, and
/// its record gets it.
///
/// Does nothing without sequences: the images are stills.
///
/// # Errors
///
/// `Error::InvalidInput`, naming the image, when one is in no sequence, when
/// a value is no id, and when some images of a sequence have a `frame_index`
/// and others do not.
pub(super) fn place_images(
    images: &mut [Image],
    sequences: &[Sequence],
    names: &mut IdNames,
) -> Result<()> {
    if sequences.is_empty() {
        return Ok(());
    }
    /// Whether the images of a sequence are numbered, and how many there are.
    #[derive(Default)]
    struct Frames {
        numbered: bool,
        count: u64,
    }
    let mut frames: FxHashMap<u64, Frames> = (sequences.iter())
        .map(|sequence| (sequence.id, Frames::default()))
        .collect();
    for (at, image) in images.iter_mut().enumerate() {
        let error = |key: &str, why: &str| field_error("images", at, key, why);
        let extra = image.extra();
        let given = |key: &str| extra.get(key).filter(|value| !value.is_null());
        let Some(video) = given(frame_key::SEQUENCE) else {
            return Err(Error::InvalidInput(format!(
                "images[{at}] (id {}) has no video_id, and the dataset has a videos list: \
                 every image of a video dataset is a frame of one of them",
                names.show(image.id())
            )));
        };
        let sequence = id_of(video, names).map_err(|why| error(frame_key::SEQUENCE, &why))?;
        let Some(known) = frames.get_mut(&sequence) else {
            let id = names.show(sequence);
            return Err(error(
                frame_key::SEQUENCE,
                &format!("no video has the id {id}"),
            ));
        };
        let index = given(frame_key::FRAME)
            .map(deserialize_uint)
            .transpose()
            .map_err(|e: serde_json::Error| error(frame_key::FRAME, &e.to_string()))?;
        if known.count == 0 {
            known.numbered = index.is_some();
        } else if known.numbered != index.is_some() {
            return Err(Error::InvalidInput(format!(
                "images[{at}] (id {}): some frames of video {} have a frame_index and others \
                 do not: give every frame of a video one, or none",
                names.show(image.id()),
                names.show(sequence)
            )));
        }
        image.place(sequence, index.unwrap_or(known.count));
        known.count += 1;
    }
    Ok(())
}
