//! A ground truth: images, classes, and the annotations on them.
//!
//! [`Dataset`] wraps the three lists of a COCO file. Its annotations are one
//! [`Annotations`] holding every object, and an index gives each image its
//! rows. A dataset is immutable: every operation returns a new one.
//!
//! [`types::Dataset`] is the file format.
//! [`Dataset::from_records`] followed by [`Dataset::to_records`] gives back
//! the records it was given.
//!
//! An [`Image`] also knows which keys its record was read with, which a
//! [`types::Image`] cannot say, so [`Dataset::save`] writes a file back with
//! the keys it had. [`Image::written`] is that rule.

use std::path::Path;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::classes::Classes;
use super::objects::{Annotations, ObjectFilter, RecordKeys, WrittenRecord};
use crate::ann_index::{AnnIndex, IdIndex};
use crate::coco::{
    AreaRule, COCO, GroundTruthColumns, GroundTruthSource, GtView, OffsetIds, sample_image_ids,
    split_image_ids,
};
use crate::error::{Error, Result};
use crate::id_names::{IdNames, WrittenId, WrittenIds, reading};
use crate::mask::MaskView;
use crate::quality::{DatasetStats, HealthReport};
use crate::table::GroundTruthTable;
use crate::types::{
    self, Annotation, Category, Extra, Info, License, deserialize_id, deserialize_id_vec,
    deserialize_opt_uint, deserialize_uint,
};

/// The keys of an image record whose field has no "absent" value of its own:
/// an empty `file_name` or list and a zero `height` or `width` are also what
/// a record without the key holds. See [`Image::written`].
///
/// A small set: [`ImageKeys::default`] is none of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ImageKeys(u8);

impl ImageKeys {
    /// `file_name`.
    pub const FILE_NAME: ImageKeys = ImageKeys(1);
    /// `height`.
    pub const HEIGHT: ImageKeys = ImageKeys(1 << 1);
    /// `width`.
    pub const WIDTH: ImageKeys = ImageKeys(1 << 2);
    /// `neg_category_ids`.
    pub const NEG_CATEGORY_IDS: ImageKeys = ImageKeys(1 << 3);
    /// `not_exhaustive_category_ids`.
    pub const NOT_EXHAUSTIVE_CATEGORY_IDS: ImageKeys = ImageKeys(1 << 4);

    /// Whether every key of `keys` is in the set.
    pub fn has(self, keys: ImageKeys) -> bool {
        self.0 & keys.0 == keys.0
    }

    /// Adds `keys` to the set.
    pub fn insert(&mut self, keys: ImageKeys) {
        self.0 |= keys.0;
    }

    /// The set with `keys` added when `on`, and as it is otherwise.
    #[must_use]
    pub fn with(self, keys: ImageKeys, on: bool) -> Self {
        if on { ImageKeys(self.0 | keys.0) } else { self }
    }
}

/// One image and its facts.
///
/// Written, by its `Serialize`, as its record with the keys
/// [`written`](Self::written) names and the optional fields that have a
/// value; read, by its `Deserialize`, as [`types::Image`] is, noting which
/// keys the record had.
///
/// An id that is text is a number here, and [`Dataset::id_names`] has the text
/// of it.
#[derive(Debug, Clone)]
pub struct Image {
    record: types::Image,
    /// The keys the record was read with. A record that came without them
    /// has none, and [`written`](Self::written) then goes by the values.
    given: ImageKeys,
}

/// The same record, written with the same keys.
impl crate::json::Record for Image {}

impl PartialEq for Image {
    fn eq(&self, other: &Self) -> bool {
        self.record == other.record && self.written() == other.written()
    }
}

impl Image {
    /// The image of `record`, read with the keys `given`.
    fn of(record: types::Image, given: ImageKeys) -> Self {
        Image { record, given }
    }

    /// Writes the image as its record, with its ids as `names` has them.
    fn write<S: Serializer>(
        &self,
        names: &IdNames,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Out<'a> {
            id: WrittenId<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            file_name: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            height: Option<u32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            width: Option<u32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            license: Option<u64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            coco_url: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            flickr_url: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            date_captured: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            neg_category_ids: Option<WrittenIds<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            not_exhaustive_category_ids: Option<WrittenIds<'a>>,
            #[serde(flatten, skip_serializing_if = "Extra::is_empty")]
            extra: &'a Extra,
        }
        let (record, keys) = (&self.record, self.written());
        Out {
            id: names.written(record.id),
            file_name: keys
                .has(ImageKeys::FILE_NAME)
                .then_some(record.file_name.as_str()),
            height: keys.has(ImageKeys::HEIGHT).then_some(record.height),
            width: keys.has(ImageKeys::WIDTH).then_some(record.width),
            license: record.license,
            coco_url: record.coco_url.as_deref(),
            flickr_url: record.flickr_url.as_deref(),
            date_captured: record.date_captured.as_deref(),
            neg_category_ids: keys.has(ImageKeys::NEG_CATEGORY_IDS).then_some(WrittenIds {
                names,
                ids: &record.neg_category_ids,
            }),
            not_exhaustive_category_ids: keys
                .has(ImageKeys::NOT_EXHAUSTIVE_CATEGORY_IDS)
                .then_some(WrittenIds {
                    names,
                    ids: &record.not_exhaustive_category_ids,
                }),
            extra: &record.extra,
        }
        .serialize(serializer)
    }

    /// The image as the record of a COCO file. The record does not say which
    /// keys it was read with: [`written`](Self::written) does.
    pub fn record(&self) -> &types::Image {
        &self.record
    }

    /// The keys a written record has: each one the record was read with, and
    /// each whose field holds a value. The one rule for writing an image of
    /// a [`Dataset`], to JSON and to a Python dict alike, so an image read
    /// without a key is written without it.
    pub fn written(&self) -> ImageKeys {
        let record = &self.record;
        self.given
            .with(ImageKeys::FILE_NAME, !record.file_name.is_empty())
            .with(ImageKeys::HEIGHT, record.height != 0)
            .with(ImageKeys::WIDTH, record.width != 0)
            .with(
                ImageKeys::NEG_CATEGORY_IDS,
                !record.neg_category_ids.is_empty(),
            )
            .with(
                ImageKeys::NOT_EXHAUSTIVE_CATEGORY_IDS,
                !record.not_exhaustive_category_ids.is_empty(),
            )
    }

    /// The image's id, which annotations and predictions carry as
    /// `image_ids`.
    pub fn id(&self) -> u64 {
        self.record.id
    }

    /// The image's file name, or `None` when the file gives none or gives
    /// an empty one.
    pub fn file_name(&self) -> Option<&str> {
        (!self.record.file_name.is_empty()).then_some(self.record.file_name.as_str())
    }

    /// The width in pixels, or `None` when the file gives none or gives 0.
    pub fn width(&self) -> Option<u32> {
        (self.record.width != 0).then_some(self.record.width)
    }

    /// The height in pixels, or `None` when the file gives none or gives 0.
    pub fn height(&self) -> Option<u32> {
        (self.record.height != 0).then_some(self.record.height)
    }

    /// The id of the image's license.
    pub fn license(&self) -> Option<u64> {
        self.record.license
    }

    /// The image's COCO URL.
    pub fn coco_url(&self) -> Option<&str> {
        self.record.coco_url.as_deref()
    }

    /// The image's Flickr URL.
    pub fn flickr_url(&self) -> Option<&str> {
        self.record.flickr_url.as_deref()
    }

    /// When the image was captured, as the file writes it.
    pub fn date_captured(&self) -> Option<&str> {
        self.record.date_captured.as_deref()
    }

    /// LVIS: the classes known to be absent from this image. The file key is
    /// `neg_category_ids`.
    pub fn absent_labels(&self) -> &[u64] {
        &self.record.neg_category_ids
    }

    /// LVIS: the classes not fully marked in this image. The file key is
    /// `not_exhaustive_category_ids`.
    pub fn partial_labels(&self) -> &[u64] {
        &self.record.not_exhaustive_category_ids
    }

    /// The image record's keys outside the COCO schema, in file order.
    pub fn extra(&self) -> &Extra {
        &self.record.extra
    }
}

/// A key of an image record: one of [`types::Image`]'s fields, or any other.
enum ImageKey {
    Id,
    FileName,
    Height,
    Width,
    License,
    CocoUrl,
    FlickrUrl,
    DateCaptured,
    NegCategoryIds,
    NotExhaustiveCategoryIds,
    Other(String),
}

impl ImageKey {
    /// The key's name and its bit in the set of keys a record has shown;
    /// `None` for a key outside the schema, which may repeat.
    fn field(&self) -> Option<(&'static str, u16)> {
        let (name, at) = match self {
            ImageKey::Id => ("id", 0),
            ImageKey::FileName => ("file_name", 1),
            ImageKey::Height => ("height", 2),
            ImageKey::Width => ("width", 3),
            ImageKey::License => ("license", 4),
            ImageKey::CocoUrl => ("coco_url", 5),
            ImageKey::FlickrUrl => ("flickr_url", 6),
            ImageKey::DateCaptured => ("date_captured", 7),
            ImageKey::NegCategoryIds => ("neg_category_ids", 8),
            ImageKey::NotExhaustiveCategoryIds => ("not_exhaustive_category_ids", 9),
            ImageKey::Other(_) => return None,
        };
        Some((name, 1 << at))
    }
}

impl<'de> Deserialize<'de> for ImageKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = ImageKey;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a key of an image record")
            }

            fn visit_str<E: de::Error>(self, key: &str) -> std::result::Result<ImageKey, E> {
                Ok(match key {
                    "id" => ImageKey::Id,
                    "file_name" => ImageKey::FileName,
                    "height" => ImageKey::Height,
                    "width" => ImageKey::Width,
                    "license" => ImageKey::License,
                    "coco_url" => ImageKey::CocoUrl,
                    "flickr_url" => ImageKey::FlickrUrl,
                    "date_captured" => ImageKey::DateCaptured,
                    "neg_category_ids" => ImageKey::NegCategoryIds,
                    "not_exhaustive_category_ids" => ImageKey::NotExhaustiveCategoryIds,
                    other => ImageKey::Other(other.to_string()),
                })
            }
        }

        deserializer.deserialize_identifier(KeyVisitor)
    }
}

/// A value read by one of [`types::Image`]'s field rules, for
/// [`MapAccess::next_value`].
struct Uint<T>(T);
struct OptUint(Option<u64>);
struct Id(u64);
struct IdVec(Vec<u64>);

impl<'de, T: TryFrom<u64>> Deserialize<'de> for Uint<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        deserialize_uint(d).map(Uint)
    }
}

impl<'de> Deserialize<'de> for OptUint {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        deserialize_opt_uint(d).map(OptUint)
    }
}

impl<'de> Deserialize<'de> for Id {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        deserialize_id(d).map(Id)
    }
}

impl<'de> Deserialize<'de> for IdVec {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        deserialize_id_vec(d).map(IdVec)
    }
}

/// Reads an image record as [`types::Image`]'s derived `Deserialize` reads
/// it, field for field and error for error, and notes which keys it had: a
/// record cannot say that of a field left at its default.
///
/// Written out, not derived over a struct of `Option`s: a record is read
/// straight into its fields, on the one thread that reads a file's images.
impl<'de> Deserialize<'de> for Image {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ImageVisitor;

        impl<'de> Visitor<'de> for ImageVisitor {
            type Value = Image;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("struct Image")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Image, A::Error> {
                let mut record = types::Image::default();
                let mut seen = 0u16;
                let mut extra: Vec<(String, serde_json::Value)> = Vec::new();
                while let Some(key) = map.next_key::<ImageKey>()? {
                    if let Some((name, bit)) = key.field() {
                        if seen & bit != 0 {
                            return Err(de::Error::duplicate_field(name));
                        }
                        seen |= bit;
                    }
                    match key {
                        ImageKey::Id => record.id = map.next_value::<Id>()?.0,
                        ImageKey::FileName => record.file_name = map.next_value()?,
                        ImageKey::Height => record.height = map.next_value::<Uint<u32>>()?.0,
                        ImageKey::Width => record.width = map.next_value::<Uint<u32>>()?.0,
                        ImageKey::License => record.license = map.next_value::<OptUint>()?.0,
                        ImageKey::CocoUrl => record.coco_url = map.next_value()?,
                        ImageKey::FlickrUrl => record.flickr_url = map.next_value()?,
                        ImageKey::DateCaptured => record.date_captured = map.next_value()?,
                        ImageKey::NegCategoryIds => {
                            record.neg_category_ids = map.next_value::<IdVec>()?.0;
                        }
                        ImageKey::NotExhaustiveCategoryIds => {
                            record.not_exhaustive_category_ids = map.next_value::<IdVec>()?.0;
                        }
                        ImageKey::Other(key) => extra.push((key, map.next_value()?)),
                    }
                }
                let has = |key: ImageKey| key.field().is_some_and(|(_, bit)| seen & bit != 0);
                if !has(ImageKey::Id) {
                    return Err(de::Error::missing_field("id"));
                }
                // A repeated key keeps its last value, as `Extra` reads one.
                record.extra = extra.into_iter().collect();
                let given = ImageKeys::default()
                    .with(ImageKeys::FILE_NAME, has(ImageKey::FileName))
                    .with(ImageKeys::HEIGHT, has(ImageKey::Height))
                    .with(ImageKeys::WIDTH, has(ImageKey::Width))
                    .with(ImageKeys::NEG_CATEGORY_IDS, has(ImageKey::NegCategoryIds))
                    .with(
                        ImageKeys::NOT_EXHAUSTIVE_CATEGORY_IDS,
                        has(ImageKey::NotExhaustiveCategoryIds),
                    );
                Ok(Image::of(record, given))
            }
        }

        deserializer.deserialize_map(ImageVisitor)
    }
}

impl Serialize for Image {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.write(&IdNames::default(), serializer)
    }
}

/// An [`Image`] as [`Dataset::save`] writes it: its `Serialize`, with its ids
/// as the dataset has them.
struct WrittenImage<'a>(&'a Image, &'a IdNames);

impl Serialize for WrittenImage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.write(self.1, serializer)
    }
}

/// A [`Category`] written with the keys it holds: no `name` when it is
/// empty, and no key for an optional field that is `None`.
///
/// [`Category`]'s own `Serialize` writes every key, `null` for one it lacks:
/// that is what [`COCO`] saves and what a pickled `StreamingEval` carries,
/// and both are pinned. This is the writer of [`Dataset::save`].
struct WrittenCategory<'a>(&'a Category, &'a IdNames);

impl Serialize for WrittenCategory<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Out<'a> {
            id: WrittenId<'a>,
            #[serde(skip_serializing_if = "str::is_empty")]
            name: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            supercategory: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            skeleton: Option<&'a [[u32; 2]]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            keypoints: Option<&'a [String]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            frequency: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            isthing: Option<bool>,
            #[serde(flatten, skip_serializing_if = "Extra::is_empty")]
            extra: &'a Extra,
        }
        let cat = self.0;
        Out {
            id: self.1.written(cat.id),
            name: &cat.name,
            supercategory: cat.supercategory.as_deref(),
            skeleton: cat.skeleton.as_deref(),
            keypoints: cat.keypoints.as_deref(),
            frequency: cat.frequency.as_deref(),
            isthing: cat.isthing,
            extra: &cat.extra,
        }
        .serialize(serializer)
    }
}

/// Each image's annotation rows, and each image id's position.
#[derive(Debug, Clone, Default)]
struct Index {
    /// Image id to position in the image list. An id that appears twice maps
    /// to its last position, as [`COCO`]'s lookup does.
    positions: FxHashMap<u64, usize>,
    /// `rows[offsets[p]..offsets[p + 1]]` are the rows of the image at `p`.
    offsets: Vec<usize>,
    rows: Vec<u32>,
}

impl Index {
    /// The index of `images` over the `image_ids` column. The caller has
    /// checked that the row count fits `u32`.
    fn build(images: &[Image], image_ids: &[u64]) -> Self {
        let mut positions =
            FxHashMap::with_capacity_and_hasher(images.len(), rustc_hash::FxBuildHasher);
        for (at, image) in images.iter().enumerate() {
            positions.insert(image.id(), at);
        }
        let mut offsets = vec![0usize; images.len() + 1];
        for id in image_ids {
            if let Some(&at) = positions.get(id) {
                offsets[at + 1] += 1;
            }
        }
        for at in 0..images.len() {
            offsets[at + 1] += offsets[at];
        }
        let mut next = offsets.clone();
        let mut rows = vec![0u32; offsets[images.len()]];
        for (row, id) in image_ids.iter().enumerate() {
            if let Some(&at) = positions.get(id) {
                rows[next[at]] = row as u32;
                next[at] += 1;
            }
        }
        Index {
            positions,
            offsets,
            rows,
        }
    }

    fn rows_of(&self, position: usize) -> &[u32] {
        match (self.offsets.get(position), self.offsets.get(position + 1)) {
            (Some(&start), Some(&end)) => &self.rows[start..end],
            _ => &[],
        }
    }
}

/// The warnings [`COCO`] records when it indexes a dataset with these
/// annotation ids and these unnamed categories, in its words. A dataset with
/// nothing to warn about, the usual case, costs one pass over the ids.
fn index_warnings(ids: &[u64], unnamed: &[u64]) -> Vec<String> {
    let ascending = ids.windows(2).all(|pair| pair[0] < pair[1]);
    let duplicated = !ascending && {
        let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), rustc_hash::FxBuildHasher);
        ids.iter().any(|&id| !seen.insert(id))
    };
    if !duplicated && unnamed.is_empty() {
        return Vec::new();
    }
    // The wording has one owner, `COCO::create_index`: index the ids and the
    // unnamed categories alone and read what it says.
    let annotations = if duplicated {
        ids.iter()
            .map(|&id| Annotation {
                id,
                ..Default::default()
            })
            .collect()
    } else {
        Vec::new()
    };
    let categories = unnamed
        .iter()
        .map(|&id| Category {
            id,
            ..Default::default()
        })
        .collect();
    COCO::from_dataset(types::Dataset {
        annotations,
        categories,
        ..Default::default()
    })
    .load_warnings()
    .to_vec()
}

/// How many shared names [`shared_names_warning`] spells out, and how many
/// ids of each.
const NAMES_SHOWN: usize = 5;

/// The load warning for classes that share a name, or `None` when every name
/// is one class's.
///
/// Ids identify a class, so sharing a name is not an error. The parent chain
/// and a filter by name go by name, though, and reach every class that has
/// it.
fn shared_names_warning(classes: &Classes) -> Option<String> {
    let mut order: Vec<&str> = Vec::new();
    let mut ids_of: FxHashMap<&str, Vec<u64>> = FxHashMap::default();
    for class in classes {
        ids_of
            .entry(class.name())
            .or_insert_with(|| {
                order.push(class.name());
                Vec::new()
            })
            .push(class.id());
    }
    // In the order each name first appears.
    let shared: Vec<(&str, &Vec<u64>)> = order
        .iter()
        .filter_map(|name| ids_of.get(name).map(|ids| (*name, ids)))
        .filter(|(_, ids)| ids.len() > 1)
        .collect();
    if shared.is_empty() {
        return None;
    }
    let listed: Vec<String> = shared
        .iter()
        .take(NAMES_SHOWN)
        .map(|(name, ids)| {
            let shown = ids.iter().take(NAMES_SHOWN);
            let mut shown: Vec<String> = shown
                .map(|&id| classes.id_names().show(id).to_string())
                .collect();
            if ids.len() > NAMES_SHOWN {
                shown.push(format!("and {} more", ids.len() - NAMES_SHOWN));
            }
            format!("'{name}' (ids {})", shown.join(", "))
        })
        .collect();
    let more = match shared.len().saturating_sub(NAMES_SHOWN) {
        0 => String::new(),
        n => format!(", and {n} more name(s)"),
    };
    Some(format!(
        "{} class name(s) are shared by more than one class: {}{more}. Ids identify a class, \
         so labels and filters by id are unaffected; a parent or a filter given by name means \
         every class with that name.",
        shared.len(),
        listed.join(", ")
    ))
}

/// A ground truth: a list of images, the class list, and every annotation.
///
/// ```no_run
/// use hotcoco::data::{Dataset, ObjectFilter};
/// # fn main() -> hotcoco::error::Result<()> {
/// let gt = Dataset::load(std::path::Path::new("instances_val2017.json"))?;
/// let first = gt.annotations_of(0);          // the first image's objects
/// let people = gt.filter(&ObjectFilter::new().labels([1]));
/// assert_eq!(people.len(), gt.len());        // every image is kept
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Dataset {
    /// The texts of the ids that are text: of images, of classes, and of
    /// annotations.
    names: IdNames,
    info: Option<Info>,
    licenses: Vec<License>,
    images: Vec<Image>,
    classes: Classes,
    /// The ids of the categories the file left unnamed. [`Classes`] names
    /// them; the records get their empty name back.
    unnamed: Vec<u64>,
    annotations: Annotations,
    index: Index,
    /// Every load warning: what indexing notices, classes that share a name,
    /// the segmentations these annotations hold that could not be read as
    /// masks, then what `noted` holds.
    warnings: Vec<String>,
    noted: Noted,
}

/// The same images, classes, annotations, `info`, and licenses, each in the
/// same order. What loading noticed is not compared.
impl PartialEq for Dataset {
    fn eq(&self, other: &Self) -> bool {
        self.images == other.images
            && self.classes == other.classes
            && self.unnamed == other.unnamed
            && self.info == other.info
            && self.licenses == other.licenses
            && self.annotations == other.annotations
    }
}

/// What [`Dataset::assemble`] makes a dataset of: the fields of one that the
/// others are not worked out from.
struct Parts {
    names: IdNames,
    info: Option<Info>,
    licenses: Vec<License>,
    images: Vec<Image>,
    classes: Classes,
    unnamed: Vec<u64>,
    annotations: Annotations,
    noted: Noted,
}

/// What a load noticed that the dataset's parts cannot be asked for again.
#[derive(Debug, Clone, Default)]
struct Noted {
    /// What reading the file noticed.
    file: Vec<String>,
}

impl Dataset {
    /// Loads COCO-shaped JSON, which includes LVIS files.
    ///
    /// # Errors
    ///
    /// The file's I/O and JSON errors, and the errors of
    /// [`from_records`](Self::from_records). A `NaN` or `Infinity` token is
    /// read as `null`, with a load warning.
    pub fn load(path: &Path) -> Result<Self> {
        let ((read, non_finite), names) = reading(|| crate::json::read_dataset_of::<Image>(path))?;
        let mut loaded = Self::from_parts(
            names,
            read.info,
            read.images,
            read.annotations,
            read.categories,
            read.licenses,
            true,
        )?;
        let n = non_finite.rewritten;
        if n > 0 {
            let warning = format!(
                "normalized {n} non-finite float value(s) (NaN/Infinity) to null while loading {}",
                path.display()
            );
            loaded.warnings.push(warning.clone());
            loaded.noted.file.push(warning);
        }
        Ok(loaded)
    }

    /// Builds a dataset from the records of a COCO file.
    ///
    /// A polygon takes its size from its image's `height` and `width`, and
    /// keeps `(0, 0)` when the dataset has no such image. An annotation on an
    /// image the dataset lacks stays in [`annotations`](Self::annotations)
    /// and belongs to no image.
    ///
    /// A segmentation that cannot be read as a mask does not stop the load:
    /// the row is kept, [`Annotations::mask_unreadable`] lists it, and one
    /// load warning counts such rows and names the first. Classes that share
    /// a name are a load warning too.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when two categories share an id, and for a
    /// polygon or box on an image whose `height * width` exceeds `u32::MAX`.
    pub fn from_records(dataset: types::Dataset) -> Result<Self> {
        let given = vec![ImageKeys::default(); dataset.images.len()];
        Self::from_keyed_records(dataset, &given)
    }

    /// [`from_records`](Self::from_records), with the keys each image record
    /// was read with: `given[i]` for `dataset.images[i]`. A record cannot
    /// say that itself, and [`save`](Self::save) writes an image with the
    /// keys it was given ([`Image::written`]).
    ///
    /// # Errors
    ///
    /// Those of [`from_records`](Self::from_records), and
    /// `Error::InvalidInput` when `given` does not have one entry per image.
    pub fn from_keyed_records(dataset: types::Dataset, given: &[ImageKeys]) -> Result<Self> {
        Self::from_named_records(dataset, given, IdNames::default())
    }

    /// [`from_keyed_records`](Self::from_keyed_records) of records whose ids
    /// can be text: `names` has their texts.
    ///
    /// # Errors
    ///
    /// Those of [`from_keyed_records`](Self::from_keyed_records), and
    /// `Error::InvalidInput` when some of the image ids, the category ids, or
    /// the annotation ids are numbers and others text, those the annotations
    /// name included.
    pub fn from_named_records(
        dataset: types::Dataset,
        given: &[ImageKeys],
        names: IdNames,
    ) -> Result<Self> {
        let types::Dataset {
            info,
            images,
            annotations,
            categories,
            licenses,
        } = dataset;
        if given.len() != images.len() {
            return Err(Error::InvalidInput(format!(
                "{} sets of image keys were given for {} images",
                given.len(),
                images.len()
            )));
        }
        let images = images
            .into_iter()
            .zip(given)
            .map(|(record, &given)| Image::of(record, given))
            .collect();
        Self::from_parts(
            names,
            info,
            images,
            annotations,
            categories,
            licenses,
            false,
        )
    }

    /// The texts of the ids that were written as text: of images, of classes,
    /// and of annotations.
    pub fn id_names(&self) -> &IdNames {
        &self.names
    }

    /// The image keys [`from_keyed_records`](Self::from_keyed_records) takes
    /// back: one set per image, in order.
    pub fn given_keys(&self) -> Vec<ImageKeys> {
        self.images.iter().map(|image| image.given).collect()
    }

    fn from_parts(
        names: IdNames,
        info: Option<Info>,
        images: Vec<Image>,
        annotations: Vec<Annotation>,
        categories: Vec<Category>,
        licenses: Vec<License>,
        parsed: bool,
    ) -> Result<Self> {
        if u32::try_from(annotations.len()).is_err() {
            return Err(Error::InvalidInput(format!(
                "{} annotations are more than a dataset can index",
                annotations.len()
            )));
        }
        let unnamed: Vec<u64> = categories
            .iter()
            .filter(|c| c.name.is_empty())
            .map(|c| c.id)
            .collect();
        if !names.is_empty() {
            // An annotation names an image and a class: one named by a number
            // is on no image, and of no class, that is named by a text.
            let on = annotations.iter().map(|ann| ann.image_id);
            let of = annotations.iter().map(|ann| ann.category_id);
            let listed = images.iter().flat_map(|image| {
                let (absent, partial) = (image.absent_labels(), image.partial_labels());
                absent.iter().chain(partial).copied()
            });
            names.check_one_kind("the image ids", images.iter().map(Image::id).chain(on))?;
            let categories = categories.iter().map(|category| category.id);
            names.check_one_kind("the category ids", categories.chain(of).chain(listed))?;
        }
        let classes = Classes::from_named_categories(categories, names.clone())?;
        let sizes: FxHashMap<u64, (u32, u32)> = images
            .iter()
            .map(|image| (image.id(), (image.record.height, image.record.width)))
            .collect();
        let annotations = Annotations::from_records_read(
            annotations,
            names.clone(),
            |id| sizes.get(&id).copied(),
            parsed,
        )?;
        Ok(Self::assemble(Parts {
            names,
            info,
            licenses,
            images,
            classes,
            unnamed,
            annotations,
            noted: Noted::default(),
        }))
    }

    /// A dataset of these parts, indexed, with its warnings worked out.
    fn assemble(parts: Parts) -> Self {
        let Parts {
            names,
            info,
            licenses,
            images,
            classes,
            unnamed,
            annotations,
            noted,
        } = parts;
        let index = Index::build(&images, annotations.image_ids().unwrap_or_default());
        let still_unnamed: Vec<u64> = unnamed
            .iter()
            .copied()
            .filter(|&id| is_placeholder(&classes, id))
            // One with a text for its id is named by it, which is no
            // placeholder to warn about.
            .filter(|&id| names.text(id).is_none())
            .collect();
        let mut warnings = index_warnings(annotations.ids().unwrap_or_default(), &still_unnamed);
        warnings.extend(shared_names_warning(&classes));
        // Counted over the rows this dataset holds, so a filter that drops
        // some of them is told about the rest, and about none once none is
        // left.
        warnings.extend(annotations.unreadable_note());
        for warning in &mut warnings {
            *warning = names.tell(std::mem::take(warning));
        }
        warnings.extend(noted.file.iter().cloned());
        Dataset {
            names,
            info,
            licenses,
            images,
            classes,
            unnamed,
            annotations,
            index,
            warnings,
            noted,
        }
    }

    /// This dataset with other images and annotations, and the rest kept.
    fn rebuilt(&self, images: Vec<Image>, classes: Classes, annotations: Annotations) -> Self {
        Self::assemble(Parts {
            names: self.names.clone(),
            info: self.info.clone(),
            licenses: self.licenses.clone(),
            images,
            classes,
            unnamed: self.unnamed.clone(),
            annotations,
            noted: self.noted.clone(),
        })
    }

    /// The texts of the ids this dataset holds, and no others: what it is
    /// pickled with.
    fn own_names(&self) -> IdNames {
        let labels = |image: &'_ Image| {
            let listed = image.absent_labels().iter().chain(image.partial_labels());
            listed.copied().collect::<Vec<_>>()
        };
        let annotations = &self.annotations;
        let columns = [annotations.image_ids(), annotations.ids()];
        let columns = columns.into_iter().flatten().flatten();
        self.names.only(
            (self.images.iter().flat_map(labels))
                .chain(self.images.iter().map(Image::id))
                .chain(self.classes.iter().map(super::Class::id))
                .chain(columns.chain(annotations.labels()).copied()),
        )
    }

    /// The dataset as the records of a COCO file: the inverse of
    /// [`from_records`](Self::from_records). An image record does not say
    /// which keys it was read with; [`given_keys`](Self::given_keys) does.
    /// A record's ids are numbers: [`id_names`](Self::id_names) has the texts
    /// of those that are text.
    pub fn to_records(&self) -> types::Dataset {
        let categories = self.category_records();
        types::Dataset {
            info: self.info.clone(),
            images: self.images.iter().map(|i| i.record.clone()).collect(),
            annotations: self.annotations.to_records(),
            categories,
            licenses: self.licenses.clone(),
        }
    }

    /// [`to_records`](Self::to_records) for a format whose ids are numbers.
    /// Images, classes, and annotations whose ids are text are numbered from
    /// 1, each in the dataset's order, and an unnamed class is named by its
    /// text. Ids that are numbers stay.
    pub fn to_numbered_records(&self) -> types::Dataset {
        let mut records = self.to_records();
        if self.names.is_empty() {
            return records;
        }
        self.name_by_text(&mut records.categories);
        let number = |numbers: &mut FxHashMap<u64, u64>, id: &mut u64| {
            if self.names.text(*id).is_some() {
                let next = numbers.len() as u64 + 1;
                *id = *numbers.entry(*id).or_insert(next);
            }
        };
        let (mut images, mut labels) = (FxHashMap::default(), FxHashMap::default());
        for category in &mut records.categories {
            number(&mut labels, &mut category.id);
        }
        for image in &mut records.images {
            number(&mut images, &mut image.id);
            let lists = [
                &mut image.neg_category_ids,
                &mut image.not_exhaustive_category_ids,
            ];
            for label in lists.into_iter().flatten() {
                number(&mut labels, label);
            }
        }
        let mut annotations = FxHashMap::default();
        for annotation in &mut records.annotations {
            number(&mut annotations, &mut annotation.id);
            number(&mut images, &mut annotation.image_id);
            number(&mut labels, &mut annotation.category_id);
        }
        records
    }

    /// The category records of [`to_records`](Self::to_records): a category
    /// the file left unnamed has its empty name back.
    fn category_records(&self) -> Vec<Category> {
        let mut categories = self.classes.to_categories();
        for category in &mut categories {
            if self.unnamed.contains(&category.id) && is_placeholder(&self.classes, category.id) {
                category.name.clear();
            }
        }
        categories
    }

    /// Writes the dataset as COCO-shaped JSON: the records
    /// [`to_records`](Self::to_records) gives, each with the fields it holds,
    /// and each image with the keys [`Image::written`] names.
    /// A field a record lacks is left out, not written as `null`, so a file
    /// that was loaded is written back with the keys it had.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` naming the first NaN or infinity among the
    /// annotations, which JSON cannot write, and `Error::Io` naming the path
    /// when the file cannot be written. Nothing is written for the first.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.annotations.check_saves()?;
        let records = self.to_records();
        let names = &self.names;
        let written = Written {
            info: self.info_record(),
            licenses: self.license_records(),
            images: (self.images.iter())
                .map(|image| WrittenImage(image, names))
                .collect(),
            annotations: (records.annotations.iter())
                .map(|record| WrittenRecord {
                    record,
                    keys: RecordKeys::ALL,
                    names,
                })
                .collect(),
            categories: (records.categories.iter())
                .map(|category| WrittenCategory(category, names))
                .collect(),
        };
        crate::report::write_json(&written, path, false)
    }

    /// The `info` block as it is written: the keys that have a value. `None`
    /// when the dataset has no `info`.
    ///
    /// [`types::Info`] writes every key, `null` for one it lacks, which is
    /// what [`COCO`] saves; this is the rule for this type's `save` and for a
    /// Python `to_dict`.
    pub fn info_record(&self) -> Option<serde_json::Value> {
        self.info.as_ref().map(without_nulls)
    }

    /// The `licenses` block as it is written: each license with the keys
    /// that have a value. Empty when the dataset has no licenses, and the
    /// key is then left out.
    pub fn license_records(&self) -> Vec<serde_json::Value> {
        self.licenses.iter().map(without_nulls).collect()
    }

    /// What loading noticed and did not refuse: the warnings
    /// [`COCO::load_warnings`] gives for the same data, and two of this
    /// type's own, for classes that share a name and for segmentations that
    /// could not be read as masks.
    pub fn load_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The number of images.
    pub fn len(&self) -> usize {
        self.images.len()
    }

    /// Whether the dataset has no images.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// The images, in file order.
    pub fn images(&self) -> &[Image] {
        &self.images
    }

    /// The position of the image with id `image_id`. When an id appears
    /// twice, this is its last position.
    pub fn position(&self, image_id: u64) -> Option<usize> {
        self.index.positions.get(&image_id).copied()
    }

    /// The image with id `image_id`.
    pub fn get(&self, image_id: u64) -> Option<&Image> {
        self.position(image_id).and_then(|at| self.images.get(at))
    }

    /// The class list.
    pub fn classes(&self) -> &Classes {
        &self.classes
    }

    /// Every object in the dataset, in file order.
    pub fn annotations(&self) -> &Annotations {
        &self.annotations
    }

    /// The rows of [`annotations`](Self::annotations) that are on the image
    /// at `position`, in file order. Empty when `position` is out of range.
    pub fn rows_of(&self, position: usize) -> &[u32] {
        self.index.rows_of(position)
    }

    /// The objects on the image at `position`. Empty when `position` is out
    /// of range.
    pub fn annotations_of(&self, position: usize) -> Annotations {
        self.annotations.rows(self.rows_of(position))
    }

    /// The images at `positions`, in that order, with their annotations and
    /// the whole class list. Annotations keep their file order, and one on an
    /// image the dataset lacks is dropped.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a position that is out of range or given
    /// twice.
    pub fn select_images(&self, positions: &[usize]) -> Result<Self> {
        let mut taken = vec![false; self.images.len()];
        for &at in positions {
            match taken.get_mut(at) {
                None => {
                    return Err(Error::InvalidInput(format!(
                        "image position {at} is out of range for {} images",
                        self.images.len()
                    )));
                }
                Some(true) => {
                    return Err(Error::InvalidInput(format!(
                        "image position {at} is given more than once"
                    )));
                }
                Some(slot) => *slot = true,
            }
        }
        let mut keep = vec![false; self.annotations.len()];
        for &at in positions {
            for &row in self.rows_of(at) {
                keep[row as usize] = true;
            }
        }
        let images = positions
            .iter()
            .map(|&at| self.images[at].clone())
            .collect();
        Ok(self.rebuilt(images, self.classes.clone(), self.annotations.keep(&keep)))
    }

    /// The dataset narrowed by `filter`.
    ///
    /// An `image_ids` condition selects images: the others are dropped, with
    /// their annotations. Every other condition drops objects and keeps every
    /// image, including one left with no objects, because a prediction on
    /// such an image is still a false positive. The class list is kept whole.
    #[must_use]
    pub fn filter(&self, filter: &ObjectFilter) -> Self {
        let mut keep = match &filter.labels {
            Some(labels) => {
                let labels: FxHashSet<u64> = labels.iter().copied().collect();
                self.annotations
                    .labels()
                    .iter()
                    .map(|label| labels.contains(label))
                    .collect()
            }
            None => vec![true; self.annotations.len()],
        };
        let images = match &filter.image_ids {
            Some(ids) => {
                let ids: FxHashSet<u64> = ids.iter().copied().collect();
                let mut on_kept_image = vec![false; keep.len()];
                let mut images = Vec::new();
                for (at, image) in self.images.iter().enumerate() {
                    if ids.contains(&image.id()) {
                        images.push(image.clone());
                        for &row in self.rows_of(at) {
                            on_kept_image[row as usize] = true;
                        }
                    }
                }
                for (k, on) in keep.iter_mut().zip(on_kept_image) {
                    *k &= on;
                }
                images
            }
            None => self.images.clone(),
        };
        self.rebuilt(images, self.classes.clone(), self.annotations.keep(&keep))
    }

    /// The dataset with the annotations where `keep` is true. Every image
    /// and class is kept.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when `keep` does not have one entry per
    /// annotation.
    pub fn filter_rows(&self, keep: &[bool]) -> Result<Self> {
        let annotations = self.annotations.filter_rows(keep)?;
        Ok(self.rebuilt(self.images.clone(), self.classes.clone(), annotations))
    }

    /// The dataset with `classes` as its class list: the same labels with
    /// other facts, such as the parents
    /// [`Classes::with_parents`] adds.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when `classes` does not have exactly this
    /// dataset's labels.
    pub fn with_classes(&self, classes: Classes) -> Result<Self> {
        let same = classes.len() == self.classes.len()
            && self.classes.iter().all(|c| classes.contains(c.id()));
        if !same {
            let mut names = self.names.clone();
            names.join(classes.id_names())?;
            return Err(Error::InvalidInput(names.tell(format!(
                "with_classes: the new class list has labels {:?}, and the dataset's are {:?}; \
                 the labels must be the same",
                classes.ids(),
                self.classes.ids()
            ))));
        }
        Ok(self.rebuilt(self.images.clone(), classes, self.annotations.clone()))
    }

    /// The images whose id is in `ids`, in file order, with their
    /// annotations and the whole class list.
    fn with_image_ids(&self, ids: Vec<u64>) -> Self {
        self.filter(&ObjectFilter::new().image_ids(ids))
    }

    fn image_ids(&self) -> Vec<u64> {
        self.images.iter().map(Image::id).collect()
    }

    /// Splits the images into a training part, a validation part, and a
    /// test part when `test_frac` is given: `(train, val, test)`.
    ///
    /// The images are shuffled by `seed` and dealt out as [`COCO::split`]
    /// deals them, so the same images land in the same part. Each part keeps
    /// its images and annotations in file order, each image's record keys,
    /// and the whole class list.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a fraction outside `[0, 1]`, NaN included,
    /// and for `val_frac + test_frac` over 1.
    pub fn split(
        &self,
        val_frac: f64,
        test_frac: Option<f64>,
        seed: u64,
    ) -> Result<(Self, Self, Option<Self>)> {
        let parts = split_image_ids(self.image_ids(), val_frac, test_frac, seed)?;
        Ok((
            self.with_image_ids(parts.train),
            self.with_image_ids(parts.val),
            parts.test.map(|ids| self.with_image_ids(ids)),
        ))
    }

    /// A random subset of the images, with their annotations: `n` of them,
    /// or the fraction `frac`. `n` over the number of images is every image.
    ///
    /// The images are the ones [`COCO::sample`] picks for the same `seed`.
    /// The sample keeps its images and annotations in file order, each
    /// image's record keys, and the whole class list.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` for a `frac` outside `[0, 1]`, NaN included,
    /// and when both `n` and `frac` are given or neither is. [`COCO::sample`]
    /// takes those two: `n` wins, and neither is every image.
    pub fn sample(&self, n: Option<usize>, frac: Option<f64>, seed: u64) -> Result<Self> {
        if n.is_some() == frac.is_some() {
            let given = if n.is_some() { "both" } else { "neither" };
            return Err(Error::InvalidInput(format!(
                "sample() takes n or frac, and got {given}"
            )));
        }
        Ok(self.with_image_ids(sample_image_ids(self.image_ids(), n, frac, seed)?))
    }

    /// The datasets joined into one: every dataset has the first one's
    /// classes, matched by name and supercategory. No dataset at all gives an
    /// empty one.
    ///
    /// Every image keeps its id, because a prediction names its image by id.
    /// [`COCO::merge`] gives images new ids instead. Annotation ids are kept
    /// too, unless two annotations share one. Then each dataset's are offset
    /// past the previous ones', as `COCO::merge` does.
    ///
    /// The result has the first dataset's class list, with its hierarchy,
    /// and its `info` and `licenses`. Each image keeps its record keys.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when a dataset's classes are not the first
    /// one's, when two datasets have an image with the same id, when two
    /// annotations share an id that is text, which no offset can tell apart,
    /// when some ids are numbers and others text, and when an offset
    /// annotation id overflows.
    pub fn merge(datasets: &[&Dataset]) -> Result<Self> {
        let mut names = IdNames::default();
        for dataset in datasets {
            names.join(&dataset.names)?;
        }
        let records: Vec<types::Dataset> = datasets.iter().map(|d| d.to_records()).collect();
        let mut ann_ids = FxHashSet::default();
        let shared = (records.iter().flat_map(|d| &d.annotations))
            .find(|ann| !ann_ids.insert(ann.id))
            .map(|ann| ann.id);
        let shared_text = shared.and_then(|id| names.text(id));
        let offset = OffsetIds {
            images: false,
            annotations: shared.is_some() && shared_text.is_none(),
        };
        let merged = COCO::merge_with(&records.iter().collect::<Vec<_>>(), offset)
            .map_err(|e| names.tell_error(e))?;
        drop(records);
        Self::refuse_shared_images(datasets).map_err(|e| names.tell_error(e))?;
        if let Some(text) = shared_text {
            return Err(Error::InvalidInput(format!(
                "Cannot merge: two annotations have the id {text:?}. Annotation ids that are \
                 numbers are offset to tell them apart, and text cannot be: give each \
                 annotation its own id first"
            )));
        }
        let given: Vec<ImageKeys> = datasets.iter().flat_map(|d| d.given_keys()).collect();
        let mut out = Self::from_named_records(merged, &given, names)?;
        let Some(first) = datasets.first() else {
            return Ok(out);
        };
        for dataset in datasets {
            for warning in &dataset.noted.file {
                if !out.noted.file.contains(warning) {
                    out.noted.file.push(warning.clone());
                }
            }
        }
        // The records carry the first dataset's categories, and not the
        // edges its class list holds beside them. This also works out the
        // warnings again, with what the files said.
        out.with_classes(first.classes.clone())
    }

    /// An error naming the first image id that two of `datasets` have.
    fn refuse_shared_images(datasets: &[&Dataset]) -> Result<()> {
        let mut owners: FxHashMap<u64, usize> = FxHashMap::default();
        let mut first = None;
        let mut shared = FxHashSet::default();
        for (i, dataset) in datasets.iter().enumerate() {
            for id in dataset.image_ids() {
                let owner = *owners.entry(id).or_insert(i);
                if owner != i {
                    first.get_or_insert((id, owner, i));
                    shared.insert(id);
                }
            }
        }
        let Some((id, a, b)) = first else {
            return Ok(());
        };
        Err(Error::InvalidInput(format!(
            "Cannot merge: datasets {a} and {b} both have an image with id {id} \
             (image ids in more than one dataset: {}). A prediction names its image by \
             id, so each image needs its own. Renumber the images of one dataset, and \
             the image_ids of its predictions, first.",
            shared.len()
        )))
    }

    /// The dataset's statistics: what [`COCO::stats`] gives for
    /// [`to_coco`](Self::to_coco).
    pub fn stats(&self) -> DatasetStats {
        self.to_coco().stats()
    }

    /// The dataset's health check: what [`COCO::healthcheck`] gives for
    /// [`to_coco`](Self::to_coco).
    pub fn healthcheck(&self) -> HealthReport {
        let mut report = self.to_coco().healthcheck();
        if !self.names.is_empty() {
            for finding in report.errors.iter_mut().chain(&mut report.warnings) {
                self.names.sort(&mut finding.affected_ids);
            }
        }
        report
    }

    /// The dataset relabeled by `map`, a list of `(from, to)`.
    ///
    /// `Some(to)` gives the objects labeled `from` the label `to`, and the
    /// class goes with them: when `to` is a class that stays, the objects
    /// join it and the class `from` is gone; otherwise the class `from` is
    /// renumbered to `to`, keeping its name. `None` drops the objects and
    /// the class. A label `map` does not list stays. Several labels may map
    /// onto one, and every entry is applied at once, so a map may swap two
    /// labels. When `from` is listed twice, the later entry is used.
    ///
    /// Objects are relabeled as [`Predictions::map_labels`] relabels them,
    /// so a dataset and predictions mapped alike still agree.
    ///
    /// An image's [`absent_labels`](Image::absent_labels) and
    /// [`partial_labels`](Image::partial_labels) are relabeled too. Where
    /// classes were joined, the class is absent only when every one of them
    /// was, and partial when any was.
    ///
    /// # Errors
    ///
    /// `Error::UnknownCategoryIds`, listing every `from` that is not a
    /// class.
    ///
    /// [`Predictions::map_labels`]: super::objects::Predictions::map_labels
    pub fn map_labels(&self, map: &[(u64, Option<u64>)]) -> Result<Self> {
        self.map_named_labels(map, &IdNames::default())
    }

    /// [`map_labels`](Self::map_labels) onto labels that can be text: `names`
    /// has their texts.
    ///
    /// # Errors
    ///
    /// Those of [`map_labels`](Self::map_labels), and `Error::InvalidInput`
    /// when some labels are then numbers and others text.
    pub fn map_named_labels(&self, map: &[(u64, Option<u64>)], names: &IdNames) -> Result<Self> {
        let (classes, map) = self.classes.map_labels(map, names)?;
        // The new texts, and those of the labels they replace.
        let mut names = names.clone();
        names.join(&self.names)?;
        let target = |id: u64| map.get(&id).copied().unwrap_or(Some(id));
        // The classes that end at each label.
        let mut sources: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        for class in &self.classes {
            if let Some(to) = target(class.id()) {
                sources.entry(to).or_default().push(class.id());
            }
        }
        let relabel = |labels: &[u64], keeps: &dyn Fn(u64) -> bool| {
            let mut out: Vec<u64> = Vec::with_capacity(labels.len());
            for to in labels.iter().filter_map(|&id| target(id)) {
                if !out.contains(&to) && keeps(to) {
                    out.push(to);
                }
            }
            out
        };
        let images = self
            .images
            .iter()
            .map(|image| {
                let mut image = image.clone();
                let record = &mut image.record;
                let absent = std::mem::take(&mut record.neg_category_ids);
                record.neg_category_ids = relabel(&absent, &|to| {
                    sources
                        .get(&to)
                        .is_none_or(|from| from.iter().all(|id| absent.contains(id)))
                });
                record.not_exhaustive_category_ids =
                    relabel(&record.not_exhaustive_category_ids, &|_| true);
                image
            })
            .collect();
        // An unnamed class that moved keeps the name it had, which is now a
        // name like any other.
        let unnamed = self
            .unnamed
            .iter()
            .copied()
            .filter(|&id| target(id) == Some(id))
            .collect();
        Ok(Self::assemble(Parts {
            annotations: self.annotations.map_labels(&map, &names)?,
            names,
            info: self.info.clone(),
            licenses: self.licenses.clone(),
            images,
            classes,
            unnamed,
            noted: self.noted.clone(),
        }))
    }

    /// The dataset as the indexed [`COCO`] an evaluator reads, built from
    /// [`to_records`](Self::to_records). It carries the load warnings a
    /// [`COCO`] of those records has, and not the two that are this type's
    /// own.
    ///
    /// A [`COCO`] knows ids as numbers: one that is text is the number
    /// [`id_names`](Self::id_names) has the text of.
    pub fn to_coco(&self) -> COCO {
        self.indexed(self.to_records())
    }

    fn indexed(&self, mut records: types::Dataset) -> COCO {
        self.name_by_text(&mut records.categories);
        let mut coco = COCO::from_dataset(records);
        for warning in &self.noted.file {
            coco.warn(warning.clone());
        }
        coco
    }

    /// Names each unnamed category of `categories` whose id is text by that
    /// text, as [`classes`](Self::classes) does. An index would name it by the
    /// number.
    fn name_by_text(&self, categories: &mut [Category]) {
        for category in categories {
            if let (true, Some(text)) = (category.name.is_empty(), self.names.text(category.id)) {
                text.clone_into(&mut category.name);
            }
        }
    }

    /// What an evaluation reads of [`to_coco`](Self::to_coco), and no more:
    /// the same annotations in the same order under the same ids, each with
    /// the area the evaluator's fill gives its record, and with its
    /// segmentation only when `masks`, for a run that reads one. An image
    /// keeps its id, its size, and the two lists the LVIS protocol reads.
    fn evaluated_coco(&self, masks: bool) -> COCO {
        let mut annotations = if masks {
            self.annotations.to_records()
        } else {
            self.annotations.to_records_without_masks()
        };
        // Filled here, from the masks a record may have been built without.
        for (row, area) in self.derived_areas(&self.annotations.given_areas()) {
            annotations[row].area = Some(area);
        }
        let images = (self.images.iter())
            .map(|image| types::Image {
                id: image.record.id,
                width: image.record.width,
                height: image.record.height,
                neg_category_ids: image.record.neg_category_ids.clone(),
                not_exhaustive_category_ids: image.record.not_exhaustive_category_ids.clone(),
                ..Default::default()
            })
            .collect();
        self.indexed(types::Dataset {
            info: None,
            images,
            annotations,
            categories: self.category_records(),
            licenses: Vec::new(),
        })
    }
}

impl Dataset {
    /// The dataset as an evaluator reads it: columns for a box, keypoint, or
    /// mask evaluation, and records for everything that reads one, each built
    /// the first time it is read and kept, as are, from a second mask run
    /// on, the masks a run draws from polygons. Keep the value beside the
    /// dataset to evaluate it more than once without building or drawing
    /// any of them again.
    pub fn ground_truth(self: &Arc<Self>) -> GroundTruthColumns {
        GroundTruthColumns::new(Box::new(Shared(Arc::clone(self))))
    }

    /// What a box, keypoint, or mask evaluation reads of
    /// [`to_coco`](Self::to_coco), without its records: the same annotations
    /// in the same order under the same ids, each with the area and flags
    /// the evaluator reads off its record.
    fn matcher_view(&self) -> GtView {
        let annotations = &self.annotations;
        let (image_ids, labels, ann_ids) = (
            annotations.image_ids(),
            annotations.labels(),
            annotations.ids(),
        );
        let n = labels.len();
        let key = |i: usize| {
            let image_id = image_ids.map_or(0, |ids| ids[i]);
            (image_id, labels[i], ann_ids.map_or(0, |ids| ids[i]))
        };
        // The index and the table read different columns, and neither
        // waits on the other.
        let ((ids, index), (table, has_boxes)) = crate::primitives::sim::join(
            || {
                crate::primitives::sim::join(
                    || IdIndex::from_ids(n, |i| key(i).2).0,
                    || AnnIndex::from_keys(n, key),
                )
            },
            || {
                let columns = annotations.matcher_columns();
                let has_boxes = (0..n).any(|i| columns.boxes.get(i).is_some());
                let areas = self.filled_areas(&columns.areas);
                let table = GroundTruthTable::from_columns(areas, columns.flags, columns.boxes);
                (table, has_boxes)
            },
        );
        // The labels there are, each once: runs of one label are common, and
        // the distinct ones few.
        let mut distinct = FxHashSet::default();
        let mut last = None;
        for &label in labels {
            if last != Some(label) {
                distinct.insert(label);
                last = Some(label);
            }
        }
        // As indexing the records names them.
        let mut categories = self.category_records();
        self.name_by_text(&mut categories);
        crate::coco::name_unnamed(&mut categories);
        let mut view = GtView::new(
            table,
            ids,
            index,
            (self.images.iter()).map(|image| {
                let record = &image.record;
                (record.id, (record.width, record.height))
            }),
            categories,
            distinct.into_iter().collect(),
            has_boxes,
        );
        view.has_keypoints = (self.annotations.keypoints())
            .is_some_and(|column| (0..column.len()).any(|i| !column.is_missing(i)));
        view.has_masks = self.annotations.has_segmentation();
        view.lists = (self.images.iter())
            .map(|image| &image.record)
            .filter(|record| {
                !record.neg_category_ids.is_empty()
                    || !record.not_exhaustive_category_ids.is_empty()
            })
            .map(|record| {
                (
                    record.id,
                    record.neg_category_ids.clone(),
                    record.not_exhaustive_category_ids.clone(),
                )
            })
            .collect();
        view
    }

    /// Each row's area as an evaluator reads it: the one given, or the one
    /// its fill derives for a record without, or 0 with nothing to derive
    /// one from.
    ///
    /// The fill is the evaluator's own, run over the records of the rows
    /// that lack an area and the images they are on, so the rule for
    /// deriving one stays [`COCO`]'s.
    fn filled_areas(&self, given: &[Option<f64>]) -> Vec<f64> {
        let mut areas: Vec<f64> = given.iter().map(|area| area.unwrap_or(0.0)).collect();
        for (row, area) in self.derived_areas(given) {
            areas[row] = area;
        }
        areas
    }

    /// `(row, area)` for each row without an area that the evaluator's fill
    /// derives one for.
    fn derived_areas(&self, given: &[Option<f64>]) -> Vec<(usize, f64)> {
        let missing: Vec<usize> = (0..given.len()).filter(|&i| given[i].is_none()).collect();
        if missing.is_empty() {
            return Vec::new();
        }
        let records = (self.annotations.select(&missing))
            .map(|rows| rows.to_records())
            .unwrap_or_default();
        let mut seen = FxHashSet::default();
        let images = records
            .iter()
            .filter(|record| seen.insert(record.image_id))
            .filter_map(|record| self.get(record.image_id))
            .map(|image| image.record.clone())
            .collect();
        let fill = COCO::from_dataset(types::Dataset {
            images,
            annotations: records,
            ..Default::default()
        });
        (fill.missing_areas(AreaRule::Instance).into_iter())
            .map(|(at, area)| (missing[at], area))
            .collect()
    }
}

/// A dataset as the source of a [`GroundTruthColumns`].
struct Shared(Arc<Dataset>);

impl GroundTruthSource for Shared {
    fn id_names(&self) -> &IdNames {
        &self.0.names
    }

    fn classes(&self) -> &Classes {
        &self.0.classes
    }

    fn to_coco(&self) -> COCO {
        self.0.to_coco()
    }

    fn evaluated_coco(&self, masks: bool) -> COCO {
        self.0.evaluated_coco(masks)
    }

    fn view(&self) -> GtView {
        self.0.matcher_view()
    }

    fn keypoints(&self, row: usize) -> &[f64] {
        let column = self.0.annotations.keypoints();
        column
            .and_then(|column| column.get(row))
            .map_or(&[], Vec::as_slice)
    }

    fn mask_view(&self, row: usize) -> Option<MaskView<'_>> {
        let dataset = &self.0;
        // `ann_to_rle`'s gate: no mask on an image the dataset lacks.
        let image = dataset.get(dataset.image_id_of(row))?;
        let (h, w) = (image.record.height, image.record.width);
        dataset.annotations.mask_view_on(row, h, w)
    }

    fn check_mask_dims(&self, img_ids: &[u64], cat_ids: Option<&[u64]>) -> Result<()> {
        let dataset = &self.0;
        // Nearly every dataset has a size on every image, and an evaluation
        // reads its own images: no row in scope can lack a canvas then.
        let sized = |image: &Image| image.record.height != 0 && image.record.width != 0;
        if dataset.images.iter().all(sized) && img_ids.iter().all(|&id| dataset.get(id).is_some()) {
            return Ok(());
        }
        let imgs: FxHashSet<u64> = img_ids.iter().copied().collect();
        let cats: Option<FxHashSet<u64>> = cat_ids.map(|ids| ids.iter().copied().collect());
        let labels = dataset.annotations.labels();
        let mut bad = std::collections::BTreeSet::new();
        for (row, &label) in labels.iter().enumerate() {
            let image_id = dataset.image_id_of(row);
            let in_scope =
                imgs.contains(&image_id) && cats.as_ref().is_none_or(|c| c.contains(&label));
            if in_scope
                && dataset.annotations.mask_needs_canvas(row)
                && !dataset.get(image_id).is_some_and(sized)
            {
                bad.insert(image_id);
            }
        }
        crate::coco::mask_dims_result(&bad)
    }

    fn mask_size_note(&self) -> Option<String> {
        let dataset = &self.0;
        if !dataset.annotations.has_segmentation() {
            return None;
        }
        let rows = 0..dataset.annotations.len();
        crate::coco::off_size_note(rows.filter_map(|row| {
            let given = dataset.annotations.mask_size(row)?;
            let image_id = dataset.image_id_of(row);
            let image = dataset.get(image_id)?;
            let size = (image.record.height, image.record.width);
            (size.0 != 0 && size.1 != 0 && given != size).then_some((row, image_id, given, size))
        }))
    }
}

impl Dataset {
    /// The image id of annotation `row`, 0 for rows without the column, as
    /// its record has it.
    fn image_id_of(&self, row: usize) -> u64 {
        (self.annotations.image_ids()).map_or(0, |ids| ids[row])
    }
}

/// What [`Dataset::save`] writes: the records, and the two blocks without
/// their `null`s.
#[derive(Serialize)]
struct Written<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    info: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    licenses: Vec<serde_json::Value>,
    images: Vec<WrittenImage<'a>>,
    annotations: Vec<WrittenRecord<'a>>,
    categories: Vec<WrittenCategory<'a>>,
}

/// `block` as a JSON object without the keys whose value is `null`.
fn without_nulls<T: Serialize>(block: &T) -> serde_json::Value {
    let mut value = serde_json::to_value(block).unwrap_or(serde_json::Value::Null);
    if let serde_json::Value::Object(map) = &mut value {
        map.retain(|_, v| !v.is_null());
    }
    value
}

/// Whether class `id` still has the name [`Classes`] gives an unnamed
/// category.
fn is_placeholder(classes: &Classes, id: u64) -> bool {
    classes
        .get(id)
        .is_some_and(|class| class.name() == classes.id_names().placeholder(id))
}

/// What is written for a [`Dataset`]: its records, and what records do not
/// hold.
#[derive(Serialize, Deserialize)]
struct DatasetRepr {
    /// The texts of the ids that are text: the records hold numbers.
    #[serde(default, skip_serializing_if = "IdNames::is_empty")]
    names: IdNames,
    dataset: types::Dataset,
    /// The keys each image record was read with, which the records leave out.
    given: Vec<ImageKeys>,
    /// The class list again, for the parent edges category records leave out.
    classes: Classes,
    file_warnings: Vec<String>,
}

impl Serialize for Dataset {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.annotations
            .check_json()
            .map_err(serde::ser::Error::custom)?;
        DatasetRepr {
            names: self.own_names(),
            dataset: self.to_records(),
            given: self.given_keys(),
            classes: self.classes.clone(),
            file_warnings: self.noted.file.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Dataset {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let repr = DatasetRepr::deserialize(deserializer)?;
        let mut dataset = Dataset::from_named_records(repr.dataset, &repr.given, repr.names)
            .map_err(serde::de::Error::custom)?;
        dataset.noted.file = repr.file_warnings;
        dataset
            .with_classes(repr.classes)
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::types::Segmentation;

    /// One record for each way a record's area, flags, or box is read: every
    /// flag set and unset through each spelling it has, and an area given,
    /// derived from a mask, from a box, and from nothing.
    fn records() -> types::Dataset {
        let boxed = |id: u64, image_id: u64, area: Option<f64>| Annotation {
            id,
            image_id,
            category_id: 1 + id % 2,
            bbox: Some([10.0, 20.0, 30.0 + id as f64, 40.0]),
            area,
            ..Default::default()
        };
        let ignore = |id: u64, value: serde_json::Value| {
            let mut ann = boxed(id, 2, Some(5.0));
            ann.extra.insert("ignore", value);
            ann
        };
        let annotations = vec![
            boxed(40, 1, Some(123.5)),
            Annotation {
                iscrowd: true,
                ..boxed(7, 2, Some(9.0))
            },
            Annotation {
                is_group_of: Some(true),
                ..boxed(8, 1, Some(9.0))
            },
            Annotation {
                is_group_of: Some(false),
                ..boxed(9, 1, Some(9.0))
            },
            ignore(10, json!(true)),
            ignore(11, json!(false)),
            ignore(12, json!(1)),
            ignore(13, json!(0)),
            ignore(14, json!("yes")),
            ignore(15, json!("")),
            ignore(16, json!([0])),
            ignore(17, json!({})),
            ignore(18, json!(null)),
            // Labeled keypoints, none labeled, and a count that overrides both.
            Annotation {
                keypoints: Some(vec![1.0, 1.0, 2.0, 5.0, 5.0, 0.0]),
                ..boxed(20, 1, Some(9.0))
            },
            Annotation {
                keypoints: Some(vec![1.0, 1.0, 0.0, 5.0, 5.0, 0.0]),
                ..boxed(21, 1, Some(9.0))
            },
            Annotation {
                keypoints: Some(vec![1.0, 1.0, 2.0]),
                num_keypoints: Some(0),
                ..boxed(22, 1, Some(9.0))
            },
            Annotation {
                num_keypoints: Some(3),
                ..boxed(23, 1, Some(9.0))
            },
            // No area: from the box, from the mask before the box, from the
            // rotated box, from the labeled keypoints, and from nothing.
            boxed(30, 2, None),
            Annotation {
                segmentation: Some(Segmentation::Polygon(vec![vec![
                    0.0, 0.0, 20.0, 0.0, 20.0, 10.0, 0.0, 10.0,
                ]])),
                ..boxed(31, 1, None)
            },
            Annotation {
                bbox: None,
                obb: Some(Box::new([50.0, 50.0, 12.0, 5.0, 0.3])),
                ..boxed(32, 1, None)
            },
            Annotation {
                bbox: None,
                keypoints: Some(vec![1.0, 1.0, 2.0, 9.0, 5.0, 1.0, 100.0, 100.0, 0.0]),
                ..boxed(33, 2, None)
            },
            Annotation {
                bbox: None,
                ..boxed(34, 2, None)
            },
            // A polygon on an image without a size, and one on no image.
            Annotation {
                segmentation: Some(Segmentation::Polygon(vec![vec![
                    0.0, 0.0, 20.0, 0.0, 20.0, 10.0,
                ]])),
                ..boxed(35, 3, None)
            },
            boxed(36, 77, None),
            // An id given twice: the lookup keeps the last.
            boxed(40, 2, Some(1.0)),
        ];
        let image = |id: u64, side: u32| types::Image {
            id,
            width: side,
            height: side,
            ..Default::default()
        };
        types::Dataset {
            images: vec![image(2, 200), image(1, 100), image(3, 0), image(4, 50)],
            annotations,
            categories: vec![
                Category {
                    id: 2,
                    name: "two".into(),
                    ..Default::default()
                },
                Category {
                    id: 1,
                    ..Default::default()
                },
                Category {
                    id: 9,
                    name: "unused".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    /// The two fills of a ground-truth table agree: what a box evaluation
    /// reads of the columns is, row for row, what it reads of the records
    /// once its area fill has run, under the same ids and the same grouping.
    #[test]
    fn the_matcher_view_is_the_table_and_index_of_the_records() {
        let dataset = Dataset::from_records(records()).unwrap();
        let view = dataset.matcher_view();
        let mut coco = dataset.to_coco();
        coco.fill_missing_areas();
        let anns = &coco.dataset.annotations;
        let mut table = GroundTruthTable::from_records(anns);
        table.fill_boxes(anns);

        assert_eq!(view.len(), anns.len());
        let mut flags_seen = std::collections::HashSet::new();
        for (i, ann) in anns.iter().enumerate() {
            assert_eq!(
                view.table.area(i).to_bits(),
                table.area(i).to_bits(),
                "area of annotation {}",
                ann.id
            );
            assert_eq!(view.table.flags(i), table.flags(i), "flags of {}", ann.id);
            assert_eq!(view.table.bbox(i), table.bbox(i), "box of {}", ann.id);
            let flags = table.flags(i);
            flags_seen.insert((
                flags.crowd(),
                flags.group_of(),
                flags.lvis_ignore(),
                flags.no_labeled_keypoints(),
            ));
        }
        // The fixture sets and clears each flag, and derives areas.
        for bit in 0..4 {
            let of = |f: &(bool, bool, bool, bool)| [f.0, f.1, f.2, f.3][bit];
            assert!(flags_seen.iter().any(of) && !flags_seen.iter().all(of));
        }
        let derived = |id: u64| {
            let i = anns.iter().position(|a| a.id == id).unwrap();
            view.table.area(i)
        };
        assert_eq!(derived(30), 60.0 * 40.0, "from the box");
        assert_eq!(derived(31), 200.0, "from the mask, before the box");
        assert_eq!(derived(32), 60.0, "from the rotated box");
        assert_eq!(derived(33), 8.0 * 4.0, "from the labeled keypoints");
        assert_eq!(derived(34), 0.0, "from nothing");

        assert_eq!(&view.index, coco.ann_index());
        assert_eq!(&view.ids, coco.id_index());
        assert!(view.has_boxes);
        let image_ids: Vec<u64> = coco.dataset.images.iter().map(|i| i.id).collect();
        assert_eq!(view.image_ids, image_ids);
        assert_eq!(
            serde_json::to_value(&view.categories).unwrap(),
            serde_json::to_value(&coco.dataset.categories).unwrap()
        );
        assert_eq!(view.categories[1].name, "cat_1");
        assert_eq!(view.labels, vec![1, 2]);
    }

    /// Results are checked against the columns as against the records: the
    /// same warnings for an image and a category the ground truth lacks, and
    /// for boxes that read as corner pairs.
    #[test]
    fn results_are_checked_against_columns_as_against_records() {
        use crate::coco::GtSource;
        use crate::predictions::{BoxDetections, BoxFormat, Predictions};

        let dataset = Arc::new(Dataset::from_records(records()).unwrap());
        let columns = GtSource::Columns(Arc::new(dataset.ground_truth()));
        let coco = GtSource::Records(Arc::new(dataset.to_coco()));
        let boxes = |image_ids: Vec<u64>, category_ids: Vec<u64>, b: [f64; 4]| {
            let n = image_ids.len();
            let dets = BoxDetections {
                image_ids,
                category_ids,
                boxes: vec![b; n],
                scores: vec![0.5; n],
            };
            Predictions::from_boxes(dets, BoxFormat::Xywh).unwrap()
        };
        for (pred, warnings) in [
            (boxes(vec![1, 2, 4], vec![1, 2, 9], [1.0, 1.0, 5.0, 5.0]), 0),
            (
                boxes(vec![1, 55, 3], vec![1, 2, 8], [1.0, 1.0, 5.0, 5.0]),
                2,
            ),
            // Past the image as a size, inside it as a corner.
            (
                boxes(vec![1, 1, 2], vec![1, 1, 1], [60.0, 60.0, 90.0, 90.0]),
                1,
            ),
        ] {
            let by_columns = pred.columns_for(&columns).unwrap().unwrap();
            let by_records = pred.columns_for(&coco).unwrap().unwrap();
            assert_eq!(by_columns.load_warnings(), by_records.load_warnings());
            assert_eq!(by_columns.load_warnings().len(), warnings);
        }
    }
}
