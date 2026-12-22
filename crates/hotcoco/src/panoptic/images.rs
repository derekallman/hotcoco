//! Panoptic evaluation one image at a time, as a validation loop has the
//! data: [`PanopticEval::update_images`] and what goes with it.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use super::{
    ImageCounts, PanopticDataset, PanopticEval, SegmentInfo, category_index, count_image,
    labels_from_ids, unique_categories,
};
use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::image_ids::ImageIds;
use crate::metrics::semantic::{Label, LabelMap, LabelPairOp};
use crate::primitives::panoptic::{Overlaps, Side, VOID};
use crate::primitives::sim::ForkSafe;
use crate::types::Category;

/// First bytes of [`PanopticEval::to_bytes`] output.
const MAGIC: &[u8; 4] = b"HCPQ";

/// The layout after [`MAGIC`]; one more with every change to it.
const VERSION: u32 = 1;

/// One image of [`PanopticEval::update_images`]: on each side a map of
/// segment ids, and the category of each id.
///
/// ```
/// use std::borrow::Cow;
/// use hotcoco::panoptic::{ImageUpdate, PanopticEval, SegmentInfo};
/// use hotcoco::metrics::semantic::LabelMap;
/// use hotcoco::Category;
///
/// let segment = |id, category_id| SegmentInfo {
///     id,
///     category_id,
///     area: None,
///     bbox: None,
///     iscrowd: false,
///     segmentation: None,
/// };
/// // Four pixels: segment 1 in the ground truth, segment 5 in the prediction.
/// let gt = LabelMap::I32(Cow::Borrowed(&[1, 1, 1, 1]));
/// let pred = LabelMap::I32(Cow::Borrowed(&[5, 5, 5, 0]));
/// let (gt_segments, pred_segments) = ([segment(1, 10)], [segment(5, 10)]);
///
/// let person = Category { id: 10, name: "person".into(), isthing: Some(true), ..Default::default() };
/// let mut ev = PanopticEval::with_categories(vec![person]);
/// ev.update_images(&[ImageUpdate::new(&gt, &gt_segments, &pred, &pred_segments)])?;
/// ev.run()?;
/// assert_eq!(ev.result().expect("ran").all.scores.pq, 0.75);
/// # Ok::<(), hotcoco::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ImageUpdate<'a> {
    gt: &'a LabelMap<'a>,
    gt_segments: &'a [SegmentInfo],
    pred: &'a LabelMap<'a>,
    pred_segments: &'a [SegmentInfo],
    id: Option<u64>,
    /// The id given for the prediction alone.
    pred_id: Option<u64>,
    /// The texts of the ids here that are text.
    names: Option<&'a IdNames>,
}

impl<'a> ImageUpdate<'a> {
    /// One image: the ground truth's map of segment ids and its segments,
    /// then the prediction's.
    ///
    /// The two maps hold the same pixels in the same order. A pixel of `0`
    /// or `-1` is void: it belongs to no segment. Of a [`SegmentInfo`], `id`,
    /// `category_id`, and the ground truth's `iscrowd` are read. `area` is
    /// not: a segment's area is its pixels in the map.
    pub fn new(
        gt: &'a LabelMap<'a>,
        gt_segments: &'a [SegmentInfo],
        pred: &'a LabelMap<'a>,
        pred_segments: &'a [SegmentInfo],
    ) -> Self {
        ImageUpdate {
            gt,
            gt_segments,
            pred,
            pred_segments,
            id: None,
            pred_id: None,
            names: None,
        }
    }

    /// Sets the image's id.
    #[must_use]
    pub fn image_id(mut self, id: u64) -> Self {
        self.id = Some(id);
        self
    }

    /// Sets the image id the prediction was given with, when it carries one
    /// of its own. It must be the item's.
    #[must_use]
    pub fn pred_image_id(mut self, id: u64) -> Self {
        self.pred_id = Some(id);
        self
    }

    /// Sets the texts of the item's ids that are text: the image's, and its
    /// segments' categories. A segment's own id is a pixel value, a number.
    #[must_use]
    pub fn id_names(mut self, names: &'a IdNames) -> Self {
        self.names = Some(names);
        self
    }

    /// Adds the texts of the item's ids to `names`.
    fn join_names(&self, names: &mut IdNames) -> Result<()> {
        let Some(ours) = self.names else {
            return Ok(());
        };
        let segments = self.gt_segments.iter().chain(self.pred_segments);
        let ids = self.id.into_iter().chain(self.pred_id);
        names.join_some(ours, ids.chain(segments.map(|s| s.category_id)))
    }

    /// The image id the item carries, if any.
    fn given_id(&self, at: usize) -> Result<Option<u64>> {
        match (self.id, self.pred_id) {
            (Some(gt), Some(pred)) if gt != pred => Err(Error::InvalidInput(format!(
                "gt[{at}] and pred[{at}] name images {gt} and {pred}: item {at} of each list is \
                 one image"
            ))),
            (gt, pred) => Ok(gt.or(pred)),
        }
    }

    /// The image's counts. An error names the segment, not the image.
    fn count(&self, image_id: u64, categories: &FxHashMap<u64, usize>) -> Result<ImageCounts> {
        for (side, segments) in [
            ("ground-truth", self.gt_segments),
            ("predicted", self.pred_segments),
        ] {
            if segments.iter().any(|s| s.id == u64::from(VOID)) {
                return Err(Error::InvalidInput(format!(
                    "a {side} segment has id 0, which is void in a map of segment ids: number \
                     the segments from 1"
                )));
            }
        }
        let overlaps = self.overlaps()?;
        let listed: FxHashSet<u64> = self.gt_segments.iter().map(|s| s.id).collect();
        if let Some((label, _)) = (overlaps.gt_areas().into_iter())
            .find(|&(l, _)| l != VOID && !listed.contains(&u64::from(l)))
        {
            return Err(Error::InvalidInput(format!(
                "ground-truth segment {label} is in the label map but not in segments_info"
            )));
        }
        // A stated area is the file's, and a loop's map may have been resized
        // since: the pixels decide.
        let gt_segments: Vec<SegmentInfo> = (self.gt_segments.iter())
            .map(|s| SegmentInfo {
                id: s.id,
                category_id: s.category_id,
                area: None,
                bbox: None,
                iscrowd: s.iscrowd,
                segmentation: None,
            })
            .collect();
        let gt = labels_from_ids(&gt_segments, |l| overlaps.iter().any(|(g, _, _)| g == l));
        let pred = labels_from_ids(self.pred_segments, |l| {
            overlaps.iter().any(|(_, p, _)| p == l)
        });
        count_image(image_id, &gt, &pred, &overlaps, categories)
    }

    /// The pixels every pair of segment ids shares.
    fn overlaps(&self) -> Result<Overlaps> {
        let (gt, pred) = (map_len(self.gt), map_len(self.pred));
        if gt != pred {
            return Err(Error::InvalidInput(format!(
                "the ground-truth map has {gt} pixels and the predicted map {pred}"
            )));
        }
        LabelMap::with_pair(self.gt, self.pred, CountOverlaps).map_err(|(side, i, value)| {
            let side = match side {
                Side::Gt => "ground-truth",
                Side::Pred => "predicted",
            };
            Error::InvalidInput(match value {
                Some(v) => {
                    format!("{side} pixel {i} has label {v}; segment ids must fit in 32 bits")
                }
                None => format!(
                    "{side} pixel {i} has a negative label; a segment id is positive, and 0 and \
                     -1 are void"
                ),
            })
        })
    }
}

/// How many pixels a map holds.
fn map_len(map: &LabelMap<'_>) -> usize {
    match map {
        LabelMap::U8(m) => m.len(),
        LabelMap::U16(m) => m.len(),
        LabelMap::U64(m) => m.len(),
        LabelMap::I32(m) => m.len(),
        LabelMap::I64(m) => m.len(),
    }
}

/// A pixel's segment id. `-1` is void, as `0` is: Detectron2 and Hugging Face
/// models both write it for a pixel in no segment. `None` for any other
/// label that no 32 bits hold.
fn segment_id<L: Label>(label: L) -> Option<u32> {
    match label.index() {
        Some(id) => u32::try_from(id).ok(),
        // The one negative label whose 64 bits are all set.
        None => (label.clamped(u64::MAX) == u64::MAX).then_some(VOID),
    }
}

/// The overlap histogram of a map pair, for [`LabelMap::with_pair`]; on a
/// label that is no segment id, the side, the pixel, and the value.
struct CountOverlaps;

impl LabelPairOp for CountOverlaps {
    type Output = std::result::Result<Overlaps, (Side, usize, Option<u64>)>;

    fn run<G: Label, P: Label>(self, gt: &[G], pred: &[P]) -> Self::Output {
        Overlaps::compute_labels(gt, pred, segment_id, segment_id).map_err(|(side, i)| {
            let value = match side {
                Side::Gt => gt[i].index(),
                Side::Pred => pred[i].index(),
            };
            (side, i, value)
        })
    }
}

/// What an evaluator fed image by image has counted so far.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Images {
    source: ImageIds,
    /// By image id, so the sums do not depend on the order images came in.
    counts: BTreeMap<u64, ImageCounts>,
}

impl Images {
    pub(super) fn counts(&self) -> impl ExactSizeIterator<Item = &ImageCounts> {
        self.counts.values()
    }

    /// [`counts`](Self::counts) in the order of the images' ids, those that
    /// are text by their texts: the order the IoUs are summed in.
    pub(super) fn in_order(&self, names: &IdNames) -> Vec<&ImageCounts> {
        let mut ids: Vec<u64> = self.counts.keys().copied().collect();
        names.sort(&mut ids);
        ids.iter().map(|id| &self.counts[id]).collect()
    }
}

/// [`PanopticEval::to_bytes`] after its magic and version.
#[derive(Serialize, Deserialize)]
struct State {
    categories: Vec<Category>,
    names: IdNames,
    images: Images,
}

/// The error for a loop's method on an evaluator made by
/// [`PanopticEval::new`]. `what` is what that evaluator does not do.
fn holds_datasets(what: &str) -> Error {
    Error::InvalidState(format!(
        "an evaluator made with its ground truth and predictions {what}: make one with the \
         classes alone, and give it the images"
    ))
}

impl PanopticEval {
    /// An evaluator over `categories` that is given its images by
    /// [`update_images`](Self::update_images).
    ///
    /// [`run`](Self::run) then sums the images given so far. It takes further
    /// images after, and the next `run` sums them too.
    pub fn with_categories(categories: Vec<Category>) -> Self {
        let gt = PanopticDataset {
            categories,
            ..Default::default()
        };
        PanopticEval {
            images: Some(Images::default()),
            ..PanopticEval::new(gt, PanopticDataset::default())
        }
    }

    /// Sets the texts of the categories' ids that are text.
    #[must_use]
    pub fn with_id_names(mut self, names: IdNames) -> Self {
        self.names = names;
        self
    }

    /// The texts of the ids that were text: of the categories, and of the
    /// images of the updates.
    pub fn id_names(&self) -> &IdNames {
        &self.names
    }

    /// Match a batch of images and keep their counts, not their maps.
    ///
    /// Images need no ids: each is then a new image, numbered in the order
    /// given. When they carry ids ([`ImageUpdate::image_id`]), an image seen
    /// again replaces its earlier counts. Images are counted in parallel, and
    /// the numbers do not depend on the order or the batches they came in.
    ///
    /// An earlier [`result`](Self::result) is dropped: it is not of the
    /// images the evaluator now has.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`] for a segment on either side in a
    /// category the evaluator does not have. [`Error::InvalidInput`] for maps
    /// of different sizes, a pixel that is no segment id, an id in a map
    /// that its segments do not list, a predicted segment without pixels, a
    /// segment with id 0, one image twice, and images of which only some
    /// carry ids. [`Error::InvalidState`] for an evaluator made by
    /// [`new`](Self::new), and when this call gives ids and an earlier one
    /// did not, or the reverse. The evaluator is then as it was.
    pub fn update_images(&mut self, images: &[ImageUpdate<'_>]) -> Result<()> {
        // Added before the update is known to be good: one that is refused
        // leaves some that no id here uses.
        for image in images {
            image.join_names(&mut self.names)?;
        }
        (self.update_items(images)).map_err(|e| self.names.tell_error(e))
    }

    fn update_items(&mut self, images: &[ImageUpdate<'_>]) -> Result<()> {
        let categories = category_index(&self.gt.categories);
        let Some(fed) = &mut self.images else {
            return Err(holds_datasets("takes no update"));
        };
        if images.is_empty() {
            return Ok(());
        }
        let given = (images.iter().enumerate())
            .map(|(at, image)| image.given_id(at))
            .collect::<Result<Vec<_>>>()?;
        let (source, ids) = numbered(fed.source, &given)?;
        let seen = fed.counts.keys().copied().take(1);
        let given = given.into_iter().flatten();
        (self.names).check_one_kind("the image ids, with those so far,", seen.chain(given))?;

        let unknown: BTreeSet<u64> = (images.iter())
            .flat_map(|image| image.gt_segments.iter().chain(image.pred_segments))
            .map(|s| s.category_id)
            .filter(|id| !categories.contains_key(id))
            .collect();
        if !unknown.is_empty() {
            return Err(Error::UnknownCategoryIds(unknown.into_iter().collect()));
        }

        let counts: Vec<Result<ImageCounts>> = images
            .par_iter()
            .fork_safe()
            .zip(&ids)
            .map(|(image, &id)| image.count(id, &categories))
            .collect();
        // The first bad image in the order given, whichever failed first.
        let counts = (counts.into_iter().enumerate())
            .map(|(at, counts)| {
                counts.map_err(|e| match e {
                    Error::InvalidInput(m) => {
                        Error::InvalidInput(format!("gt[{at}] and pred[{at}]: {m}"))
                    }
                    other => other,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        fed.source = source;
        fed.counts.extend(ids.into_iter().zip(counts));
        self.clear();
        Ok(())
    }

    /// Fold the images given to `other` into this evaluator, as if they had
    /// been given here: the use is a run split across processes.
    ///
    /// When the images carry ids, an image in both keeps `other`'s counts.
    /// When neither evaluator's do, `other`'s images are numbered after this
    /// one's and every image is kept, so each process must have been given
    /// different images.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when the two have different categories.
    /// [`Error::InvalidState`] when either was made by [`new`](Self::new), or
    /// the images of one carry ids and the other's do not. This evaluator is
    /// then as it was.
    pub fn merge(&mut self, other: PanopticEval) -> Result<()> {
        let same = category_key(&self.gt.categories) == category_key(&other.gt.categories);
        self.names.join(&other.names)?;
        let (Some(ours), Some(theirs)) = (&mut self.images, other.images) else {
            return Err(holds_datasets("cannot be merged"));
        };
        if !same {
            return Err(Error::InvalidInput(
                "cannot merge PanopticEvals with different classes: every process must make its \
                 evaluator with the same ones"
                    .into(),
            ));
        }
        let (source, offset) = ours.source.merged(theirs.source)?;
        let firsts = [&ours.counts, &theirs.counts].map(|c| c.keys().next().copied());
        let firsts = firsts.into_iter().flatten();
        (self.names).check_one_kind("the image ids of the two evaluators", firsts)?;
        ours.source = source;
        (ours.counts).extend(theirs.counts.into_iter().map(|(id, mut counts)| {
            counts.matches.image_id += offset;
            (id + offset, counts)
        }));
        self.clear();
        Ok(())
    }

    /// The evaluator as bytes, to send to another process:
    /// [`from_bytes`](Self::from_bytes) restores it. The categories and
    /// every image's counts are written; a [`result`](Self::result) is not,
    /// and [`run`](Self::run) gives it again.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] for an evaluator made by [`new`](Self::new).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let images = (self.images.clone()).ok_or_else(|| holds_datasets("cannot be serialized"))?;
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        let state = State {
            categories: self.gt.categories.clone(),
            names: self.names.clone(),
            images,
        };
        serde_json::to_writer(&mut out, &state)?;
        Ok(out)
    }

    /// Restore an evaluator from [`to_bytes`](Self::to_bytes) output.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for bytes that `to_bytes` did not write, that
    /// were cut short, or that are in a format this build does not know.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |why: &str| Error::InvalidInput(format!("invalid PanopticEval state: {why}"));
        let (Some(MAGIC), Some(version)) = (bytes.first_chunk(), bytes.get(4..8)) else {
            return Err(bad("not a PanopticEval state"));
        };
        let version = u32::from_le_bytes(version.try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(bad(&format!(
                "format version {version}, this build reads version {VERSION}"
            )));
        }
        let state: State = serde_json::from_slice(&bytes[8..]).map_err(|e| bad(&e.to_string()))?;
        let mut ev = PanopticEval::with_categories(state.categories).with_id_names(state.names);
        let n = category_index(&ev.gt.categories).len();
        let in_range = |c: &ImageCounts| c.pixels.iter().all(|&(g, p, _)| g < n && p <= n);
        if !state.images.counts().all(in_range) {
            return Err(bad("a count for a category it does not have"));
        }
        ev.images = Some(state.images);
        Ok(ev)
    }

    /// Drop the result of an earlier run.
    fn clear(&mut self) {
        self.result = None;
        self.eval_imgs = Vec::new();
    }
}

/// The ids of an update's images, and where the evaluator's ids come from
/// after it. `given` holds what each image carries.
fn numbered(source: ImageIds, given: &[Option<u64>]) -> Result<(ImageIds, Vec<u64>)> {
    if given.iter().all(Option::is_none) {
        let before = source.check_counted()?;
        let count = before + given.len() as u64;
        return Ok((ImageIds::Counted { count }, (before + 1..=count).collect()));
    }
    let mut seen = FxHashMap::default();
    let mut ids = Vec::with_capacity(given.len());
    for (at, id) in given.iter().enumerate() {
        let id = id.ok_or_else(|| {
            Error::InvalidInput(format!(
                "gt[{at}] and pred[{at}] carry no image_id and other items do: give every item \
                 an image_id, or none"
            ))
        })?;
        if let Some(earlier) = seen.insert(id, at) {
            return Err(Error::InvalidInput(format!(
                "gt[{earlier}] and gt[{at}] are both image {id}: one update holds an image once"
            )));
        }
        ids.push(id);
    }
    source.check_given()?;
    Ok((ImageIds::Given, ids))
}

/// What [`PanopticEval::merge`] compares of two category lists: the fields a
/// result reads, by id.
fn category_key(categories: &[Category]) -> BTreeMap<u64, (&str, Option<bool>)> {
    unique_categories(categories)
        .map(|c| (c.id, (c.name.as_str(), c.isthing)))
        .collect()
}
