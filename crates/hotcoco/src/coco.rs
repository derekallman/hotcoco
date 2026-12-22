//! COCO dataset loading and querying API.
//!
//! Faithful port of `pycocotools/coco.py`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::primitives::sim::ForkSafe;
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::ann_index::{AnnIndex, Duplicates, IdIndex};
use crate::error::Error;
use crate::json::BoxResults;
use crate::mask::{self, MaskView, RleRef};
use crate::predictions::BoxDetections;
use crate::primitives::greedy::descending_score_key;
use crate::primitives::sim::worth_parallel;
use crate::types::{Annotation, Category, Dataset, Image, Rle, Segmentation, bbox_within_image};

/// The ids [`COCO::merge_with`] offsets so that none collides. It keeps the
/// others as they are.
#[derive(Clone, Copy)]
pub(crate) struct OffsetIds {
    pub images: bool,
    pub annotations: bool,
}

/// The COCO dataset API for loading, querying, and indexing annotations.
#[derive(Clone)]
pub struct COCO {
    /// The raw dataset. Public and mutable for pycocotools-style direct
    /// manipulation — but the query indices do **not** track it: after
    /// mutating `dataset` in place, call [`create_index`](Self::create_index)
    /// or every `get_*`/`load_*` method answers from the stale index.
    pub dataset: Dataset,
    /// Non-fatal problems noticed while loading/indexing; see
    /// [`load_warnings`](Self::load_warnings).
    warnings: Vec<String>,
    /// ann_id -> index into dataset.annotations
    anns: IdIndex,
    /// img_id -> index into dataset.images
    imgs: FxHashMap<u64, usize>,
    /// cat_id -> index into dataset.categories
    cats: FxHashMap<u64, usize>,
    /// cat_id -> [img_id, ...] (unique)
    /// `pub(crate)` so `quality::stats` can read it — `COCO::stats` lives there,
    /// since dataset statistics are introspection output rather than schema.
    pub(crate) cat_to_imgs: FxHashMap<u64, Vec<u64>>,
    /// Annotation ids by image and by (image, category), in JSON array
    /// order — see [`AnnIndex`] for why that order is contract.
    index: AnnIndex,
    /// Set by [`cap_detections_per_image`](Self::cap_detections_per_image):
    /// this results set is an lvis-api `LVISResults`, already capped (or
    /// explicitly left uncapped), so LVIS evaluation takes it as is instead of
    /// applying its default cap again.
    per_image_capped: bool,
}

/// Detections LVIS keeps per image, across categories: lvis-api's
/// `LVISResults` default, which `LVISEval` applies to every raw results list
/// whatever its own `params.max_dets`. The only owner of the number — both the
/// LVIS default `max_dets` and the per-image cap read it.
pub(crate) const LVIS_MAX_DETS_PER_IMAGE: usize = 300;

/// What kind of results a detection file holds, decided from its first
/// annotation.
///
/// pycocotools' `loadRes` infers this the same way and in the same order — a
/// bbox wins outright, then a segmentation, then keypoints — and derives the
/// missing geometry to match. The kind is a property of the *file*, not of each
/// annotation: one detection deciding for all of them is the pycocotools
/// behavior, faithfully kept.
///
/// `Obb` is a hotcoco extension with no pycocotools counterpart, so it sits last
/// and cannot displace any of the three.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ResultKind {
    Bbox,
    Segm,
    Keypoints,
    Obb,
}

impl ResultKind {
    /// `None` when the annotation carries no geometry at all, in which case
    /// nothing is derived and the results pass through untouched.
    fn of(first: &Annotation) -> Option<Self> {
        if first.bbox.is_some() {
            Some(ResultKind::Bbox)
        } else if first.segmentation.is_some() {
            // Segmentation outranks keypoints even when both are present —
            // pycocotools' `elif 'segmentation' in anns[0]` order.
            Some(ResultKind::Segm)
        } else if first.keypoints.is_some() {
            Some(ResultKind::Keypoints)
        } else if first.obb.is_some() {
            Some(ResultKind::Obb)
        } else {
            None
        }
    }
}

/// The fields of one result `load_res` checks before keeping it, read from a
/// record or from a row of a detection array, so the two are checked by one
/// function: [`COCO::check_results`].
struct ResultFields<'a> {
    id: u64,
    image_id: u64,
    category_id: u64,
    score: Option<f64>,
    bbox: Option<&'a [f64; 4]>,
}

/// A detection row's category: its seventh column, or 1 for a six-column
/// row, as pycocotools' `loadNumpyAnnotations` assigns.
fn detection_category(row: &[f64], ncols: usize) -> u64 {
    if ncols == 7 { row[6] as u64 } else { 1 }
}

/// A fraction-of-the-images argument of [`COCO::split`] or [`COCO::sample`]:
/// in `[0, 1]`, which NaN is not.
fn fraction(name: &str, value: f64) -> crate::error::Result<()> {
    if (0.0..=1.0).contains(&value) {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "{name} must be between 0 and 1, got {value}"
    )))
}

/// The image ids of each part of a split.
pub(crate) struct SplitIds {
    pub(crate) train: Vec<u64>,
    pub(crate) val: Vec<u64>,
    pub(crate) test: Option<Vec<u64>>,
}

/// Which images go to which part of a split: the one rule behind
/// [`COCO::split`] and [`data::Dataset::split`](crate::data::Dataset::split).
/// `img_ids` is every image's id, in file order; a part holds the images
/// whose id it lists.
pub(crate) fn split_image_ids(
    mut img_ids: Vec<u64>,
    val_frac: f64,
    test_frac: Option<f64>,
    seed: u64,
) -> crate::error::Result<SplitIds> {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;

    fraction("val_frac", val_frac)?;
    if let Some(test_frac) = test_frac {
        fraction("test_frac", test_frac)?;
        if val_frac + test_frac > 1.0 {
            return Err(Error::InvalidInput(format!(
                "val_frac + test_frac must be at most 1, got {val_frac} + {test_frac}"
            )));
        }
    }

    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    img_ids.shuffle(&mut rng);

    let n = img_ids.len();
    let n_val = ((n as f64 * val_frac).round() as usize).min(n);
    let n_test = test_frac.map_or(0, |f| {
        ((n as f64 * f).round() as usize).min(n.saturating_sub(n_val))
    });
    let n_train = n.saturating_sub(n_val + n_test);

    let test = test_frac.map(|_| img_ids[n_train + n_val..].to_vec());
    let val = img_ids[n_train..n_train + n_val].to_vec();
    img_ids.truncate(n_train);
    Ok(SplitIds {
        train: img_ids,
        val,
        test,
    })
}

/// The id in `canonical` of each category of `categories`, matched by name
/// and supercategory: what a merge gives the ids of a later dataset.
///
/// # Errors
///
/// `Error::InvalidInput` when the two do not have the same categories.
pub(crate) fn category_remap(
    canonical: &[Category],
    categories: &[Category],
) -> crate::error::Result<HashMap<u64, u64>> {
    if std::ptr::eq(canonical, categories) {
        return Ok(canonical.iter().map(|c| (c.id, c.id)).collect());
    }
    if categories.len() != canonical.len() {
        return Err(Error::InvalidInput(format!(
            "Cannot merge: datasets have different numbers of categories ({} vs {})",
            canonical.len(),
            categories.len()
        )));
    }
    let id_of: HashMap<(&str, Option<&str>), u64> = canonical
        .iter()
        .map(|c| ((c.name.as_str(), c.supercategory.as_deref()), c.id))
        .collect();
    categories
        .iter()
        .map(|c| {
            let id = id_of.get(&(c.name.as_str(), c.supercategory.as_deref()));
            id.map(|&id| (c.id, id)).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Cannot merge: category '{}' not found in first dataset",
                    c.name
                ))
            })
        })
        .collect()
}

/// Which images a sample holds: the one rule behind [`COCO::sample`] and
/// [`data::Dataset::sample`](crate::data::Dataset::sample). `img_ids` is
/// every image's id, in file order.
pub(crate) fn sample_image_ids(
    mut img_ids: Vec<u64>,
    n: Option<usize>,
    frac: Option<f64>,
    seed: u64,
) -> crate::error::Result<Vec<u64>> {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;

    if let Some(frac) = frac {
        fraction("frac", frac)?;
    }

    let total = img_ids.len();
    let count = match (n, frac) {
        (Some(n), _) => n.min(total),
        // Truncated, past the float error in the product: `0.29 * 100` is
        // 28.999…, which is 29 images, not 28.
        (None, Some(f)) => ((total as f64 * f + 1e-9) as usize).min(total),
        (None, None) => total,
    };

    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    img_ids.shuffle(&mut rng);
    img_ids.truncate(count);
    Ok(img_ids)
}

/// Ground-truth annotations as columns, for [`COCO::from_arrays`]: parallel,
/// one entry per annotation, each optional column defaulted when `None`.
#[derive(Debug, Clone, Default)]
pub struct AnnotationColumns {
    /// The image each annotation is on.
    pub image_ids: Vec<u64>,
    /// The category of each annotation.
    pub category_ids: Vec<u64>,
    /// COCO `[x, y, w, h]` boxes.
    pub boxes: Vec<[f64; 4]>,
    /// Annotation ids. Default: `1` to `n`.
    pub ids: Option<Vec<u64>>,
    /// Areas. Default: each box's `w * h`. Required with `segmentation`.
    pub area: Option<Vec<f64>>,
    /// Crowd flags. Default: all false.
    pub iscrowd: Option<Vec<bool>>,
    /// An RLE or polygon segmentation per annotation.
    pub segmentation: Option<Vec<Segmentation>>,
}

/// How many rows of `ncols` columns `rows` holds.
///
/// # Panics
///
/// If `ncols` is not 6 or 7, or `rows` is not a whole number of rows.
fn detection_row_count(rows: &[f64], ncols: usize) -> usize {
    assert!(
        ncols == 6 || ncols == 7,
        "detections_from_rows: 6 or 7 columns, got {ncols}"
    );
    assert_eq!(rows.len() % ncols, 0, "detections_from_rows: a partial row");
    rows.len() / ncols
}

/// The area `load_res` gives a box result: its width times its height.
pub(crate) fn box_area(bbox: &[f64; 4]) -> f64 {
    bbox[2] * bbox[3]
}

impl<'a> ResultFields<'a> {
    fn of(ann: &'a Annotation) -> Self {
        ResultFields {
            id: ann.id,
            image_id: ann.image_id,
            category_id: ann.category_id,
            score: ann.score,
            bbox: ann.bbox.as_ref(),
        }
    }
}

/// How a missing `area` is derived: COCO's instance area for ground truth, or
/// `load_res`'s precedence for results.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AreaRule {
    /// The mask's pixel count when it has any, then the rotated box's `w × h`,
    /// then the box's, then the extent of the labeled keypoints.
    Instance,
    /// The order `load_res` derives a result's area in ([`ResultKind::of`]):
    /// the box's `w × h`, then the mask's pixel count, then the extent of every
    /// keypoint, as pycocotools' `loadRes` takes it, then the rotated box's.
    Result,
}

/// The area-range predicate behind [`COCO::get_ann_ids`] and [`COCO::filter`].
/// pycocotools is strict in `getAnnIds` (`lo < area < hi`) and inclusive in
/// evaluation (`area < lo or area > hi` ignores), so `get_ann_ids` passes
/// `Bounds::Open` and `filter`, which prepares data for evaluation,
/// `Bounds::Closed`.
///
/// An annotation without an `area` value never matches an explicit range.
/// pycocotools' `getAnnIds` reads `ann['area']` unconditionally and raises
/// `KeyError` on a missing key; a filter cannot raise, so exclusion is the
/// closest faithful behavior (it never fabricates an area of 0.0, which used
/// to make area-less annotations match any range starting at 0). An evaluator
/// derives the area instead ([`COCO::fill_missing_areas`]), because it has to
/// place every annotation in an area range.
fn area_in_range(ann: &Annotation, rng: [f64; 2], bounds: Bounds) -> bool {
    ann.area.is_some_and(|a| match bounds {
        Bounds::Open => a > rng[0] && a < rng[1],
        Bounds::Closed => a >= rng[0] && a <= rng[1],
    })
}

/// Whether an area range includes its end points; see [`area_in_range`].
#[derive(Clone, Copy)]
enum Bounds {
    Open,
    Closed,
}

/// How many annotations a `COCO`, or evaluated pairs a `COCOeval`, must hold
/// before dropping it frees them on the thread pool rather than the caller's
/// thread.
pub(crate) const BACKGROUND_DROP: usize = 100_000;

/// A large annotation list is freed off the caller's thread. Freeing 1.5M
/// annotations walks every record for the parts it may own — about 25 ms on
/// an M1 — and a Python caller would hold the GIL throughout; evaluation
/// frameworks drop their result sets at the end of every `compute()`.
impl Drop for COCO {
    fn drop(&mut self) {
        if self.dataset.annotations.len() >= BACKGROUND_DROP {
            let annotations = std::mem::take(&mut self.dataset.annotations);
            crate::primitives::sim::drop_in_background(annotations);
        }
    }
}

/// How `bbox` sits in a `img_w × img_h` image under each reading of its four
/// numbers. `Some(true)`: it runs past the image as `[x, y, w, h]` and fits it
/// as `[x1, y1, x2, y2]`, the signature of a corner-pair box in a results file.
/// `Some(false)`: any other box. `None`: the image size is unknown, so there is
/// nothing to measure against.
fn reads_as_corner_pair(bbox: &[f64; 4], img_w: u32, img_h: u32) -> Option<bool> {
    if img_w == 0 || img_h == 0 {
        return None;
    }
    let [x1, y1, x2, y2] = *bbox;
    let as_xyxy = [x1, y1, x2 - x1, y2 - y1];
    Some(!bbox_within_image(bbox, img_w, img_h) && bbox_within_image(&as_xyxy, img_w, img_h))
}

/// One `load_res_anns` validation pass's result: the first NaN score, unknown
/// image, and unknown category, then the corner-pair census as
/// `(boxes measured, boxes reading as corner pairs)`.
type Checked = ([Option<usize>; 3], (usize, usize));

/// Why `load_res` rejects a NaN score, from a file and a list alike.
/// The error for annotation `i` carrying a NaN score; `context` is the caller's
/// prefix (`"load_res(): "`), empty for the evaluator.
pub(crate) fn nan_score_error(context: &str, i: usize, id: u64, image_id: u64) -> Error {
    Error::InvalidInput(format!(
        "{context}annotation {i} (id {id}, image_id {image_id}) has a NaN score. {NAN_SCORE_WHY}"
    ))
}

pub(crate) const NAN_SCORE_WHY: &str = "Scores order the detection ranking, and NaN makes that order \
     undefined — every metric downstream would be meaningless. Filter or repair these \
     detections before evaluating.";

/// Why a box run rejects a detection box that holds NaN.
pub(crate) const NAN_BOX_WHY: &str = "A box run reads it, a box holding NaN has no defined \
     overlap with any other, and one can score as a perfect match. Filter or repair these \
     detections before evaluating.";

/// [`COCO::check_scores`] over `anns`: every one has a score, and none is
/// NaN.
pub(crate) fn check_scores(anns: &[Annotation]) -> crate::error::Result<()> {
    // Every `evaluate()` runs this over the whole results set, which at
    // validation scale is a walk over a million records: in parallel past
    // the shared threshold, still naming the first offender.
    let unrankable = |ann: &Annotation| ann.score.is_none_or(f64::is_nan);
    let first = if worth_parallel(anns.len()) {
        anns.par_iter().fork_safe().position_first(unrankable)
    } else {
        anns.iter().position(unrankable)
    };
    match first {
        Some(i) if anns[i].score.is_none() => Err(Error::InvalidInput(format!(
            "annotation {i} (id {}, image_id {}) has no score. Detections are ranked \
             by score, so each needs one: a null, or an Infinity token in a JSON \
             file, reads as none.",
            anns[i].id, anns[i].image_id
        ))),
        Some(i) => Err(nan_score_error("", i, anns[i].id, anns[i].image_id)),
        None => Ok(()),
    }
}

/// Give every category of `categories` without a `name` its
/// [`placeholder_cat_name`](COCO::placeholder_cat_name); returns how many.
/// What indexing a [`COCO`] does to its categories.
pub(crate) fn name_unnamed(categories: &mut [Category]) -> usize {
    let mut unnamed = 0;
    for cat in categories {
        if cat.name.is_empty() {
            cat.name = COCO::placeholder_cat_name(cat.id);
            unnamed += 1;
        }
    }
    unnamed
}

/// [`COCO::check_results`] against a ground truth read through lookups:
/// `size_of` gives an image id's `(width, height)`, or `None` for an image
/// the ground truth lacks; `has_cats` says whether it has any category, and
/// `has_cat` whether it has one. A ground truth held as columns answers them
/// without its records, so results checked against either raise and warn
/// alike.
fn check_results_against<'a>(
    size_of: impl Fn(u64) -> Option<(u32, u32)> + Sync,
    has_cats: bool,
    has_cat: impl Fn(u64) -> bool + Sync,
    n: usize,
    census: bool,
    at: impl Fn(usize) -> ResultFields<'a> + Sync,
) -> crate::error::Result<Vec<String>> {
    // Results usually come image by image, so the image is looked up
    // again only when it changes: `memo` holds the last one.
    let check = |memo: &mut Option<(u64, Option<(u32, u32)>)>, i: usize| {
        let ann = at(i);
        let img = match *memo {
            Some((id, img)) if id == ann.image_id => img,
            _ => {
                let img = size_of(ann.image_id);
                *memo = Some((ann.image_id, img));
                img
            }
        };
        let firsts = [
            ann.score.is_some_and(f64::is_nan).then_some(i),
            img.is_none().then_some(i),
            (has_cats && !has_cat(ann.category_id)).then_some(i),
        ];
        let reading = match (census, ann.bbox, img) {
            (true, Some(b), Some((width, height))) => reads_as_corner_pair(b, width, height),
            _ => None,
        };
        (firsts, reading.map_or((0, 0), |r| (1, usize::from(r))))
    };
    let combine = |(a, (n, m)): Checked, (b, (n2, m2)): Checked| {
        let firsts = std::array::from_fn(|j| match (a[j], b[j]) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        });
        (firsts, (n + n2, m + m2))
    };
    let none: Checked = ([None; 3], (0, 0));
    let ([first_nan, first_img, first_cat], (n, m)) = if worth_parallel(n) {
        (0..n)
            .into_par_iter()
            .fork_safe()
            .fold(
                || (none, None),
                |(acc, mut memo), i| {
                    let checked = check(&mut memo, i);
                    (combine(acc, checked), memo)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(|| none, combine)
    } else {
        let mut memo = None;
        (0..n).fold(none, |acc, i| combine(acc, check(&mut memo, i)))
    };
    if let Some(i) = first_nan {
        let ann = at(i);
        return Err(nan_score_error("load_res(): ", i, ann.id, ann.image_id));
    }
    let mut warnings = Vec::new();
    if 2 * m > n {
        warnings.push(format!(
                "load_res() warning — {m} of {n} detection boxes run past their image \
                 when read as [x, y, width, height] and fit it when read as \
                 [x1, y1, x2, y2]. COCO boxes are [x, y, width, height]; corner-pair \
                 boxes evaluate to plausible but wrong numbers. If yours are corner \
                 pairs, convert them before evaluating: \
                 https://derekallman.github.io/hotcoco/getting-started/troubleshooting/#bbox-format-x1-y1-x2-y2-vs-x-y-w-h"
            ));
    }
    if let Some(i) = first_img {
        warnings.push(format!(
            "load_res() warning — found annotation with image_id {} not in the \
                 GT dataset. These DTs will never match. Check your results file matches the \
                 correct GT split.",
            at(i).image_id
        ));
    }
    if let Some(i) = first_cat {
        warnings.push(format!(
            "load_res() warning — found annotation with category_id {} not \
                 in the GT dataset. These DTs will never match.",
            at(i).category_id
        ));
    }
    Ok(warnings)
}

impl COCO {
    /// Load a COCO annotation JSON file and build indices.
    ///
    /// Non-fatal problems (non-finite floats normalized to `null`, duplicate
    /// annotation ids) are retained on the returned object — see
    /// [`load_warnings`](Self::load_warnings).
    pub fn new(annotation_file: &Path) -> crate::error::Result<Self> {
        let (dataset, non_finite) = crate::json::read_dataset(annotation_file)?;
        let mut coco = Self::from_dataset(dataset);
        let n_fixed = non_finite.rewritten;
        if n_fixed > 0 {
            coco.warn(format!(
                "normalized {n_fixed} non-finite float value(s) (NaN/Infinity) to null while loading {}",
                annotation_file.display()
            ));
        }
        Ok(coco)
    }

    /// Warnings collected while loading and indexing this dataset.
    ///
    /// The library records them and prints nothing: the Python bindings emit
    /// each one as a `DatasetWarning`, and `hotcoco-cli` prints them after a
    /// load. Empty for a clean load.
    pub fn load_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Record a non-fatal problem for [`load_warnings`](Self::load_warnings).
    pub(crate) fn warn(&mut self, msg: String) {
        self.warnings.push(msg);
    }

    /// Build a COCO object from an already-loaded Dataset.
    pub fn from_dataset(dataset: Dataset) -> Self {
        let mut coco = COCO {
            dataset,
            warnings: Vec::new(),
            anns: IdIndex::default(),
            imgs: FxHashMap::default(),
            cats: FxHashMap::default(),
            cat_to_imgs: FxHashMap::default(),
            index: AnnIndex::default(),
            per_image_capped: false,
        };
        coco.create_index();
        coco
    }

    /// Build a ground-truth dataset from columns, one entry per annotation,
    /// with no record built until the end: the Rust side of Python's
    /// `COCO.from_arrays`. The result equals [`from_dataset`](Self::from_dataset)
    /// over the same annotations, built one by one.
    ///
    /// Each annotation gets the id `ids[i]`, or `i + 1` without `ids`; the
    /// area `area[i]`, or its box's `w * h` without `area`; and `iscrowd[i]`,
    /// or false without `iscrowd`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a column whose length differs from `image_ids`', and
    /// for `segmentation` without `area`, because the box area would not
    /// match the mask.
    pub fn from_arrays(
        images: Vec<Image>,
        categories: Vec<Category>,
        columns: AnnotationColumns,
    ) -> crate::error::Result<COCO> {
        let AnnotationColumns {
            image_ids,
            category_ids,
            boxes,
            ids,
            area,
            iscrowd,
            segmentation,
        } = columns;
        let n = image_ids.len();
        let same_length = |name: &str, len: usize| {
            if len == n {
                Ok(())
            } else {
                Err(Error::InvalidInput(format!(
                    "from_arrays: {name} has {len} entries but image_ids has {n}"
                )))
            }
        };
        same_length("category_ids", category_ids.len())?;
        same_length("boxes", boxes.len())?;
        for (name, len) in [
            ("ids", ids.as_ref().map(Vec::len)),
            ("area", area.as_ref().map(Vec::len)),
            ("iscrowd", iscrowd.as_ref().map(Vec::len)),
            ("segmentation", segmentation.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = len {
                same_length(name, len)?;
            }
        }
        if segmentation.is_some() && area.is_none() {
            return Err(Error::InvalidInput(
                "from_arrays: area is required with segmentation, because the box \
                 area would not match the mask"
                    .into(),
            ));
        }
        let mut segmentation = segmentation.map(Vec::into_iter);
        let annotations = (0..n)
            .map(|i| Annotation {
                id: ids.as_ref().map_or(i as u64 + 1, |ids| ids[i]),
                image_id: image_ids[i],
                category_id: category_ids[i],
                bbox: Some(boxes[i]),
                area: Some(area.as_ref().map_or(boxes[i][2] * boxes[i][3], |a| a[i])),
                iscrowd: iscrowd.as_ref().is_some_and(|c| c[i]),
                segmentation: segmentation.as_mut().and_then(Iterator::next),
                ..Default::default()
            })
            .collect();
        Ok(COCO::from_dataset(Dataset {
            images,
            annotations,
            categories,
            ..Default::default()
        }))
    }

    /// This `COCO` over a replaced dataset, re-indexed, with the rest of its
    /// state kept: the per-image cap marker of
    /// [`cap_detections_per_image`](Self::cap_detections_per_image) and the
    /// warnings the loader recorded, with the warnings the new index raises
    /// that were not recorded before appended after them. The Python
    /// `dataset` setter and `createIndex()` build through this, so a results
    /// set that was capped stays capped and a warning is recorded once.
    #[must_use]
    pub fn reindexed(&self, dataset: Dataset) -> COCO {
        Self::reindexed_from(&self.warnings, self.per_image_capped, dataset)
    }

    /// [`reindexed`](Self::reindexed) from the state it keeps.
    fn reindexed_from(warnings: &[String], per_image_capped: bool, dataset: Dataset) -> COCO {
        let mut rebuilt = COCO::from_dataset(dataset);
        let fresh: Vec<String> = rebuilt
            .warnings
            .drain(..)
            .filter(|w| !warnings.contains(w))
            .collect();
        rebuilt.warnings = warnings.to_vec();
        rebuilt.warnings.extend(fresh);
        rebuilt.per_image_capped = per_image_capped;
        rebuilt
    }

    /// Where the annotation with `id` sits in `dataset.annotations`, or `None`.
    /// With duplicate ids, the last occurrence, as [`get_ann`](Self::get_ann).
    pub fn ann_position(&self, id: u64) -> Option<usize> {
        self.anns.position(id)
    }

    /// Rebuild the internal query indices from `dataset`.
    ///
    /// Call this after mutating [`dataset`](Self::dataset) directly (the
    /// pycocotools `createIndex()` idiom) — the indices are snapshots, not
    /// views, and every `get_*`/`load_*` method answers from them.
    ///
    /// Duplicate annotation ids are indexed the way pycocotools does —
    /// last-write-wins in the id lookup, while per-image lists keep every
    /// occurrence — and reported via [`load_warnings`](Self::load_warnings).
    pub fn create_index(&mut self) {
        let (anns, dups) = IdIndex::build(&self.dataset.annotations);
        self.anns = anns;
        if let Some(Duplicates { count, first }) = dups {
            // pycocotools parity: the id lookup keeps the last annotation with
            // a given id, while imgToAnns keeps every occurrence — both are
            // preserved here, and the condition is surfaced instead of silent.
            self.warn(format!(
                "{count} duplicate annotation id(s) found (first: {first}). Lookups by id \
                 see only the last occurrence; per-image annotation lists keep every \
                 occurrence, so duplicates are double-counted there (pycocotools behaves \
                 the same way). Deduplicate ids to make this dataset unambiguous."
            ));
        }
        self.index_annotations();

        self.imgs = FxHashMap::with_capacity_and_hasher(self.dataset.images.len(), FxBuildHasher);
        for (i, img) in self.dataset.images.iter().enumerate() {
            self.imgs.insert(img.id, i);
        }

        let unnamed = self.fill_placeholder_cat_names();
        if unnamed > 0 {
            self.warn(format!(
                "{unnamed} category record(s) without a name; using cat_<id> as the display name."
            ));
        }
        self.cats =
            FxHashMap::with_capacity_and_hasher(self.dataset.categories.len(), FxBuildHasher);
        for (i, cat) in self.dataset.categories.iter().enumerate() {
            self.cats.insert(cat.id, i);
        }
    }

    /// The groupings that key on an annotation's `image_id` and
    /// `category_id`: rebuilt by [`create_index`](Self::create_index) and by
    /// an [`update_anns`](Self::update_anns) that moves one.
    fn index_annotations(&mut self) {
        self.index = AnnIndex::build(&self.dataset.annotations);
        // One push per distinct (image, category) pair, so each image appears
        // once in a category's list.
        self.cat_to_imgs =
            FxHashMap::with_capacity_and_hasher(self.dataset.categories.len(), FxBuildHasher);
        for (img_id, cat_id) in self.index.pairs() {
            self.cat_to_imgs.entry(cat_id).or_default().push(img_id);
        }
    }

    /// Replace annotations by id, re-indexing only when a replacement moves
    /// one.
    ///
    /// The targeted counterpart to replacing the whole
    /// [`dataset`](Self::dataset): each annotation in `anns` overwrites the one
    /// that carries the same `id`. Ids do not move, so the id lookup survives
    /// untouched; the per-image and per-category groupings are rebuilt only if
    /// a replacement changes an `image_id` or a `category_id`, which is what
    /// they key on. Editing `area` across a whole dataset — the multi-IoU-type
    /// case — therefore costs one pass over `anns`, not one over the dataset.
    ///
    /// Every id is checked before anything is written: the ids that are not
    /// in the dataset come back as [`Error::UnknownAnnIds`] and the dataset is
    /// left untouched, so a partial update never happens.
    ///
    /// In a dataset with duplicate annotation ids, the id lookup holds the
    /// *last* occurrence (pycocotools parity — see
    /// [`create_index`](Self::create_index)), so that is the one replaced.
    pub fn update_anns(&mut self, anns: Vec<Annotation>) -> crate::error::Result<()> {
        let targets = self.ann_positions(anns.iter().map(|ann| ann.id))?;

        let mut moved = false;
        for (i, ann) in targets.into_iter().zip(anns) {
            let old = &self.dataset.annotations[i];
            moved |= old.image_id != ann.image_id || old.category_id != ann.category_id;
            self.dataset.annotations[i] = ann;
        }
        if moved {
            self.index_annotations();
        }
        Ok(())
    }

    /// Set the `area` of annotations by id, in place: `areas[i]` goes to the
    /// annotation with id `ids[i]`.
    ///
    /// [`update_anns`](Self::update_anns) for one field, without building a
    /// replacement annotation, and so without copying an annotation's
    /// segmentation to change one number. An area moves no annotation, so
    /// nothing is re-indexed. Every id is checked before anything is written,
    /// as in `update_anns`; the ids that are not in the dataset come back as
    /// [`Error::UnknownAnnIds`]. Errors when `ids` and `areas` differ in
    /// length.
    pub fn update_ann_areas(&mut self, ids: &[u64], areas: &[f64]) -> crate::error::Result<()> {
        if ids.len() != areas.len() {
            return Err(Error::InvalidInput(format!(
                "update_ann_areas: {} areas for {} ids",
                areas.len(),
                ids.len()
            )));
        }
        let targets = self.ann_positions(ids.iter().copied())?;
        for (i, &area) in targets.into_iter().zip(areas) {
            self.dataset.annotations[i].area = Some(area);
        }
        Ok(())
    }

    /// Every id in `ids` is an annotation of this dataset, or the ones that are
    /// not as [`Error::UnknownAnnIds`]: the check
    /// [`update_ann_areas`](Self::update_ann_areas) makes before it writes,
    /// for a caller that wants it before paying for a copy to write into.
    pub fn check_ann_ids(&self, ids: &[u64]) -> crate::error::Result<()> {
        self.ann_positions(ids.iter().copied()).map(drop)
    }

    /// The position of each id's annotation, or every id the dataset does not
    /// have as [`Error::UnknownAnnIds`]: the check an edit by id makes before
    /// it writes anything.
    fn ann_positions(&self, ids: impl Iterator<Item = u64>) -> crate::error::Result<Vec<usize>> {
        let mut targets = Vec::with_capacity(ids.size_hint().0);
        let mut missing = Vec::new();
        for id in ids {
            match self.anns.position(id) {
                Some(i) => targets.push(i),
                None => missing.push(id),
            }
        }
        if missing.is_empty() {
            Ok(targets)
        } else {
            Err(Error::UnknownAnnIds(missing))
        }
    }

    /// Get annotation IDs matching the given filters.
    ///
    /// All filter parameters are optional (pass empty slices / None to skip).
    /// Ids come back in pycocotools' order: dataset order, image by image in
    /// `img_ids` order when that is given. `area_rng` excludes its end points,
    /// as pycocotools' `getAnnIds` does; [`COCO::filter`] includes them, as
    /// evaluation does.
    pub fn get_ann_ids(
        &self,
        img_ids: &[u64],
        cat_ids: &[u64],
        area_rng: Option<[f64; 2]>,
        is_crowd: Option<bool>,
    ) -> Vec<u64> {
        let filter = |ann: &&Annotation| -> bool {
            if !cat_ids.is_empty() && !cat_ids.contains(&ann.category_id) {
                return false;
            }
            if let Some(rng) = area_rng {
                if !area_in_range(ann, rng, Bounds::Open) {
                    return false;
                }
            }
            if let Some(crowd) = is_crowd {
                if ann.iscrowd != crowd {
                    return false;
                }
            }
            true
        };

        if !img_ids.is_empty() {
            img_ids
                .iter()
                .flat_map(|&id| self.index.for_img(id))
                .filter_map(|&id| self.get_ann(id))
                .filter(filter)
                .map(|ann| ann.id)
                .collect()
        } else {
            self.dataset
                .annotations
                .iter()
                .filter(filter)
                .map(|ann| ann.id)
                .collect()
        }
    }

    /// Get category IDs matching the given filters.
    pub fn get_cat_ids(&self, cat_nms: &[&str], sup_nms: &[&str], cat_ids: &[u64]) -> Vec<u64> {
        let mut result: Vec<u64> = self
            .dataset
            .categories
            .iter()
            .filter(|cat| {
                if !cat_nms.is_empty() && !cat_nms.contains(&cat.name.as_str()) {
                    return false;
                }
                if !sup_nms.is_empty() {
                    match &cat.supercategory {
                        Some(sc) if sup_nms.contains(&sc.as_str()) => {}
                        _ => return false,
                    }
                }
                if !cat_ids.is_empty() && !cat_ids.contains(&cat.id) {
                    return false;
                }
                true
            })
            .map(|cat| cat.id)
            .collect();
        result.sort_unstable();
        result
    }

    /// Get image IDs matching the given filters.
    pub fn get_img_ids(&self, img_ids: &[u64], cat_ids: &[u64]) -> Vec<u64> {
        let mut ids: Vec<u64> = if !img_ids.is_empty() {
            img_ids.to_vec()
        } else {
            self.dataset.images.iter().map(|img| img.id).collect()
        };

        if !cat_ids.is_empty() {
            let mut valid: Vec<u64> = cat_ids
                .iter()
                .flat_map(|cid| self.cat_to_imgs.get(cid).map_or(&[][..], Vec::as_slice))
                .copied()
                .collect();
            valid.sort_unstable();
            valid.dedup();
            ids.retain(|id| valid.binary_search(id).is_ok());
        }

        ids.sort_unstable();
        ids
    }

    /// Load annotations by IDs.
    pub fn load_anns(&self, ids: &[u64]) -> Vec<&Annotation> {
        ids.iter().filter_map(|&id| self.get_ann(id)).collect()
    }

    /// Load categories by IDs.
    pub fn load_cats(&self, ids: &[u64]) -> Vec<&Category> {
        ids.iter()
            .filter_map(|id| self.cats.get(id).map(|&i| &self.dataset.categories[i]))
            .collect()
    }

    /// Load images by IDs.
    pub fn load_imgs(&self, ids: &[u64]) -> Vec<&Image> {
        ids.iter()
            .filter_map(|id| self.imgs.get(id).map(|&i| &self.dataset.images[i]))
            .collect()
    }

    /// Get a single annotation by ID.
    pub fn get_ann(&self, id: u64) -> Option<&Annotation> {
        self.anns.position(id).map(|i| &self.dataset.annotations[i])
    }

    /// Get a single image by ID.
    pub fn get_img(&self, id: u64) -> Option<&Image> {
        self.imgs.get(&id).map(|&i| &self.dataset.images[i])
    }

    /// Get a single category by ID.
    pub fn get_cat(&self, id: u64) -> Option<&Category> {
        self.cats.get(&id).map(|&i| &self.dataset.categories[i])
    }

    /// The display name for a category id, falling back to `cat_{id}`.
    ///
    /// The one owner of the unnamed-category fallback. Three surfaces invented
    /// their own and disagreed: the confusion matrix rendered `cat_7`, the
    /// model-comparison table rendered `7`, and the Python layer rendered its
    /// own third spelling — so the same missing category record produced three
    /// different labels depending on which report a user was reading. Anything
    /// that puts a category name in front of a user goes through here, the
    /// Python bindings included.
    ///
    /// `cat_{id}` rather than the bare id because a name column holding `7` next
    /// to `person` reads as a category *named* seven; the prefix says it is a
    /// stand-in.
    pub fn cat_name(&self, id: u64) -> String {
        self.get_cat(id)
            .map_or_else(|| Self::placeholder_cat_name(id), |c| c.name.clone())
    }

    /// Give every category loaded without a `name` its
    /// [`placeholder_cat_name`](Self::placeholder_cat_name); returns how many.
    ///
    /// Part of every index rebuild, so an indexed dataset never carries an
    /// empty name. Idempotent: zero on any rebuild after the first.
    fn fill_placeholder_cat_names(&mut self) -> usize {
        name_unnamed(&mut self.dataset.categories)
    }

    /// The stand-in name for a category that has none: `cat_{id}`.
    ///
    /// Used both for an id the dataset does not know and for a category
    /// record loaded without a `name` (pycocotools tolerates the omission, and
    /// TorchMetrics emits bare `{"id": i}` records). One owner, so the two
    /// cases read the same in a report.
    pub fn placeholder_cat_name(id: u64) -> String {
        crate::types::placeholder_cat_name(id)
    }

    /// Get annotation IDs for a specific (image, category) pair.
    ///
    /// One hash probe and a binary search — much faster than `get_ann_ids` with filtering.
    pub fn get_ann_ids_for_img_cat(&self, img_id: u64, cat_id: u64) -> &[u64] {
        self.index.for_img_cat(img_id, cat_id)
    }

    /// Get annotation IDs for a specific image.
    pub fn get_ann_ids_for_img(&self, img_id: u64) -> &[u64] {
        self.index.for_img(img_id)
    }

    /// Returns (img_id, cat_id) pairs that have at least one annotation:
    /// images in first-seen order, categories ascending within an image.
    pub fn nonempty_img_cat_pairs(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.index.pairs()
    }

    /// The ids by image and by (image, category).
    pub(crate) fn ann_index(&self) -> &AnnIndex {
        &self.index
    }

    /// Annotation id to position in `dataset.annotations`.
    pub(crate) fn id_index(&self) -> &IdIndex {
        &self.anns
    }

    /// Returns image IDs that have at least one annotation (any category), in
    /// first-seen order.
    pub fn nonempty_img_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.index.img_ids()
    }

    /// Load detection/result annotations into a new COCO object.
    ///
    /// The result file can be a JSON array of annotation dicts, or a JSON object
    /// with an `annotations` field. The result COCO object shares the images
    /// and categories from self.
    pub fn load_res(&self, res_file: &Path) -> crate::error::Result<COCO> {
        let context = "load_res(): ";
        // A box-only file as small rows, made records once, in place.
        let (anns, warning) = match crate::predictions::read_results_rows_file(res_file, context)? {
            (BoxResults::Rows(rows), warning) => (annotations_of_rows(rows), warning),
            (BoxResults::Records(anns), warning) => (anns, warning),
        };
        self.load_res_noted(anns, warning)
    }

    /// [`load_res_anns`](Self::load_res_anns) for a file's records, with the
    /// warning reading the file gave.
    fn load_res_noted(
        &self,
        anns: Vec<Annotation>,
        warning: Option<String>,
    ) -> crate::error::Result<COCO> {
        let mut res = self.load_res_anns(anns)?;
        res.warnings.extend(warning);
        Ok(res)
    }

    /// Detections from rows of `[image_id, x, y, w, h, score]` or
    /// `[image_id, x, y, w, h, score, category_id]`, back to back in `rows`:
    /// the array [`load_res_anns`](Self::load_res_anns) takes in Python, the
    /// pycocotools `loadNumpyAnnotations` convention. Six-column rows get
    /// category 1, as in pycocotools. Rows are converted in parallel past the
    /// shared fan-out threshold.
    ///
    /// # Errors
    ///
    /// An `image_id` or `category_id` that is NaN, infinite, negative, or not
    /// integral, naming the first such row: cast to an integer, NaN and
    /// negatives would saturate to 0, which is a real id in some datasets, and
    /// `1.5` would silently become id 1. pycocotools' `int()` raises on NaN.
    /// Also `ncols` other than 6 or 7, or `rows` that is not a whole number
    /// of rows.
    pub fn detections_from_rows(
        rows: &[f64],
        ncols: usize,
    ) -> crate::error::Result<Vec<Annotation>> {
        Self::check_detection_rows(rows, ncols)?;
        let parallel = worth_parallel(rows.len() / ncols);
        let detection = |row: &[f64]| Annotation {
            image_id: row[0] as u64,
            category_id: detection_category(row, ncols),
            bbox: Some([row[1], row[2], row[3], row[4]]),
            score: Some(row[5]),
            ..Default::default()
        };
        Ok(if parallel {
            rows.par_chunks_exact(ncols)
                .fork_safe()
                .map(detection)
                .collect()
        } else {
            rows.chunks_exact(ncols).map(detection).collect()
        })
    }

    /// [`detections_from_rows`](Self::detections_from_rows)' check of the
    /// rows' shape and ids, which [`DetectionColumns::check_rows`] runs too.
    fn check_detection_rows(rows: &[f64], ncols: usize) -> crate::error::Result<()> {
        if ncols != 6 && ncols != 7 {
            return Err(Error::InvalidInput(format!(
                "detections must have 6 or 7 columns \
                 [image_id, x, y, w, h, score[, category_id]], got {ncols}"
            )));
        }
        if rows.len() % ncols != 0 {
            return Err(Error::InvalidInput(format!(
                "detections: {} values is not a whole number of {ncols}-column rows",
                rows.len()
            )));
        }
        let n = rows.len() / ncols;
        let valid = |v: f64| crate::types::id_from_f64(v).is_some();
        // Ids are checked in a read of the rows first, so the records can be
        // written straight into the result: collecting a fallible map in
        // parallel would gather chunks and copy them all again.
        let first_bad = |(i, row): (usize, &[f64])| {
            if !valid(row[0]) {
                Some((i, "image_id", row[0]))
            } else if ncols == 7 && !valid(row[6]) {
                Some((i, "category_id", row[6]))
            } else {
                None
            }
        };
        let parallel = worth_parallel(n);
        // Ids are almost always fine: an unordered check of every row first,
        // and the ordered search for the first bad one only when there is one.
        if parallel
            && rows
                .par_chunks_exact(ncols)
                .fork_safe()
                .enumerate()
                .all(|row| first_bad(row).is_none())
        {
            return Ok(());
        }
        let bad = if parallel {
            rows.par_chunks_exact(ncols)
                .fork_safe()
                .enumerate()
                .find_map_first(first_bad)
        } else {
            rows.chunks_exact(ncols).enumerate().find_map(first_bad)
        };
        match bad {
            Some((row, column, value)) => Err(Error::InvalidInput(format!(
                "row {row} has {column} {value}; ids must be finite, non-negative integers"
            ))),
            None => Ok(()),
        }
    }

    /// Load detection results from an already-parsed list of annotations.
    ///
    /// This is the in-memory equivalent of [`load_res`](Self::load_res). It applies
    /// the same area, segmentation, and bbox fixups and returns a new `COCO` object
    /// sharing the images and categories from `self`.
    ///
    /// Prefer this over `load_res` when results are already in memory — it avoids
    /// a round-trip through the filesystem. The Python binding uses this internally
    /// when `load_res` is called with a list of dicts or a numpy array.
    pub fn load_res_anns(&self, mut anns: Vec<Annotation>) -> crate::error::Result<COCO> {
        // One kind for the whole file, from the first annotation, as pycocotools
        // does — then fill in whatever geometry that kind implies.
        let kind = anns.first().and_then(ResultKind::of);
        let census = kind == Some(ResultKind::Bbox);
        let warnings = self.check_results(anns.len(), census, |i| ResultFields::of(&anns[i]))?;

        // Per annotation and, for masks, an RLE decode each: the one expensive
        // step of loading results. A decode costs enough to fan out at any
        // batch size; the other kinds derive a few numbers per annotation, so
        // they fan out only past the shared threshold.
        let fill = |(i, ann): (usize, &mut Annotation)| {
            // Ids are 1-indexed and assigned unconditionally, as pycocotools does.
            ann.id = (i + 1) as u64;
            if let Some(kind) = kind {
                // Detection results are never crowd regions, whatever the input
                // file claimed.
                ann.iscrowd = false;
                match kind {
                    ResultKind::Bbox => Self::derive_from_bbox(ann),
                    ResultKind::Segm => self.derive_from_segmentation(ann),
                    ResultKind::Keypoints => Self::derive_from_keypoints(ann),
                    ResultKind::Obb => Self::derive_from_obb(ann),
                }
            }
        };
        if matches!(kind, Some(ResultKind::Segm)) || worth_parallel(anns.len()) {
            anns.par_iter_mut().fork_safe().enumerate().for_each(fill);
        } else {
            anns.iter_mut().enumerate().for_each(fill);
        }

        let dataset = Dataset {
            info: self.dataset.info.clone(),
            images: self.dataset.images.clone(),
            annotations: anns,
            categories: self.dataset.categories.clone(),
            licenses: self.dataset.licenses.clone(),
        };

        let mut res = COCO::from_dataset(dataset);
        for w in warnings {
            res.warn(w);
        }
        Ok(res)
    }

    /// What `load_res` checks of `n` results before keeping them, the `i`th
    /// read through `at`, and the warnings it keeps. Both
    /// [`load_res_anns`](Self::load_res_anns) and
    /// [`DetectionColumns::from_checked_rows`] check through this, so a results set
    /// loaded either way raises and warns alike.
    ///
    /// One read-only pass, probing the index maps this `COCO` already built
    /// (`self.imgs`/`self.cats`) rather than building a `HashSet` of GT ids per
    /// call. It fans out past the shared threshold; the first offender of each
    /// kind is the one reported either way.
    ///
    /// A NaN score is rejected rather than warned about: it corrupts the
    /// whole run, not one annotation. NaN has no place in a score order: a
    /// sort with `partial_cmp(..).unwrap_or(Equal)` is not transitive once
    /// it is present, and the bit keys `accumulate()` sorts on put it
    /// wherever its bits fall, so AP becomes a function of the sort
    /// implementation. (`healthcheck` reports the same condition as an
    /// error and points here.) An image_id or category_id not in the GT is
    /// a common mistake that makes the detections silently score low, so
    /// the first of each is a warning.
    /// With `census`, beside the first offenders, a census of boxes that read
    /// as corner pairs: a corner-pair box evaluates to plausible, wrong numbers
    /// with no other symptom, so the loader is the one place to catch it. One
    /// box past the edge is a dataset quirk; a majority is a format.
    fn check_results<'a>(
        &self,
        n: usize,
        census: bool,
        at: impl Fn(usize) -> ResultFields<'a> + Sync,
    ) -> crate::error::Result<Vec<String>> {
        let size_of = |image_id: u64| {
            let img = &self.dataset.images[*self.imgs.get(&image_id)?];
            Some((img.width, img.height))
        };
        let has_cat = |category_id: u64| self.cats.contains_key(&category_id);
        check_results_against(size_of, !self.cats.is_empty(), has_cat, n, census, at)
    }

    /// Fill in `area` on every annotation that has none, the way a ground
    /// truth's is derived: the mask's pixel count, then the rotated box's
    /// `w × h`, then the box's, then the extent of the labeled keypoints.
    /// Annotations with an `area` are left as they
    /// are, so a COCO file's authored areas survive; one with nothing to derive
    /// an area from stays without one.
    ///
    /// `area` places an annotation in an area range, and the matcher would read
    /// a missing one as 0, putting every such object in `small`; pycocotools
    /// raises `KeyError` instead. [`COCOeval`](crate::COCOeval) and
    /// [`StreamingEval`](crate::StreamingEval) fill their own copies of the
    /// datasets they evaluate, the ground truth by this rule and the detections
    /// by `load_res`'s, so targets that never carried the field
    /// (torchvision-style dicts) evaluate as if they had.
    pub fn fill_missing_areas(&mut self) {
        let derived = self.missing_areas(AreaRule::Instance);
        self.set_areas_at(derived);
    }

    /// The `area` each annotation without one would get by `rule`, as
    /// `(index, area)` pairs, computed without writing anything, so a caller
    /// holding a shared `COCO` copies it only when there is something to fill.
    /// Masks are drawn in parallel past the shared fan-out threshold.
    pub(crate) fn missing_areas(&self, rule: AreaRule) -> Vec<(usize, f64)> {
        let anns = &self.dataset.annotations;
        // Usually none: every evaluator runs this over both datasets.
        let missing: Vec<usize> = if worth_parallel(anns.len()) {
            anns.par_iter()
                .fork_safe()
                .positions(|ann| ann.area.is_none())
                .collect()
        } else {
            (0..anns.len())
                .filter(|&i| anns[i].area.is_none())
                .collect()
        };
        let derive = |&i: &usize| {
            let ann = &anns[i];
            let from_box = || ann.bbox.as_ref().map(box_area);
            let from_obb = || ann.obb.as_deref().map(|obb| obb[2] * obb[3]);
            // A mask of no pixels, such as `"segmentation": []` beside a box,
            // says nothing about the object's size.
            let from_mask = || {
                ann.segmentation
                    .as_ref()
                    .and_then(|_| self.mask_area(ann))
                    .filter(|&area| area > 0)
                    .map(|area| area as f64)
            };
            let from_keypoints =
                |labeled_only| Self::keypoint_extent(ann, labeled_only).map(|bb| bb[2] * bb[3]);
            let area = match rule {
                AreaRule::Instance => from_mask()
                    .or_else(from_obb)
                    .or_else(from_box)
                    .or_else(|| from_keypoints(true)),
                AreaRule::Result => from_box()
                    .or_else(from_mask)
                    .or_else(|| from_keypoints(false))
                    .or_else(from_obb),
            }?;
            Some((i, area))
        };
        if worth_parallel(missing.len()) {
            missing.par_iter().fork_safe().filter_map(derive).collect()
        } else {
            missing.iter().filter_map(derive).collect()
        }
    }

    /// Write the pairs [`missing_areas`](Self::missing_areas) returned.
    pub(crate) fn set_areas_at(&mut self, derived: Vec<(usize, f64)>) {
        for (i, area) in derived {
            self.dataset.annotations[i].area = Some(area);
        }
    }

    /// Area from the box, and a rectangular segmentation when none was given.
    fn derive_from_bbox(ann: &mut Annotation) {
        let Some(bbox) = ann.bbox else {
            return;
        };
        ann.area = Some(box_area(&bbox));
        if ann.segmentation.is_none() {
            ann.segmentation = Some(Segmentation::Rect(bbox));
        }
    }

    /// Area and box from the mask.
    ///
    /// Only `CompressedRle` is handled, matching pycocotools' `loadRes`: polygon
    /// and uncompressed-RLE results are not expected in a detection output file.
    /// Image lookups go through the GT `COCO` (`self`), since detection results
    /// share its images and therefore its dimensions.
    fn derive_from_segmentation(&self, ann: &mut Annotation) {
        // `ann_to_rle`'s gate: no mask for an image with no record.
        if self.raster_dims(ann).is_some() {
            derive_mask_result(ann);
        }
    }

    /// Area and box from the extent of the keypoints.
    ///
    /// An annotation with no keypoint values is left untouched (`area`/`bbox`
    /// stay `None`): folding an empty extent would produce a
    /// `[inf, inf, -inf, -inf]` bbox with infinite area that flows into
    /// evaluation unflagged. (pycocotools errors outright on an empty
    /// keypoints array here.)
    fn derive_from_keypoints(ann: &mut Annotation) {
        if let Some(bbox) = Self::keypoint_extent(ann, false) {
            ann.area = Some(bbox[2] * bbox[3]);
            ann.bbox = Some(bbox);
        }
    }

    /// The `[x, y, w, h]` extent of an annotation's keypoints, or of the
    /// labeled ones (visibility above 0) with `labeled_only`; `None` with no
    /// such point. A result's extent takes every point, as pycocotools'
    /// `loadRes` does; a ground truth's unlabeled points sit at `(0, 0)` and
    /// would stretch it to the image origin.
    fn keypoint_extent(ann: &Annotation, labeled_only: bool) -> Option<[f64; 4]> {
        let kpts = ann.keypoints.as_ref()?;
        // Keypoints are flat (x, y, visibility) triples; a trailing pair
        // without its visibility still counts as a point.
        let points = kpts
            .chunks(3)
            .filter(|p| p.len() >= 2)
            .filter(|p| !labeled_only || p.get(2).is_some_and(|&v| v > 0.0));
        let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
        let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut any = false;
        for p in points {
            (x0, x1) = (x0.min(p[0]), x1.max(p[0]));
            (y0, y1) = (y0.min(p[1]), y1.max(p[1]));
            any = true;
        }
        any.then_some([x0, y0, x1 - x0, y1 - y0])
    }

    /// Area from the rotated box, and its axis-aligned envelope as the bbox.
    fn derive_from_obb(ann: &mut Annotation) {
        let Some(obb) = ann.obb.as_deref() else {
            return;
        };
        ann.area = Some(obb[2] * obb[3]);
        ann.bbox = Some(crate::geometry::obb_to_aabb(obb));
    }

    /// Whether this annotation's mask is rasterized onto the image's canvas.
    ///
    /// Polygons, rectangles, and bbox-only records take their raster size from
    /// the image; either RLE form carries its own `size`.
    pub(crate) fn needs_image_dims(ann: &Annotation) -> bool {
        match &ann.segmentation {
            Some(
                Segmentation::Polygon(_) | Segmentation::PolygonText(_) | Segmentation::Rect(_),
            ) => true,
            Some(Segmentation::CompressedRle { .. } | Segmentation::UncompressedRle { .. }) => {
                false
            }
            None => ann.bbox.is_some(),
        }
    }

    /// Check that every annotation has a score, and that none is NaN.
    ///
    /// Scores order the detection ranking. [`load_res`](Self::load_res)
    /// refuses a NaN one, which makes that order undefined, so AP becomes a
    /// function of the sort. A results set built another way — a dataset dict
    /// assigned to a `COCO`, [`from_dataset`](Self::from_dataset) — skips the
    /// loader, so [`COCOeval::check_inputs`](crate::COCOeval::check_inputs)
    /// runs this on the detections first.
    ///
    /// A missing score is refused here and not by `load_res`, as pycocotools'
    /// `loadRes` takes one and its `evaluate()` fails on it: ranked as 0, a
    /// results set without scores evaluated to a plausible number.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` naming the first such annotation.
    pub fn check_scores(&self) -> crate::error::Result<()> {
        check_scores(&self.dataset.annotations)
    }

    /// Check that every mask an evaluation of `img_ids` and `cat_ids` would
    /// rasterize has a canvas to land on.
    ///
    /// `height` and `width` are optional on an image record — box evaluation
    /// never reads them — and default to 0. A polygon drawn onto a 0×0 canvas is
    /// an empty mask, so a segm evaluation over such a dataset reports AP 0 with
    /// nothing to say it went wrong; pycocotools raises `KeyError` instead. This
    /// is the check the segm entry points run first, so the failure is an error
    /// naming the images, not a plausible number.
    ///
    /// Only annotations on `img_ids` in `cat_ids` are checked — the ones the
    /// evaluation covers, as pycocotools rasterizes only what `_prepare` loads.
    /// `cat_ids = None` means every category, as when `use_cats` is off. An
    /// annotation outside that scope, including one on an image with no image
    /// record, is never rasterized and never an error.
    /// [`COCOeval::check_inputs`](crate::COCOeval::check_inputs) passes the
    /// evaluation's resolved ids.
    ///
    /// # Errors
    ///
    /// An error when an annotation in scope whose mask comes from
    /// the image size (a polygon, a rectangle, or a bbox-only record — see
    /// [`ann_to_rle`](Self::ann_to_rle)) belongs to an image without `height`
    /// and `width`, or an id in `img_ids` with no image record.
    pub fn check_mask_dims(
        &self,
        img_ids: &[u64],
        cat_ids: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        let imgs: rustc_hash::FxHashSet<u64> = img_ids.iter().copied().collect();
        let cats: Option<rustc_hash::FxHashSet<u64>> =
            cat_ids.map(|ids| ids.iter().copied().collect());
        let mut bad = std::collections::BTreeSet::new();
        for ann in &self.dataset.annotations {
            let in_scope = imgs.contains(&ann.image_id)
                && cats.as_ref().is_none_or(|c| c.contains(&ann.category_id));
            if !in_scope || !Self::needs_image_dims(ann) {
                continue;
            }
            if self.raster_dims(ann).is_none() {
                bad.insert(ann.image_id);
            }
        }
        mask_dims_result(&bad)
    }

    /// Keep each image's `max_det` highest-scoring annotations, across every
    /// category — lvis-api's per-image detection cap, as `LVISResults` applies it.
    ///
    /// lvis-api applies this once, when `LVISResults` loads the detections
    /// (`limit_dets_per_image`, lvis-api 0.5.3 `lvis/results.py`): each image's
    /// results are sorted by score and the top `max_dets` (300 by default)
    /// kept before `LVISEval` sees them, so detections on categories the
    /// federated rule later drops still spend the budget. `None` keeps every
    /// detection, lvis-api's `max_dets=-1`.
    ///
    /// The returned set is marked as capped, and LVIS evaluation takes a
    /// marked set as is — lvis-api's `LVISEval` likewise uses an
    /// `LVISResults` unchanged and caps only results it loads itself. An
    /// unmarked set, such as a plain [`load_res`](Self::load_res) result, gets
    /// the default 300 cap from [`COCOeval::new_lvis`](crate::COCOeval::new_lvis).
    /// So call this to evaluate under a different cap, or none.
    ///
    /// Ties keep dataset order — results-file order for a set loaded by
    /// [`load_res`](Self::load_res) — as Python's stable `sorted` does in
    /// lvis-api. A missing score sorts as 0.
    ///
    /// Takes `self` so that the common case, where no image holds more than
    /// `max_det` annotations, copies nothing; otherwise the result is a new,
    /// re-indexed `COCO` with the same images and categories.
    #[must_use]
    pub fn cap_detections_per_image(self, max_det: Option<usize>) -> COCO {
        let mut capped = match max_det.and_then(|n| self.capped_copy(n)) {
            Some(capped) => capped,
            None => self,
        };
        capped.per_image_capped = true;
        capped
    }

    /// [`cap_detections_per_image`](Self::cap_detections_per_image) for a set
    /// held behind an `Arc` that others share — the Python binding's case,
    /// where taking `self` by value would mean copying first.
    ///
    /// Returns `self` itself, not a copy, when the cap drops nothing and the
    /// capped mark would change nothing: no image holds more than `max_det`
    /// annotations nor more than LVIS's own 300, so LVIS evaluation's default
    /// cap is a no-op on it too. Otherwise a capped copy, or a marked one when
    /// the set must be shielded from that default cap (`None`, or a `max_det`
    /// above 300, on a set with an image over 300).
    #[must_use]
    pub fn cap_detections_per_image_shared(
        self: std::sync::Arc<Self>,
        max_det: Option<usize>,
    ) -> std::sync::Arc<COCO> {
        if let Some(mut capped) = max_det.and_then(|n| self.capped_copy(n)) {
            capped.per_image_capped = true;
            return std::sync::Arc::new(capped);
        }
        if self.per_image_capped || self.images_over(LVIS_MAX_DETS_PER_IMAGE).is_empty() {
            return self;
        }
        let mut marked = std::sync::Arc::unwrap_or_clone(self);
        marked.per_image_capped = true;
        std::sync::Arc::new(marked)
    }

    /// Whether [`cap_detections_per_image`](Self::cap_detections_per_image)
    /// produced this set, so LVIS evaluation must not cap it again.
    pub fn is_per_image_capped(&self) -> bool {
        self.per_image_capped
    }

    /// The images holding more than `max_det` annotations, with their counts.
    /// Counted from the annotations, not the index: `dataset` is public, and a
    /// caller that trimmed it without `create_index` must still get a cap that
    /// agrees with what it holds.
    fn images_over(&self, max_det: usize) -> FxHashMap<u64, usize> {
        let mut per_img: FxHashMap<u64, usize> = FxHashMap::default();
        for ann in &self.dataset.annotations {
            *per_img.entry(ann.image_id).or_default() += 1;
        }
        per_img.retain(|_, &mut n| n > max_det);
        per_img
    }

    /// The per-image cap's working half: `None` when no image holds more than
    /// `max_det` annotations, so a caller holding only a reference copies
    /// nothing in the common case. The copy is not marked as capped.
    pub(crate) fn capped_copy(&self, max_det: usize) -> Option<COCO> {
        let per_img = self.images_over(max_det);
        if per_img.is_empty() {
            return None;
        }
        let anns = &self.dataset.annotations;

        // (score, position) for each over-cap image's annotations, in dataset
        // order, so the stable sort below breaks ties by position.
        let mut over: FxHashMap<u64, Vec<(f64, usize)>> =
            per_img.into_keys().map(|id| (id, Vec::new())).collect();
        for (pos, ann) in anns.iter().enumerate() {
            if let Some(dets) = over.get_mut(&ann.image_id) {
                dets.push((ann.score.unwrap_or(0.0), pos));
            }
        }
        let mut keep = vec![true; anns.len()];
        for dets in over.values_mut() {
            dets.sort_by_key(|&(score, _)| descending_score_key(score));
            for &(_, pos) in &dets[max_det..] {
                keep[pos] = false;
            }
        }
        Some(COCO::from_dataset(Dataset {
            info: self.dataset.info.clone(),
            images: self.dataset.images.clone(),
            annotations: anns
                .iter()
                .zip(&keep)
                .filter(|&(_, &k)| k)
                .map(|(ann, _)| ann.clone())
                .collect(),
            categories: self.dataset.categories.clone(),
            licenses: self.dataset.licenses.clone(),
        }))
    }

    /// Convert an annotation's segmentation to RLE.
    ///
    /// `None` when the annotation's image is unknown, its RLE counts overrun the
    /// mask, or its mask would be rasterized from an image with no `height` and
    /// `width` — a 0×0 canvas holds no mask, and [`check_mask_dims`](Self::check_mask_dims)
    /// is how a caller turns that into an error up front.
    pub fn ann_to_rle(&self, ann: &Annotation) -> Option<Rle> {
        let img = self.get_img(ann.image_id)?;
        mask_on_canvas(ann, img.height, img.width)?.into_rle()
    }

    /// [`ann_to_rle`](Self::ann_to_rle) without decoding an RLE: it is lent as
    /// the annotation holds it, so one that does not decode is not `None`
    /// here but is found when it is read.
    pub(crate) fn ann_mask<'a>(&self, ann: &'a Annotation) -> Option<MaskView<'a>> {
        let img = self.get_img(ann.image_id)?;
        mask_on_canvas(ann, img.height, img.width)
    }

    /// The `(height, width)` [`ann_to_rle`](Self::ann_to_rle) rasterizes
    /// `ann` at, or `None` when it returns `None` before looking at the mask:
    /// the image is unknown, or the mask is drawn on the image's canvas and
    /// the image has no size. [`check_mask_dims`](Self::check_mask_dims)
    /// reports the second case up front.
    fn raster_dims(&self, ann: &Annotation) -> Option<(u32, u32)> {
        let img = self.get_img(ann.image_id)?;
        if (img.height == 0 || img.width == 0) && Self::needs_image_dims(ann) {
            return None;
        }
        Some((img.height, img.width))
    }

    /// The pixel count of `ann`'s mask:
    /// `ann_to_rle(ann).map(|rle| mask::area(&rle))`, with an RLE summed
    /// where it is — a compressed one straight off its `counts` string, a run
    /// list without the copy `ann_to_rle` makes of it.
    ///
    /// An RLE gets `ann_to_rle`'s gate and validation: [`RleRef::area`]
    /// rejects exactly what [`RleRef::to_rle`] does, so a malformed RLE is
    /// `None` here too.
    ///
    /// [`RleRef::area`]: mask::RleRef::area
    /// [`RleRef::to_rle`]: mask::RleRef::to_rle
    fn mask_area(&self, ann: &Annotation) -> Option<u64> {
        match ann.segmentation.as_ref().and_then(Segmentation::rle_ref) {
            // `ann_to_rle`'s gate: no mask for an image with no record.
            Some(rle) => {
                self.raster_dims(ann)?;
                rle.area().ok()
            }
            None => self.ann_to_rle(ann).map(|rle| mask::area(&rle)),
        }
    }

    /// Convert an annotation to a binary mask.
    pub fn ann_to_mask(&self, ann: &Annotation) -> Option<Vec<u8>> {
        self.ann_to_rle(ann).map(|rle| mask::decode(&rle))
    }

    /// Filter the dataset, returning a new `Dataset` with matching images, annotations, and categories.
    ///
    /// Annotations are kept when they match **all** provided criteria. If `drop_empty_images` is
    /// `true`, images with no matching annotations are removed; otherwise all images are kept
    /// (intersected with `img_ids` if provided).
    pub fn filter(
        &self,
        cat_ids: Option<&[u64]>,
        img_ids: Option<&[u64]>,
        area_rng: Option<[f64; 2]>,
        drop_empty_images: bool,
    ) -> Dataset {
        let cat_set: Option<std::collections::HashSet<u64>> =
            cat_ids.map(|ids| ids.iter().copied().collect());
        let img_set: Option<std::collections::HashSet<u64>> =
            img_ids.map(|ids| ids.iter().copied().collect());

        let filtered_anns: Vec<Annotation> = self
            .dataset
            .annotations
            .iter()
            .filter(|ann| {
                if let Some(ref cids) = cat_set {
                    if !cids.contains(&ann.category_id) {
                        return false;
                    }
                }
                if let Some(ref iids) = img_set {
                    if !iids.contains(&ann.image_id) {
                        return false;
                    }
                }
                if let Some(rng) = area_rng {
                    if !area_in_range(ann, rng, Bounds::Closed) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        let img_ids_with_anns: std::collections::HashSet<u64> =
            filtered_anns.iter().map(|a| a.image_id).collect();

        let filtered_images: Vec<Image> = self
            .dataset
            .images
            .iter()
            .filter(|img| {
                if drop_empty_images {
                    img_ids_with_anns.contains(&img.id)
                } else if let Some(ref iids) = img_set {
                    iids.contains(&img.id)
                } else {
                    true
                }
            })
            .cloned()
            .collect();

        let cat_ids_used: std::collections::HashSet<u64> =
            filtered_anns.iter().map(|a| a.category_id).collect();
        let filtered_cats: Vec<Category> = self
            .dataset
            .categories
            .iter()
            .filter(|cat| cat_ids_used.contains(&cat.id))
            .cloned()
            .collect();

        Dataset {
            info: self.dataset.info.clone(),
            images: filtered_images,
            annotations: filtered_anns,
            categories: filtered_cats,
            licenses: self.dataset.licenses.clone(),
        }
    }

    /// Merge multiple datasets into one.
    ///
    /// All datasets must share the same category taxonomy (same names + supercategories).
    /// Image and annotation IDs are remapped to ensure global uniqueness.
    pub fn merge(datasets: &[&Dataset]) -> crate::error::Result<Dataset> {
        let offset = OffsetIds {
            images: true,
            annotations: true,
        };
        Self::merge_with(datasets, offset)
    }

    /// [`merge`](Self::merge), offsetting only the ids `offset` names and
    /// keeping the others. The caller has checked that a kind of id it keeps
    /// does not collide.
    pub(crate) fn merge_with(
        datasets: &[&Dataset],
        offset: OffsetIds,
    ) -> crate::error::Result<Dataset> {
        if datasets.is_empty() {
            return Ok(Dataset {
                info: None,
                images: vec![],
                annotations: vec![],
                categories: vec![],
                licenses: vec![],
            });
        }

        let canonical_cats = &datasets[0].categories;
        let cat_remaps = datasets
            .iter()
            .map(|ds| category_remap(canonical_cats, &ds.categories))
            .collect::<crate::error::Result<Vec<_>>>()?;

        let mut all_images: Vec<Image> = Vec::new();
        let mut all_anns: Vec<Annotation> = Vec::new();
        let mut current_max_img_id: u64 = 0;
        let mut current_max_ann_id: u64 = 0;

        // All id arithmetic is checked: ids come from untrusted JSON, and a
        // wrapped offset in release would produce silent id collisions in the
        // merged dataset.
        let id_overflow = |what: &str, id: u64, offset: u64| {
            Error::InvalidInput(format!(
                "Cannot merge: {what} id {id} + offset {offset} overflows u64. \
                 Renumber the input ids to something smaller first."
            ))
        };
        for (i, ds) in datasets.iter().enumerate() {
            let img_offset = if offset.images { current_max_img_id } else { 0 };
            let ann_offset = if offset.annotations {
                current_max_ann_id
            } else {
                0
            };
            let cat_remap = &cat_remaps[i];

            let mut max_img_id = 0u64;
            for img in &ds.images {
                let mut new_img = img.clone();
                new_img.id = img
                    .id
                    .checked_add(img_offset)
                    .ok_or_else(|| id_overflow("image", img.id, img_offset))?;
                let lists = [
                    &mut new_img.neg_category_ids,
                    &mut new_img.not_exhaustive_category_ids,
                ];
                for id in lists.into_iter().flatten() {
                    *id = *cat_remap.get(id).unwrap_or(id);
                }
                all_images.push(new_img);
                max_img_id = max_img_id.max(img.id);
            }

            let mut max_ann_id = 0u64;
            for ann in &ds.annotations {
                let mut new_ann = ann.clone();
                new_ann.id = ann
                    .id
                    .checked_add(ann_offset)
                    .ok_or_else(|| id_overflow("annotation", ann.id, ann_offset))?;
                new_ann.image_id = ann
                    .image_id
                    .checked_add(img_offset)
                    .ok_or_else(|| id_overflow("annotation image", ann.image_id, img_offset))?;
                new_ann.category_id = *cat_remap.get(&ann.category_id).unwrap_or(&ann.category_id);
                all_anns.push(new_ann);
                max_ann_id = max_ann_id.max(ann.id);
            }

            current_max_img_id = max_img_id
                .checked_add(img_offset)
                .ok_or_else(|| id_overflow("image", max_img_id, img_offset))?;
            current_max_ann_id = max_ann_id
                .checked_add(ann_offset)
                .ok_or_else(|| id_overflow("annotation", max_ann_id, ann_offset))?;
        }

        Ok(Dataset {
            info: datasets[0].info.clone(),
            images: all_images,
            annotations: all_anns,
            categories: canonical_cats.clone(),
            licenses: datasets[0].licenses.clone(),
        })
    }

    /// Create a dataset subset containing only the given image IDs and their annotations.
    fn subset_by_img_ids(&self, ids: &[u64]) -> Dataset {
        let id_set: std::collections::HashSet<u64> = ids.iter().copied().collect();
        let images: Vec<Image> = self
            .dataset
            .images
            .iter()
            .filter(|img| id_set.contains(&img.id))
            .cloned()
            .collect();
        let annotations: Vec<Annotation> = self
            .dataset
            .annotations
            .iter()
            .filter(|ann| id_set.contains(&ann.image_id))
            .cloned()
            .collect();
        Dataset {
            info: self.dataset.info.clone(),
            images,
            annotations,
            categories: self.dataset.categories.clone(),
            licenses: self.dataset.licenses.clone(),
        }
    }

    /// Split the dataset into train/val (and optionally test) subsets.
    ///
    /// Images are shuffled deterministically using `seed`, then partitioned.
    /// All splits share the full category list.
    ///
    /// # Errors
    ///
    /// A fraction outside `[0, 1]` (NaN included), or `val_frac + test_frac`
    /// over 1. Neither is clamped: clamping makes `val_frac = -1` an empty
    /// validation set and `0.9 + 0.9` a test set of a tenth.
    pub fn split(
        &self,
        val_frac: f64,
        test_frac: Option<f64>,
        seed: u64,
    ) -> crate::error::Result<(Dataset, Dataset, Option<Dataset>)> {
        let img_ids: Vec<u64> = self.dataset.images.iter().map(|img| img.id).collect();
        let parts = split_image_ids(img_ids, val_frac, test_frac, seed)?;
        let train = self.subset_by_img_ids(&parts.train);
        let val = self.subset_by_img_ids(&parts.val);
        let test = parts.test.map(|ids| self.subset_by_img_ids(&ids));

        Ok((train, val, test))
    }

    /// Sample a random subset of images (with their annotations).
    ///
    /// Provide either `n` (exact count) or `frac` (fraction of images).
    /// The sample is deterministic given the same `seed`.
    ///
    /// # Errors
    ///
    /// A `frac` outside `[0, 1]`, NaN included.
    pub fn sample(
        &self,
        n: Option<usize>,
        frac: Option<f64>,
        seed: u64,
    ) -> crate::error::Result<Dataset> {
        let img_ids: Vec<u64> = self.dataset.images.iter().map(|img| img.id).collect();
        Ok(self.subset_by_img_ids(&sample_image_ids(img_ids, n, frac, seed)?))
    }

    /// Run a health check on this dataset.
    pub fn healthcheck(&self) -> crate::quality::HealthReport {
        crate::quality::healthcheck(&self.dataset)
    }

    /// Run a health check including GT/DT compatibility.
    pub fn healthcheck_compatibility(&self, dt: &COCO) -> crate::quality::HealthReport {
        crate::quality::healthcheck_compatibility(&self.dataset, &dt.dataset)
    }
}

/// What `load_res` derives of a mask result on an image the ground truth
/// has: from a compressed RLE, the area, and the box unless one is given,
/// as pycocotools does. Anything else is left as it is. The one rule, for
/// results held as records or as columns.
/// The records the full reader would have read for `rows`.
fn annotations_of_rows(rows: Vec<crate::json::BoxRow>) -> Vec<Annotation> {
    if worth_parallel(rows.len()) {
        rows.into_par_iter()
            .fork_safe()
            .map(crate::json::BoxRow::into_annotation)
            .collect()
    } else {
        rows.into_iter()
            .map(crate::json::BoxRow::into_annotation)
            .collect()
    }
}

pub(crate) fn derive_mask_result(ann: &mut Annotation) {
    let Some(rle @ mask::RleRef::Compressed { .. }) =
        ann.segmentation.as_ref().and_then(Segmentation::rle_ref)
    else {
        return;
    };
    // A given box is kept, as pycocotools keeps it; only the area comes
    // from the mask.
    if ann.bbox.is_some() {
        if let Ok(area) = rle.area() {
            ann.area = Some(area as f64);
        }
    } else if let Ok((area, bbox)) = rle.area_and_bbox() {
        ann.area = Some(area as f64);
        ann.bbox = Some(bbox);
    }
}

/// [`COCO::ann_mask`] for `ann` on an image of `h × w`: `None` when its mask
/// is drawn on the image's canvas and the image has no size, and when it has
/// neither a segmentation nor a box. The one rule, for a ground truth held as
/// records or as columns.
pub(crate) fn mask_on_canvas(ann: &Annotation, h: u32, w: u32) -> Option<MaskView<'_>> {
    if (h == 0 || w == 0) && COCO::needs_image_dims(ann) {
        return None;
    }
    match (&ann.segmentation, &ann.bbox) {
        // An RLE in either spelling is validated where it is read: a string
        // that does not decode, or runs past `h * w`, is no mask.
        (Some(seg), _) => match seg.rle_ref() {
            Some(rle) => Some(MaskView::Held(rle)),
            None => seg.to_rle(h, w).ok().map(MaskView::Drawn),
        },
        // A box-only annotation's mask is its box.
        (None, Some(bbox)) => mask::fr_bbox(bbox, h, w).ok().map(MaskView::Drawn),
        (None, None) => None,
    }
}

/// What [`COCO::check_mask_dims`] says of the images in `bad`: nothing when
/// there is none, and otherwise the error naming them. Its wording has this
/// one owner, for a ground truth held either way.
pub(crate) fn mask_dims_result(bad: &std::collections::BTreeSet<u64>) -> crate::error::Result<()> {
    if bad.is_empty() {
        return Ok(());
    }
    let shown: Vec<String> = bad.iter().take(10).map(u64::to_string).collect();
    let more = if bad.len() > 10 {
        format!(", and {} more", bad.len() - 10)
    } else {
        String::new()
    };
    Err(Error::InvalidInput(format!(
        "segmentation evaluation needs `height` and `width` on every image whose \
         annotations are polygons or boxes; {} image(s) lack them (ids {}{more}). \
         Add the fields to the image records, or pass masks as RLE, which carries \
         its own size.",
        bad.len(),
        shown.join(", "),
    )))
}

/// What a box, keypoint, or mask evaluation reads of a ground truth, with no
/// record in it: the table and index its records would get, and the facts
/// about its images and categories that pairing predictions with it and the
/// LVIS protocol read. Each row's keypoints and mask stay with the source,
/// which lends them ([`GroundTruthColumns::keypoints`],
/// [`GroundTruthColumns::mask_view`]).
pub(crate) struct GtView {
    /// Each annotation's area, flags, and box, in array order. An annotation
    /// without an area has the one an evaluator's fill gives its record.
    pub(crate) table: crate::table::GroundTruthTable,
    /// The id lookup [`COCO::create_index`] builds over the records.
    pub(crate) ids: IdIndex,
    /// The grouping it builds, from the same keys by the same code.
    pub(crate) index: AnnIndex,
    /// Every image's id, in list order.
    pub(crate) image_ids: Vec<u64>,
    /// Image id to `(width, height)`. The last image with an id is the one
    /// kept, as in [`COCO`]'s lookup.
    image_sizes: FxHashMap<u64, (u32, u32)>,
    /// The categories as an indexed [`COCO`] holds them: an unnamed one has
    /// its placeholder name.
    pub(crate) categories: Vec<Category>,
    category_ids: rustc_hash::FxHashSet<u64>,
    /// The categories the annotations are in, ascending, each once.
    pub(crate) labels: Vec<u64>,
    /// Whether any annotation has a box.
    pub(crate) has_boxes: bool,
    /// Whether any annotation has keypoints.
    pub(crate) has_keypoints: bool,
    /// Whether any annotation's record has a segmentation.
    pub(crate) has_masks: bool,
    /// `(image id, neg_category_ids, not_exhaustive_category_ids)` in list
    /// order, for each image with an entry in either list: what the LVIS
    /// protocol reads of an image.
    pub(crate) lists: Vec<(u64, Vec<u64>, Vec<u64>)>,
}

impl GtView {
    pub(crate) fn new(
        table: crate::table::GroundTruthTable,
        ids: IdIndex,
        index: AnnIndex,
        images: impl Iterator<Item = (u64, (u32, u32))>,
        categories: Vec<Category>,
        mut labels: Vec<u64>,
        has_boxes: bool,
    ) -> Self {
        let mut image_ids = Vec::with_capacity(images.size_hint().0);
        let mut image_sizes =
            FxHashMap::with_capacity_and_hasher(images.size_hint().0, FxBuildHasher);
        for (id, size) in images {
            image_ids.push(id);
            image_sizes.insert(id, size);
        }
        labels.sort_unstable();
        labels.dedup();
        GtView {
            table,
            ids,
            index,
            image_ids,
            image_sizes,
            category_ids: categories.iter().map(|c| c.id).collect(),
            categories,
            labels,
            has_boxes,
            has_keypoints: false,
            has_masks: false,
            lists: Vec::new(),
        }
    }

    /// How many annotations.
    pub(crate) fn len(&self) -> usize {
        self.table.len()
    }
}

/// A ground truth that is not held as records, for
/// [`GroundTruthColumns`] to read both ways.
///
/// Unwind safety is a supertrait so that an evaluator holding one keeps the
/// auto traits it has always had: a `dyn` source would otherwise lose them
/// for [`COCOeval`](crate::COCOeval), which is a semver break.
pub(crate) trait GroundTruthSource:
    Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe
{
    /// The ground truth as an indexed [`COCO`].
    fn to_coco(&self) -> COCO;
    /// What an evaluation reads of [`to_coco`](Self::to_coco) and no more:
    /// the same annotations in the same order with the same ids, each with
    /// the area an evaluator's fill gives its record, and with its
    /// segmentation only when `masks`.
    fn evaluated_coco(&self, masks: bool) -> COCO;
    /// What a box, keypoint, or mask evaluation reads of it; the same
    /// annotations in the same order as [`to_coco`](Self::to_coco)'s, with
    /// the same ids.
    fn view(&self) -> GtView;
    /// The keypoints of the annotation at `row` of [`view`](Self::view), as
    /// its record holds them; empty for one without.
    fn keypoints(&self, row: usize) -> &[f64];
    /// What [`COCO::ann_to_rle`] gives for the record of the annotation at
    /// `row` of [`view`](Self::view): borrowed when the source holds that
    /// RLE, rasterized otherwise.
    fn mask_view(&self, row: usize) -> Option<MaskView<'_>>;
    /// What [`COCO::check_mask_dims`] says of [`to_coco`](Self::to_coco).
    fn check_mask_dims(&self, img_ids: &[u64], cat_ids: Option<&[u64]>)
    -> crate::error::Result<()>;
    /// Whether the annotations have labels. Without them every one has the
    /// category 0, which is no class.
    fn has_labels(&self) -> bool;
    /// The texts of the ids that are text: everything else here has their
    /// numbers.
    fn id_names(&self) -> &crate::id_names::IdNames;
    /// The classes, with the hierarchy they sit in, which records of the
    /// categories hold one level of.
    fn classes(&self) -> &crate::data::Classes;
    /// What [`off_size_note`] says of the annotations whose mask, an RLE
    /// with a size of its own, is not the size of its image; `None` when
    /// there is none.
    fn mask_size_note(&self) -> Option<String>;
}

/// The error for objects without labels, whose owner `who` names, such as
/// "the predictions have".
pub(crate) fn no_labels(who: &str) -> Error {
    Error::InvalidInput(format!(
        "{who} no labels: a detection evaluator compares each class with itself"
    ))
}

/// The warning about ground-truth masks that are not the size of their
/// image, from each one's `(row, image id, mask size, image size)`, sizes as
/// `(height, width)`: how many there are, and the first. `None` for none.
/// Its wording has this one owner, for a ground truth held either way.
pub(crate) fn off_size_note(
    mut off: impl Iterator<Item = (usize, u64, (u32, u32), (u32, u32))>,
) -> Option<String> {
    let (row, image_id, given, image) = off.next()?;
    Some(format!(
        "{} ground-truth mask(s) are not the size of their image (first: annotation {row}, \
         {} by {} on image {image_id}, which is {} by {}). A mask of another size than a \
         prediction's has no IoU with it, so these annotations can only be missed.",
        1 + off.count(),
        given.0,
        given.1,
        image.0,
        image.1
    ))
}

/// A ground truth held as columns, as an evaluator reads it: the mirror of
/// [`DetectionColumns`].
///
/// A box, keypoint, or mask evaluation under the COCO or LVIS protocol reads
/// a table and an index and no record, so it is given those, built from the
/// columns on first use; keypoints and masks are lent by the source, not
/// copied. Anything that reads a record (an oriented box, the Open Images
/// protocol) asks for the ground truth as an indexed [`COCO`], which is
/// built on the first call. Each is kept, so a second evaluation of the same ground truth builds
/// none.
///
/// Made by [`data::Dataset::ground_truth`](crate::data::Dataset::ground_truth).
/// Plumbing between this crate and its Python bindings, not an API to build
/// on: its shape follows what the evaluator reads.
#[doc(hidden)]
pub struct GroundTruthColumns {
    source: Box<dyn GroundTruthSource>,
    view: OnceLock<GtView>,
    coco: OnceLock<Arc<COCO>>,
    /// [`GroundTruthSource::evaluated_coco`], without masks and with.
    evaluated: [OnceLock<Arc<COCO>>; 2],
    results_base: OnceLock<Arc<COCO>>,
    /// Each annotation's mask once a second run has drawn it, one slot a
    /// row: see [`mask_view`](Self::mask_view).
    drawn: OnceLock<Vec<DrawnSlot>>,
}

/// One annotation's slot in [`GroundTruthColumns`]' kept masks: whether a
/// run has drawn its mask, and the mask once kept.
#[derive(Debug, Default)]
struct DrawnSlot {
    seen: std::sync::atomic::AtomicBool,
    kept: OnceLock<Drawn>,
}

/// The masks a run drew are tens of thousands of strings, freed off the
/// caller's thread as a large [`COCO`]'s annotations are.
impl Drop for GroundTruthColumns {
    fn drop(&mut self) {
        if let Some(drawn) = self.drawn.take() {
            crate::primitives::sim::drop_in_background(drawn);
        }
    }
}

/// A ground-truth mask as [`GroundTruthColumns`] keeps it once drawn: the
/// compressed string of its runs, which holds them in a fraction of their
/// size and decodes far faster than polygons draw, or that there is none.
#[derive(Debug)]
enum Drawn {
    Mask { h: u32, w: u32, counts: Box<str> },
    None,
}

impl GroundTruthColumns {
    /// Whether the annotations have labels.
    pub(crate) fn has_labels(&self) -> bool {
        self.source.has_labels()
    }

    /// The texts of the ids that are text.
    pub(crate) fn id_names(&self) -> &crate::id_names::IdNames {
        self.source.id_names()
    }

    /// The classes, with the hierarchy they sit in.
    pub(crate) fn classes(&self) -> &crate::data::Classes {
        self.source.classes()
    }

    pub(crate) fn new(source: Box<dyn GroundTruthSource>) -> Self {
        GroundTruthColumns {
            source,
            view: OnceLock::new(),
            coco: OnceLock::new(),
            evaluated: [OnceLock::new(), OnceLock::new()],
            results_base: OnceLock::new(),
            drawn: OnceLock::new(),
        }
    }

    /// What `load_res` reads of a ground truth, as a [`COCO`] with no
    /// annotations: each image's id and size and the categories, from
    /// [`view`](Self::view). Results loaded against it are checked, filled,
    /// and numbered as against [`coco`](Self::coco), and carry these images
    /// in place of its image records. Built on the first call.
    fn results_base(&self) -> &Arc<COCO> {
        self.results_base.get_or_init(|| {
            let view = self.view();
            let images = (view.image_ids.iter())
                .map(|&id| {
                    let (width, height) = view.image_sizes.get(&id).copied().unwrap_or((0, 0));
                    Image {
                        id,
                        height,
                        width,
                        ..Default::default()
                    }
                })
                .collect();
            Arc::new(COCO::from_dataset(Dataset {
                images,
                categories: view.categories.clone(),
                ..Default::default()
            }))
        })
    }

    /// The records an evaluation of `iou_type` reads: [`coco`](Self::coco)'s
    /// annotations under the same ids, their areas filled, without what no
    /// evaluation reads, and without their segmentations unless the run is a
    /// mask run. A record costs less to build and to free without its
    /// polygons, and a keypoint or box run never reads them. Built on the
    /// first call for each of the two, and kept.
    pub(crate) fn evaluated_coco(&self, iou_type: crate::params::IouType) -> &Arc<COCO> {
        let masks = iou_type == crate::params::IouType::Segm;
        self.evaluated[usize::from(masks)]
            .get_or_init(|| Arc::new(self.source.evaluated_coco(masks)))
    }

    /// The ground truth as an indexed [`COCO`]. Built on the first call.
    pub fn coco(&self) -> &Arc<COCO> {
        self.coco.get_or_init(|| Arc::new(self.source.to_coco()))
    }

    /// Whether [`coco`](Self::coco) has been built.
    #[cfg(test)]
    pub(crate) fn has_records(&self) -> bool {
        self.coco.get().is_some() || self.evaluated.iter().any(|coco| coco.get().is_some())
    }

    /// What a box, keypoint, or mask evaluation reads. Built on the first
    /// call.
    pub(crate) fn view(&self) -> &GtView {
        self.view.get_or_init(|| self.source.view())
    }

    /// The keypoints of the annotation at `row` of [`view`](Self::view),
    /// borrowed from the source; empty for one without.
    pub(crate) fn keypoints(&self, row: usize) -> &[f64] {
        self.source.keypoints(row)
    }

    /// The mask of the annotation at `row` of [`view`](Self::view), as
    /// [`COCO::ann_mask`] gives it for its record.
    ///
    /// A mask the source holds as an RLE is lent. One it draws, from polygons
    /// or a box, is kept as its compressed string when it is drawn a second
    /// time, so every run of the same ground truth after that decodes it
    /// rather than drawing it again; that there is no mask is kept too. A
    /// ground truth evaluated once keeps nothing. On COCO val2017 the
    /// drawing is about a third of a mask run, and the strings take less
    /// memory than the polygons they were drawn from.
    pub(crate) fn mask_view(&self, row: usize) -> Option<MaskView<'_>> {
        use std::sync::atomic::Ordering;
        let drawn = self.drawn.get_or_init(|| {
            let n = self.view().len();
            std::iter::repeat_with(DrawnSlot::default).take(n).collect()
        });
        let Some(slot) = drawn.get(row) else {
            return self.source.mask_view(row);
        };
        if let Some(kept) = slot.kept.get() {
            return match kept {
                Drawn::Mask { h, w, counts } => Some(MaskView::Held(RleRef::Compressed {
                    counts,
                    h: *h,
                    w: *w,
                })),
                Drawn::None => None,
            };
        }
        let rle = self.source.mask_view(row);
        // The first draw is only noted: a ground truth evaluated once pays
        // nothing for the strings.
        if !slot.seen.swap(true, Ordering::Relaxed) {
            return rle;
        }
        match &rle {
            Some(MaskView::Drawn(drawn)) => {
                let _ = slot.kept.set(Drawn::Mask {
                    h: drawn.h,
                    w: drawn.w,
                    counts: mask::rle_to_boxed_str(drawn),
                });
            }
            None => {
                let _ = slot.kept.set(Drawn::None);
            }
            Some(MaskView::Held(_)) => {}
        }
        rle
    }

    /// How many masks [`mask_view`](Self::mask_view) has kept.
    #[cfg(test)]
    pub(crate) fn kept_masks(&self) -> usize {
        (self.drawn.get()).map_or(0, |slots| {
            slots
                .iter()
                .filter(|slot| matches!(slot.kept.get(), Some(Drawn::Mask { .. })))
                .count()
        })
    }

    /// What [`COCO::check_mask_dims`] says of [`coco`](Self::coco), without
    /// building it.
    pub(crate) fn check_mask_dims(
        &self,
        img_ids: &[u64],
        cat_ids: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        self.source.check_mask_dims(img_ids, cat_ids)
    }

    /// The warning about the annotations whose mask is not the size of its
    /// image; `None` when there is none.
    pub(crate) fn mask_size_note(&self) -> Option<String> {
        self.source.mask_size_note()
    }
}

/// The ground truth an evaluation or a results set is given: records, or
/// columns whose records are built when something reads one.
#[derive(Clone)]
pub(crate) enum GtSource {
    Records(Arc<COCO>),
    Columns(Arc<GroundTruthColumns>),
}

impl GtSource {
    /// The length of each annotation's keypoint list, those without one left
    /// out.
    pub(crate) fn keypoint_lens(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        let lens: Box<dyn Iterator<Item = usize> + '_> = match self {
            GtSource::Records(coco) => Box::new(
                (coco.dataset.annotations.iter())
                    .map(|ann| ann.keypoints.as_ref().map_or(0, Vec::len)),
            ),
            GtSource::Columns(columns) => {
                Box::new((0..columns.view().len()).map(|row| columns.keypoints(row).len()))
            }
        };
        Box::new(lens.filter(|&len| len > 0))
    }

    /// The `(height, width)` of the image with `id`, as the ground truth's
    /// lookup finds it, or `None` for an image it lacks.
    /// The warning about the annotations whose mask, an RLE with a size of
    /// its own, is not the size of its image; `None` when there is none.
    pub(crate) fn mask_size_note(&self) -> Option<String> {
        use crate::types::Segmentation::{CompressedRle, UncompressedRle};
        let coco = match self {
            GtSource::Columns(columns) => return columns.mask_size_note(),
            GtSource::Records(coco) => coco,
        };
        let anns = coco.dataset.annotations.iter().enumerate();
        off_size_note(anns.filter_map(|(row, ann)| {
            let given = match ann.segmentation.as_ref()? {
                CompressedRle { size, .. } | UncompressedRle { size, .. } => (size[0], size[1]),
                _ => return None,
            };
            let image = coco.get_img(ann.image_id)?;
            let size = (image.height, image.width);
            (size.0 != 0 && size.1 != 0 && given != size).then_some((
                row,
                ann.image_id,
                given,
                size,
            ))
        }))
    }

    pub(crate) fn image_size(&self, id: u64) -> Option<(u32, u32)> {
        match self {
            GtSource::Records(coco) => coco.get_img(id).map(|img| (img.height, img.width)),
            GtSource::Columns(columns) => {
                (columns.view().image_sizes.get(&id)).map(|&(width, height)| (height, width))
            }
        }
    }

    /// The ground truth as records. For columns, this call is what builds
    /// them.
    pub(crate) fn coco(&self) -> &Arc<COCO> {
        match self {
            GtSource::Records(coco) => coco,
            GtSource::Columns(columns) => columns.coco(),
        }
    }

    /// [`coco`](Self::coco), for a caller that reads the records once: columns
    /// that have not built theirs build them for the caller and keep none.
    pub(crate) fn records(&self) -> Arc<COCO> {
        match self {
            GtSource::Records(coco) => Arc::clone(coco),
            GtSource::Columns(columns) => match columns.coco.get() {
                Some(coco) => Arc::clone(coco),
                None => Arc::new(columns.source.to_coco()),
            },
        }
    }

    /// How many annotations.
    pub(crate) fn len(&self) -> usize {
        match self {
            GtSource::Records(coco) => coco.dataset.annotations.len(),
            GtSource::Columns(columns) => columns.view().len(),
        }
    }

    /// The [`COCO`] to call `load_res` on for results against this ground
    /// truth: the records, or for columns their images and categories alone
    /// ([`GroundTruthColumns::results_base`]), which builds no annotation
    /// record.
    pub(crate) fn results_base(&self) -> &Arc<COCO> {
        match self {
            GtSource::Records(coco) => coco,
            GtSource::Columns(columns) => columns.results_base(),
        }
    }

    /// The categories, as an indexed [`COCO`] holds them.
    pub(crate) fn categories(&self) -> &[Category] {
        match self {
            GtSource::Records(coco) => &coco.dataset.categories,
            GtSource::Columns(columns) => &columns.view().categories,
        }
    }

    /// Every image's id, in list order.
    pub(crate) fn image_ids(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match self {
            GtSource::Records(coco) => Box::new(coco.dataset.images.iter().map(|img| img.id)),
            GtSource::Columns(columns) => Box::new(columns.view().image_ids.iter().copied()),
        }
    }

    /// The category of every annotation; for columns, each category once.
    pub(crate) fn labels(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match self {
            GtSource::Records(coco) => {
                Box::new(coco.dataset.annotations.iter().map(|a| a.category_id))
            }
            GtSource::Columns(columns) => Box::new(columns.view().labels.iter().copied()),
        }
    }

    /// [`COCO::check_results`] against this ground truth, without its
    /// records when it is held as columns.
    fn check_results<'a>(
        &self,
        n: usize,
        census: bool,
        at: impl Fn(usize) -> ResultFields<'a> + Sync,
    ) -> crate::error::Result<Vec<String>> {
        match self {
            GtSource::Records(coco) => coco.check_results(n, census, at),
            GtSource::Columns(columns) => {
                let view = columns.view();
                check_results_against(
                    |image_id| view.image_sizes.get(&image_id).copied(),
                    !view.categories.is_empty(),
                    |category_id| view.category_ids.contains(&category_id),
                    n,
                    census,
                    at,
                )
            }
        }
    }
}

/// Box detections that are not held as records and carry more than a box,
/// for a [`DetectionColumns`] to read both ways: the mirror of
/// [`GroundTruthSource`].
///
/// Unwind safety is a supertrait for the reason it is one there.
pub(crate) trait DetectionSource:
    std::fmt::Debug + Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe
{
    /// The detections as records, as given: what `load_res` is handed.
    fn records(&self) -> Vec<Annotation>;
    /// The keypoints of the detection at `row`, as its record holds them;
    /// empty for one without.
    fn keypoints(&self, row: usize) -> &[f64];
    /// The image of the detection at `row`.
    fn image_id(&self, row: usize) -> u64;
    /// What [`COCO::ann_to_rle`] gives for the record `load_res` makes of
    /// the detection at `row`, a box result, on its image of `h × w`: the
    /// segmentation given, or the box drawn as one when there is none.
    fn mask_view(&self, row: usize, h: u32, w: u32) -> Option<MaskView<'_>>;
    /// Whether that record's mask is drawn on its image's canvas, as
    /// [`COCO::check_mask_dims`] asks of it.
    fn mask_needs_canvas(&self, row: usize) -> bool;
    /// The `(height, width)` the mask of the detection at `row` was given
    /// with: an RLE's own. `None` for a mask drawn on its image's canvas,
    /// and for a row with no mask.
    fn mask_size(&self, row: usize) -> Option<(u32, u32)>;
    /// Whether any record, as given, has the geometry a run of `iou_type`
    /// reads: a box (every one has), keypoints, or a segmentation.
    fn has_geometry(&self, iou_type: crate::params::IouType) -> bool;
    /// The record of the detection at `row`, as given.
    fn record(&self, row: usize) -> Annotation;
    /// The area and box `load_res` gives the record of the detection at
    /// `row` in a set of mask results, its image the ground truth's when
    /// `known`: [`derive_mask_result`]'s, without the record where the
    /// source holds what it reads.
    fn mask_result(&self, row: usize, known: bool) -> (Option<f64>, Option<[f64; 4]>);
}

/// What [`DetectionColumns::from_results_file`] made of a results file.
pub enum ResultsFile {
    /// A file of box results alone, kept as columns.
    Columns(DetectionColumns),
    /// Any other file: what [`COCO::load_res`] returns for it.
    Records(COCO),
}

/// Box detections held as rows: what [`COCO::load_res_anns`] makes of a
/// detection array, without building its record per detection.
///
/// A results `COCO` holds a 200-byte [`Annotation`] per detection, and at the
/// million-detection scale of a detector's validation pass, building and
/// indexing those records costs more than evaluating them. This is the same
/// results set kept as a 48-byte table row plus the index the records would get:
/// [`check_rows`](Self::check_rows) then
/// [`from_checked_rows`](Self::from_checked_rows) run `load_res`'s checks,
/// with the same errors and warnings, and [`coco`](Self::coco) is the results
/// `COCO` itself, built on the first call. An evaluation reads the table
/// directly — see `COCOeval::new_columns` — and anything that needs a record
/// asks for the `COCO`.
///
/// Plumbing between this crate and its Python bindings, not an API to build
/// on: its shape follows what the evaluator reads.
#[doc(hidden)]
pub struct DetectionColumns {
    /// The ground truth `load_res` was called on: the images and categories
    /// [`coco`](Self::coco) copies, as `load_res_anns` does.
    gt: GtSource,
    /// What an evaluator reads of each detection, in row order.
    pub(crate) table: crate::table::DetectionTable,
    /// Row `i` is id `i + 1`, as `load_res_anns` numbers its results.
    pub(crate) ids: IdIndex,
    /// The index [`COCO::create_index`] builds over the records, ids
    /// `1..=len`, built from the rows by the same code.
    pub(crate) index: AnnIndex,
    warnings: Vec<String>,
    /// What the detections hold beside their boxes, for those that came with
    /// keypoints or masks: OKS and the mask IoU borrow a row's from here,
    /// and the records are built from the source's own.
    source: Option<Arc<dyn DetectionSource>>,
    /// The results `COCO`, once something has asked for it: built once, and
    /// shared by every reader — an evaluator and the Python wrapper alike.
    coco: OnceLock<Arc<COCO>>,
}

impl DetectionColumns {
    /// `load_res`'s first check of `rows`, `ncols` (6 or 7) to a row: their
    /// ids, with the error [`COCO::detections_from_rows`] returns.
    /// [`from_checked_rows`](Self::from_checked_rows) makes the rest. Apart,
    /// so a caller can report this one apart, as the Python binding names the
    /// call it came from.
    ///
    /// # Errors
    ///
    /// `ncols` not 6 or 7, a partial row, or an `image_id` or `category_id`
    /// that is not a non-negative integer.
    pub fn check_rows(rows: &[f64], ncols: usize) -> crate::error::Result<()> {
        COCO::check_detection_rows(rows, ncols)
    }

    /// The detections of rows [`check_rows`](Self::check_rows) accepted, as
    /// `gt.load_res_anns(COCO::detections_from_rows(rows, ncols)?)` would load
    /// them: the rest of `load_res`'s checks, then the columns.
    ///
    /// # Errors
    ///
    /// A NaN score.
    ///
    /// # Panics
    ///
    /// `ncols` not 6 or 7, or a partial row.
    pub fn from_checked_rows(
        gt: Arc<COCO>,
        rows: &[f64],
        ncols: usize,
    ) -> crate::error::Result<Self> {
        let n = detection_row_count(rows, ncols);
        let fields = |row: &[f64]| ([row[1], row[2], row[3], row[4]], row[5]);
        let (boxes, scores): (Vec<[f64; 4]>, Vec<f64>) = if worth_parallel(n) {
            rows.par_chunks_exact(ncols).fork_safe().map(fields).unzip()
        } else {
            rows.chunks_exact(ncols).map(fields).unzip()
        };
        // Each row's image and category, read as `detections_from_rows`
        // reads them.
        let keys = |i: usize| {
            let row = &rows[i * ncols..(i + 1) * ncols];
            (row[0] as u64, detection_category(row, ncols))
        };
        Self::from_parts(GtSource::Records(gt), n, (|_| 0, keys), boxes, scores, None)
    }

    /// The detections of a results file, read once, as
    /// [`gt.load_res(path)`](COCO::load_res) would load them. They are
    /// [`ResultsFile::Columns`] when the file is a list of box results each
    /// with a box and a score and nothing a box result does not hold:
    /// `load_res` gives each its id, its box's area, and no crowd flag
    /// whatever the file says, so the columns keep none of those. Any other
    /// file is [`ResultsFile::Records`], what `load_res(path)` returns.
    ///
    /// # Errors
    ///
    /// What `load_res(path)` raises for the file.
    pub fn from_results_file(gt: Arc<COCO>, path: &Path) -> crate::error::Result<ResultsFile> {
        let context = "load_res(): ";
        let records = |anns, note| gt.load_res_noted(anns, note).map(ResultsFile::Records);
        let (rows, note) = match crate::predictions::read_results_rows_file(path, context)? {
            (BoxResults::Rows(rows), note) => (rows, note),
            (BoxResults::Records(anns), note) => return records(anns, note),
        };
        let fields: Option<(Vec<[f64; 4]>, Vec<f64>)> = if worth_parallel(rows.len()) {
            rows.par_iter()
                .fork_safe()
                .map(crate::json::BoxRow::box_and_score)
                .collect()
        } else {
            rows.iter()
                .map(crate::json::BoxRow::box_and_score)
                .collect()
        };
        // A record without a box or a score, or with more than a row holds:
        // the records, from the rows already read.
        let Some((boxes, scores)) = fields else {
            return records(annotations_of_rows(rows), note);
        };
        let keys = |i: usize| {
            let (_, image_id, category_id) = rows[i].keys();
            (image_id, category_id)
        };
        let mut columns = Self::from_parts(
            GtSource::Records(gt),
            rows.len(),
            (|i| rows[i].keys().0, keys),
            boxes,
            scores,
            None,
        )?;
        columns.warnings.extend(note);
        Ok(ResultsFile::Columns(columns))
    }

    /// The columns of box detections loaded as [`Predictions`](crate::Predictions),
    /// their boxes already `[x, y, w, h]`: what
    /// [`from_checked_rows`](Self::from_checked_rows) builds from the same
    /// detections written as rows.
    ///
    /// `source` is given for detections that hold more than `dets` says, row
    /// for row: a box on every row makes them box results to `load_res`,
    /// whatever else they carry, so the table and the index are those of
    /// `dets`, and the source lends each row's keypoints and gives the
    /// records.
    pub(crate) fn from_box_detections(
        gt: GtSource,
        dets: &BoxDetections,
        source: Option<Arc<dyn DetectionSource>>,
    ) -> crate::error::Result<Self> {
        let keys = |i: usize| (dets.image_ids[i], dets.category_ids[i]);
        Self::from_parts(
            gt,
            dets.image_ids.len(),
            (|_| 0, keys),
            dets.boxes.clone(),
            dets.scores.clone(),
            source,
        )
    }

    /// `n` box detections, `keys(i)` the image and category of the `i`th and
    /// `id(i)` the id its record has before `load_res` numbers it, which an
    /// error names: `load_res`'s checks, then the columns.
    fn from_parts(
        gt: GtSource,
        n: usize,
        (id, keys): (
            impl Fn(usize) -> u64 + Sync,
            impl Fn(usize) -> (u64, u64) + Sync,
        ),
        boxes: Vec<[f64; 4]>,
        scores: Vec<f64>,
        source: Option<Arc<dyn DetectionSource>>,
    ) -> crate::error::Result<Self> {
        // The records as the check reads them: their ids before
        // `load_res_anns` numbers them, and a box on every one, which makes
        // the results set's kind `Bbox` and turns the corner-pair census on.
        let warnings = gt.check_results(n, n > 0, |i| {
            let (image_id, category_id) = keys(i);
            ResultFields {
                id: id(i),
                image_id,
                category_id,
                score: Some(scores[i]),
                bbox: Some(&boxes[i]),
            }
        })?;
        let index = AnnIndex::from_keys(n, |i| {
            let (image_id, category_id) = keys(i);
            (image_id, category_id, i as u64 + 1)
        });
        Ok(DetectionColumns {
            gt,
            table: crate::table::DetectionTable::from_boxes(boxes, scores),
            ids: IdIndex::Dense { len: n },
            index,
            warnings,
            source,
            coco: OnceLock::new(),
        })
    }

    /// Mask results held as rows, their masks lent by `source`: the results
    /// set `load_res_anns` makes of `source.records()` when the first has a
    /// segmentation and none has a box, without its records. Each row's
    /// area and box are what `load_res` derives from its mask
    /// ([`derive_mask_result`]), and an area still missing is the one the
    /// evaluator's fill gives the record, by the same rule.
    pub(crate) fn from_mask_results(
        gt: GtSource,
        dets: &crate::predictions::MaskResults,
        source: Arc<dyn DetectionSource>,
    ) -> crate::error::Result<Self> {
        let n = dets.image_ids.len();
        // A score is never NaN here, so the id an error would name is not
        // read: the records' as given would be.
        let warnings = gt.check_results(n, false, |i| ResultFields {
            id: 0,
            image_id: dets.image_ids[i],
            category_id: dets.category_ids[i],
            score: Some(dets.scores[i]),
            bbox: None,
        })?;
        let one = |i: usize| source.mask_result(i, gt.image_size(dets.image_ids[i]).is_some());
        let derived: Vec<(Option<f64>, Option<[f64; 4]>)> = if worth_parallel(n) {
            (0..n).into_par_iter().fork_safe().map(one).collect()
        } else {
            (0..n).map(one).collect()
        };
        let mut areas: Vec<f64> = derived
            .iter()
            .map(|(area, _)| area.unwrap_or(0.0))
            .collect();
        // The evaluator fills an area still missing, from the record as
        // `load_res` left it, on its image: the rule's own run over the few
        // records without one, on the images they are on.
        let missing: Vec<usize> = (0..n).filter(|&i| derived[i].0.is_none()).collect();
        if !missing.is_empty() {
            let records: Vec<Annotation> = (missing.iter())
                .map(|&i| Annotation {
                    area: None,
                    bbox: derived[i].1,
                    ..source.record(i)
                })
                .collect();
            let on: rustc_hash::FxHashSet<u64> = records.iter().map(|r| r.image_id).collect();
            let images = (gt.results_base().dataset.images.iter())
                .filter(|image| on.contains(&image.id))
                .cloned()
                .collect();
            let fill = COCO::from_dataset(Dataset {
                images,
                annotations: records,
                ..Default::default()
            });
            for (at, area) in fill.missing_areas(AreaRule::Result) {
                areas[missing[at]] = area;
            }
        }
        let boxes = crate::table::BoxColumn::sparse(
            derived
                .iter()
                .map(|(_, bbox)| bbox.unwrap_or([0.0; 4]))
                .collect(),
            Some(derived.iter().map(|(_, bbox)| bbox.is_none()).collect()),
        );
        let index = AnnIndex::from_keys(n, |i| {
            (dets.image_ids[i], dets.category_ids[i], i as u64 + 1)
        });
        Ok(DetectionColumns {
            gt,
            table: crate::table::DetectionTable::from_parts(dets.scores.clone(), areas, boxes),
            ids: IdIndex::Dense { len: n },
            index,
            warnings,
            source: Some(source),
            coco: OnceLock::new(),
        })
    }

    /// The keypoints of the detection at `row`, borrowed from the source the
    /// detections came with; empty for a row without. `None` for detections
    /// that came as boxes alone, whose records hold no keypoints either.
    pub(crate) fn keypoints(&self, row: usize) -> Option<&[f64]> {
        self.source.as_ref().map(|source| source.keypoints(row))
    }

    /// Whether [`coco`](Self::coco) has been built.
    #[cfg(test)]
    pub(crate) fn has_records(&self) -> bool {
        self.coco.get().is_some()
    }

    /// Whether a keypoint evaluation reads these columns without their
    /// records: whether [`keypoints`](Self::keypoints) lends.
    pub(crate) fn lends_keypoints(&self) -> bool {
        self.source.is_some()
    }

    /// Whether a mask evaluation reads these columns without their records:
    /// whether [`mask_view`](Self::mask_view) lends.
    pub(crate) fn lends_masks(&self) -> bool {
        self.source.is_some()
    }

    /// The mask of the detection at `row`, as [`COCO::ann_to_rle`] gives it
    /// for its record in [`coco`](Self::coco), on its image's canvas: `None`
    /// on an image the ground truth lacks, and for detections that lend no
    /// masks.
    pub(crate) fn mask_view(&self, row: usize) -> Option<MaskView<'_>> {
        let source = self.source.as_ref()?;
        let (h, w) = self.gt.image_size(source.image_id(row))?;
        source.mask_view(row, h, w)
    }

    /// What [`COCO::check_mask_dims`] says of [`coco`](Self::coco), for
    /// detections that lend their masks, without building it.
    pub(crate) fn check_mask_dims(
        &self,
        img_ids: &[u64],
        cat_ids: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        let Some(source) = &self.source else {
            return self.coco().check_mask_dims(img_ids, cat_ids);
        };
        let imgs: rustc_hash::FxHashSet<u64> = img_ids.iter().copied().collect();
        let cats: Option<rustc_hash::FxHashSet<u64>> =
            cat_ids.map(|ids| ids.iter().copied().collect());
        let sized = |id: u64| {
            self.gt
                .image_size(id)
                .is_some_and(|(h, w)| h != 0 && w != 0)
        };
        let mut bad = std::collections::BTreeSet::new();
        for (img_id, cat_id) in self.index.pairs() {
            let in_scope =
                imgs.contains(&img_id) && cats.as_ref().is_none_or(|c| c.contains(&cat_id));
            if !in_scope || sized(img_id) {
                continue;
            }
            let rows = self.index.for_img_cat(img_id, cat_id).iter();
            if rows
                .map(|&id| (id - 1) as usize)
                .any(|row| source.mask_needs_canvas(row))
            {
                bad.insert(img_id);
            }
        }
        mask_dims_result(&bad)
    }

    /// How many detections.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.table.len() == 0
    }

    /// Whether any image holds more than `max_det` detections: whether
    /// [`COCO::cap_detections_per_image`] would drop one.
    pub(crate) fn any_image_over(&self, max_det: usize) -> bool {
        (self.index.img_ids()).any(|img_id| self.index.for_img(img_id).len() > max_det)
    }

    /// The warnings `load_res` records for these detections, as
    /// [`COCO::load_warnings`] lists them on the results `COCO`.
    pub fn load_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The ground truth these detections were loaded against. Its images and
    /// categories are the results `COCO`'s, which `load_res_anns` copies
    /// from it, so a read of those alone need not build the results.
    pub fn ground_truth(&self) -> &Arc<COCO> {
        self.gt.coco()
    }

    /// [`coco`](Self::coco)`.`[`reindexed`](COCO::reindexed)`(dataset)`,
    /// without building the results `COCO` it would replace: a dict assigned
    /// over the columns is the results set from then on.
    #[must_use]
    pub fn reindexed(&self, dataset: Dataset) -> COCO {
        // `load_res_anns` never caps a results set.
        COCO::reindexed_from(&self.warnings, false, dataset)
    }

    /// The results `COCO` these detections stand for: exactly what
    /// `load_res_anns` builds from the same rows. Built on the first call.
    pub fn coco(&self) -> &Arc<COCO> {
        self.coco.get_or_init(|| Arc::new(self.build_coco()))
    }

    /// [`coco`](Self::coco), for a caller that reads the records once: built
    /// for it, and not kept, unless something has built them already.
    pub(crate) fn records(&self) -> Arc<COCO> {
        match self.coco.get() {
            Some(coco) => Arc::clone(coco),
            None => Arc::new(self.build_coco()),
        }
    }

    fn build_coco(&self) -> COCO {
        let checked = "from_parts ran load_res's checks on these rows";
        if let Some(source) = &self.source {
            // The records route itself, over the records as given.
            let base = self.gt.results_base();
            return base.load_res_anns(source.records()).expect(checked);
        }
        let anns: Vec<Annotation> = (self.keys().into_iter().enumerate())
            .map(|(i, (image_id, category_id))| Annotation {
                image_id,
                category_id,
                bbox: self.table.bbox(i),
                score: Some(self.table.score(i)),
                ..Default::default()
            })
            .collect();
        self.gt.results_base().load_res_anns(anns).expect(checked)
    }

    /// Each detection's image and category, from the (image, category) group
    /// of the index that holds its id: every id is in exactly one.
    fn keys(&self) -> Vec<(u64, u64)> {
        let mut keys = vec![(0, 0); self.table.len()];
        for (img_id, cat_id) in self.index.pairs() {
            for &id in self.index.for_img_cat(img_id, cat_id) {
                keys[(id - 1) as usize] = (img_id, cat_id);
            }
        }
        keys
    }

    /// The detections as boxes and nothing else, which
    /// [`from_box_detections`](Self::from_box_detections) reads back, or
    /// `None` for those that hold more.
    pub(crate) fn to_box_detections(&self) -> Option<BoxDetections> {
        if self.source.is_some() {
            return None;
        }
        let rows = 0..self.table.len();
        let (image_ids, category_ids) = self.keys().into_iter().unzip();
        Some(BoxDetections {
            image_ids,
            category_ids,
            boxes: rows
                .clone()
                .map(|i| self.table.bbox(i))
                .collect::<Option<_>>()?,
            scores: rows.map(|i| self.table.score(i)).collect(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::*;

    fn make_test_dataset() -> Dataset {
        Dataset {
            info: None,
            images: vec![
                Image {
                    id: 1,
                    file_name: "img1.jpg".into(),
                    height: 100,
                    width: 100,
                    ..Default::default()
                },
                Image {
                    id: 2,
                    file_name: "img2.jpg".into(),
                    height: 200,
                    width: 200,
                    ..Default::default()
                },
            ],
            annotations: vec![
                Annotation {
                    id: 1,
                    image_id: 1,
                    category_id: 1,
                    bbox: Some([10.0, 10.0, 20.0, 20.0]),
                    area: Some(400.0),
                    ..Default::default()
                },
                Annotation {
                    id: 2,
                    image_id: 1,
                    category_id: 2,
                    bbox: Some([30.0, 30.0, 10.0, 10.0]),
                    area: Some(100.0),
                    ..Default::default()
                },
                Annotation {
                    id: 3,
                    image_id: 2,
                    category_id: 1,
                    bbox: Some([0.0, 0.0, 50.0, 50.0]),
                    area: Some(2500.0),
                    iscrowd: true,
                    ..Default::default()
                },
            ],
            categories: vec![
                Category {
                    id: 1,
                    name: "cat".into(),
                    supercategory: Some("animal".into()),
                    ..Default::default()
                },
                Category {
                    id: 2,
                    name: "dog".into(),
                    supercategory: Some("animal".into()),
                    ..Default::default()
                },
            ],
            licenses: vec![],
        }
    }

    #[test]
    fn test_create_index() {
        let coco = COCO::from_dataset(make_test_dataset());
        assert!((1..=3).all(|id| coco.get_ann(id).is_some()));
        assert!(coco.get_ann(4).is_none());
        assert_eq!(coco.imgs.len(), 2);
        assert_eq!(coco.cats.len(), 2);
    }

    /// A box result's segmentation is the box itself; it must rasterize to
    /// the same RLE as the four-corner polygon pycocotools' `loadRes` builds.
    #[test]
    fn a_box_result_masks_like_its_corner_polygon() {
        let gt = COCO::from_dataset(make_test_dataset());
        let bbox = [10.5, 20.25, 30.0, 40.125];
        let res = gt
            .load_res_anns(vec![Annotation {
                image_id: 1,
                category_id: 1,
                bbox: Some(bbox),
                score: Some(0.9),
                ..Default::default()
            }])
            .unwrap();
        let ann = res.get_ann(1).unwrap();
        assert!(matches!(ann.segmentation, Some(Segmentation::Rect(b)) if b == bbox));
        assert_eq!(ann.area, Some(bbox[2] * bbox[3]));

        let polygon = Annotation {
            segmentation: Some(Segmentation::Polygon(vec![
                Segmentation::rect_corners(&bbox).to_vec(),
            ])),
            ..ann.clone()
        };
        assert_eq!(
            res.ann_to_rle(ann).unwrap(),
            res.ann_to_rle(&polygon).unwrap()
        );
    }

    /// `cat_to_imgs` must be derived from the distinct `(img, cat)` pairs, not
    /// pushed once per annotation — img1/cat1 has three annotations (ids given
    /// out of JSON order) and must collapse to one `cat_to_imgs` entry, while
    /// the pair index for that pair must keep every id, in dataset order.
    #[test]
    fn test_cat_to_imgs_derived_from_pair_keys() {
        let dataset = Dataset {
            info: None,
            images: vec![
                Image {
                    id: 1,
                    file_name: "img1.jpg".into(),
                    height: 100,
                    width: 100,
                    ..Default::default()
                },
                Image {
                    id: 2,
                    file_name: "img2.jpg".into(),
                    height: 100,
                    width: 100,
                    ..Default::default()
                },
            ],
            annotations: vec![
                // img1/cat1, three annotations, ids given in descending order —
                // dataset (JSON array) order is 30, 20, 10, not ascending.
                Annotation {
                    id: 30,
                    image_id: 1,
                    category_id: 1,
                    ..Default::default()
                },
                Annotation {
                    id: 20,
                    image_id: 1,
                    category_id: 1,
                    ..Default::default()
                },
                Annotation {
                    id: 10,
                    image_id: 1,
                    category_id: 1,
                    ..Default::default()
                },
                // img1/cat2, one annotation
                Annotation {
                    id: 40,
                    image_id: 1,
                    category_id: 2,
                    ..Default::default()
                },
                // img2/cat1, one annotation
                Annotation {
                    id: 50,
                    image_id: 2,
                    category_id: 1,
                    ..Default::default()
                },
            ],
            categories: vec![
                Category {
                    id: 1,
                    name: "cat".into(),
                    ..Default::default()
                },
                Category {
                    id: 2,
                    name: "dog".into(),
                    ..Default::default()
                },
            ],
            licenses: vec![],
        };
        let coco = COCO::from_dataset(dataset);

        // (1) cat_to_imgs: exact membership, three img1/cat1 annotations
        // collapse to one entry, not three.
        assert_eq!(coco.cat_to_imgs.get(&1), Some(&vec![1, 2]));
        assert_eq!(coco.cat_to_imgs.get(&2), Some(&vec![1]));

        // (2) the pair index keeps every id, in dataset (JSON array) order —
        // not sorted ascending, not deduplicated by anything upstream.
        assert_eq!(
            coco.get_ann_ids_for_img_cat(1, 1),
            &[30, 20, 10],
            "must preserve dataset order, the greedy tie-break's visibility contract"
        );

        // (3) the one externally observable consumer of cat_to_imgs's length.
        let stats = coco.stats();
        let cat1 = stats
            .per_category
            .iter()
            .find(|c| c.id == 1)
            .expect("category 1 present");
        assert_eq!(
            cat1.img_count, 2,
            "cat 1 appears on img1 and img2, once each"
        );
    }

    /// `COCOeval`'s constructor now copies an already-indexed `COCO` (`.clone()`)
    /// instead of cloning the dataset and rebuilding the index from scratch —
    /// safe only because every `PyCOCO` write path keeps `inner`'s index in
    /// lockstep with `inner.dataset` (see `lib.rs`'s ctor comment). This pins
    /// that a clone is a faithful stand-in for a fresh `create_index()` pass:
    /// same six index maps, same warnings, and independent afterward.
    #[test]
    fn test_clone_is_a_faithful_reindex() {
        let mut dataset = make_test_dataset();
        // Reuse an existing id so `create_index` records a duplicate-id
        // warning, giving `warnings` something to compare.
        dataset.annotations.push(Annotation {
            id: 3,
            image_id: 2,
            category_id: 1,
            bbox: Some([5.0, 5.0, 5.0, 5.0]),
            area: Some(25.0),
            ..Default::default()
        });

        let a = COCO::from_dataset(dataset.clone());
        let mut b = a.clone();
        let c = COCO::from_dataset(dataset);

        assert_eq!(b.anns, c.anns);
        assert_eq!(b.imgs, c.imgs);
        assert_eq!(b.cats, c.cats);
        assert_eq!(b.cat_to_imgs, c.cat_to_imgs);
        assert_eq!(b.index, c.index);
        assert!(
            !c.warnings.is_empty(),
            "fixture must trigger a duplicate-id warning"
        );
        assert_eq!(b.warnings, c.warnings);

        // The evaluator's copy must be a snapshot, not a shared view: mutating
        // it and re-indexing must leave the original untouched.
        b.dataset.annotations.truncate(1);
        b.create_index();
        assert_eq!(a.anns, c.anns);
        assert_eq!(a.index, c.index);
    }

    #[test]
    fn test_get_ann_ids_by_img() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_ann_ids(&[1], &[], None, None);
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn test_get_ann_ids_by_cat() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_ann_ids(&[], &[1], None, None);
        assert_eq!(ids, vec![1, 3]);
    }

    #[test]
    fn test_get_ann_ids_by_crowd() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_ann_ids(&[], &[], None, Some(true));
        assert_eq!(ids, vec![3]);
    }

    #[test]
    fn test_get_cat_ids() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_cat_ids(&["cat"], &[], &[]);
        assert_eq!(ids, vec![1]);
    }

    #[test]
    fn test_get_img_ids() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_img_ids(&[], &[1]);
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn test_get_img_ids_by_cat2() {
        let coco = COCO::from_dataset(make_test_dataset());
        let ids = coco.get_img_ids(&[], &[2]);
        assert_eq!(ids, vec![1]);
    }
}
