use std::borrow::Cow;

use rayon::prelude::*;

use crate::primitives::sim::ForkSafe;
use rustc_hash::FxHashMap;

use crate::ann_index::AnnIndex;
use crate::coco::COCO;
use crate::params::Params;
use crate::primitives::sim::{self, SimKind};
use crate::types::Rle;

use super::dets::{Dets, Gts};
use super::matching::IouMatrix;
use super::{COCOeval, EvalMode};
use crate::table::GtFlags;

/// Every annotation's mask that a both-non-empty `(img, cat)` cell will
/// actually read, converted to RLE once per `evaluate()`.
///
/// pycocotools converts every in-scope mask in `_prepare`, before the IoU
/// loop; converting inside the per-cell IoU computation instead put
/// `fr_polys` — the 5×-upsampled polygon rasterizer — at ~48% of all samples
/// in a val2017 segm profile. hotcoco's `_prepare` twin narrows that further:
/// [`COCOeval::compute_iou_static`] never reads a mask from a cell with only
/// GT or only DT, so this only converts the ids [`COCOeval::segm_cell_ann_ids`]
/// finds in a cell with both — a DETR-shaped result set puts most detections
/// in a cell with no matching GT. Rebuilt on each `evaluate()` call, exactly
/// like the `ious` cache, so it can never go stale relative to the datasets
/// it was drawn from.
///
/// A GT-less-cell DT id — excluded from this cache on purpose — still gets a
/// correct answer from `confusion_matrix`/`tide`'s cross-category matrices:
/// they fall back to converting it on the spot (see
/// [`gt_rle_or_convert`](Self::gt_rle_or_convert)) once per image per call,
/// the same per-id cost `_prepare` used to pay upfront for every id in scope.
/// That fallback isn't itself cached, so calling `confusion_matrix()`/`tide()`
/// more than once repeats it each time — a trade `_prepare`'s original
/// "re-paid it in every … build" comment was written to avoid, now accepted
/// for the ids this cache no longer holds.
///
/// Annotations without a convertible mask (no segmentation *and* no bbox) are
/// absent; readers fall back to [`COCO::ann_to_rle`].
pub(super) struct SegmRles {
    // Private on purpose, mirroring the `ious` cache discipline ("the
    // visibility is the enforcement"): consumers get one RLE at a time via the
    // `*_rle_or_convert` helpers and can never iterate or retain the map.
    gt: FxHashMap<u64, Rle>,
    dt: FxHashMap<u64, Rle>,
}

impl SegmRles {
    /// The cache-miss policy, in one place: a hit lends the prepared RLE, a
    /// miss — or no cache at all — converts on the spot. Correctness never
    /// depends on what the cache happens to hold; a miss only costs speed.
    /// Lent rather than cloned: a clone was an allocation and a copy of the
    /// run list for every detection of every cell.
    ///
    /// `convert` reads the ground truth's mask on a miss: [`Gts::mask`] for
    /// the evaluation's ground truth however it is held, or
    /// [`COCO::ann_to_rle`] for a caller holding the records.
    pub(super) fn gt_rle_or_convert<'a>(
        cache: Option<&'a Self>,
        id: u64,
        convert: impl FnOnce() -> Option<Cow<'a, Rle>>,
    ) -> Option<Cow<'a, Rle>> {
        if let Some(rle) = cache.and_then(|c| c.gt.get(&id)) {
            return Some(Cow::Borrowed(rle));
        }
        convert()
    }

    /// Detection twin of [`gt_rle_or_convert`](Self::gt_rle_or_convert):
    /// `convert` is [`Dets::mask`], or [`COCO::ann_to_rle`] for a caller
    /// holding the records.
    pub(super) fn dt_rle_or_convert<'a>(
        cache: Option<&'a Self>,
        id: u64,
        convert: impl FnOnce() -> Option<Cow<'a, Rle>>,
    ) -> Option<Cow<'a, Rle>> {
        if let Some(rle) = cache.and_then(|c| c.dt.get(&id)) {
            return Some(Cow::Borrowed(rle));
        }
        convert()
    }

    /// Convert exactly the annotations that [`COCOeval::compute_segm_iou_static`]
    /// will actually read: the GT/DT ids living in `(img, cat)` cells where
    /// *both* sides are non-empty.
    ///
    /// [`COCOeval::compute_iou_static`] returns early — no RLE ever read —
    /// for a cell with only GT or only DT, so rasterizing that cell's masks
    /// here bought nothing; `gt_ids`/`dt_ids` come from
    /// [`COCOeval::segm_cell_ann_ids`], the one place that walks the
    /// `(img, cat)` index to find the both-non-empty cells. A caller outside
    /// that shape (`confusion_matrix`, `tide`, a cross-category read) still
    /// gets a correct answer on a cache miss — see
    /// [`gt_rle_or_convert`](Self::gt_rle_or_convert) — just paid for on the
    /// spot instead of upfront.
    pub(super) fn prepare(gts: Gts<'_>, dets: Dets<'_>, gt_ids: &[u64], dt_ids: &[u64]) -> Self {
        // Each side's masks however it is held: off its records, or off its
        // columns, where an RLE they hold is copied rather than decoded
        // again.
        let convert = |ids: &[u64], mask: &(dyn Fn(u64) -> Option<Rle> + Sync)| {
            ids.par_iter()
                .fork_safe()
                .filter_map(|&id| Some((id, mask(id)?)))
                .collect::<FxHashMap<u64, Rle>>()
        };
        SegmRles {
            gt: convert(gt_ids, &|id| gts.mask(id).map(Cow::into_owned)),
            dt: convert(dt_ids, &|id| dets.mask(id).map(Cow::into_owned)),
        }
    }
}

/// Whether this ground truth's similarity column uses intersection-over-area.
///
/// IoA — intersection divided by the *detection's* area — is how both COCO and
/// Open Images express "this ground truth is a region, not an instance". They just
/// flag it differently: COCO with `iscrowd`, Open Images with `is_group_of`. The
/// protocol wording is "a detection is inside a group-of box if the area of
/// intersection of the detection and the box divided by the area of the detection
/// is greater than 0.5".
///
/// One function rather than the same branch in each of the three similarity
/// kernels: hardcoding `false` for Open Images made the group-of pass unreachable
/// for any detection smaller than the group box — the normal case — and it was
/// wrong in all three places at once, because there were three places.
pub(super) fn uses_ioa(flags: GtFlags, eval_mode: EvalMode) -> bool {
    match eval_mode {
        EvalMode::OpenImages => flags.group_of(),
        // lvis-api passes `iscrowd = 0` for every ground truth.
        EvalMode::Lvis => false,
        EvalMode::Coco => flags.crowd(),
    }
}

/// Scatter a kernel's valid-only matrix back to the full `d × g` shape, with
/// zero rows/columns for annotations that contributed no geometry. Both are
/// row-major buffers.
///
/// `dt_rows[i]` / `gt_cols[j]` are the original positions (index into the raw id
/// slice) of the kernel's row `i` / column `j`. This is what keeps every matrix
/// builder aligned with `matching::gather_pair`, which assigns `iou_indices` by
/// enumerating the same raw id slices: a bbox-less annotation between two valid
/// ones must occupy a zero row/column, not vanish and shift every later
/// annotation onto its neighbor's IoU row. A zero never matches — the match
/// floors are strictly positive — so a geometry-less annotation scores as
/// unmatched rather than borrowing someone else's overlap.
fn scatter_full(
    valid: Vec<f64>,
    dt_rows: &[usize],
    gt_cols: &[usize],
    d: usize,
    g: usize,
) -> Vec<f64> {
    if dt_rows.len() == d && gt_cols.len() == g {
        // Every annotation had geometry: the index lists are strictly increasing
        // subsequences of 0..d / 0..g, so full length means identity.
        return valid;
    }
    let mut full = vec![0.0_f64; d * g];
    let valid_g = gt_cols.len();
    for (vi, &di) in dt_rows.iter().enumerate() {
        for (vj, &gj) in gt_cols.iter().enumerate() {
            full[di * g + gj] = valid[vi * valid_g + vj];
        }
    }
    full
}

/// Shared scaffold behind `compute_{bbox,segm,obb}_iou_static`.
///
/// Each of those three does the same four things: pull a detection's geometry
/// by id (dropping the ones with none, remembering which rows survived),
/// pull a ground truth's annotation *and* geometry by id (same drop-and-remember,
/// plus [`uses_ioa`] since that's a property of the annotation, not the
/// geometry), hand the two dense geometry lists to a `sim::*_iou` kernel, and
/// [`scatter_full`] the kernel's valid-only output back to `d × g`. Only the
/// geometry type and the extraction closures differ per family, so those are
/// the type parameters and the arguments; the marshaling itself lives here once.
fn iou_scaffold<D, G>(
    dt_ids: &[u64],
    gt_ids: &[u64],
    eval_mode: EvalMode,
    dt_geom: impl Fn(u64) -> Option<D>,
    gt_geom: impl Fn(u64) -> Option<(G, GtFlags)>,
    kernel: impl FnOnce(&[D], &[G], &[bool]) -> Vec<f64>,
) -> Vec<f64> {
    let (dt_rows, dt_geoms): (Vec<usize>, Vec<D>) = dt_ids
        .iter()
        .enumerate()
        .filter_map(|(idx, &id)| Some((idx, dt_geom(id)?)))
        .unzip();
    let mut gt_cols = Vec::with_capacity(gt_ids.len());
    let mut gt_geoms = Vec::with_capacity(gt_ids.len());
    let mut iscrowd = Vec::with_capacity(gt_ids.len());
    for (idx, &id) in gt_ids.iter().enumerate() {
        let Some((geom, flags)) = gt_geom(id) else {
            continue;
        };
        gt_cols.push(idx);
        gt_geoms.push(geom);
        iscrowd.push(uses_ioa(flags, eval_mode));
    }

    let valid = kernel(&dt_geoms, &gt_geoms, &iscrowd);
    scatter_full(valid, &dt_rows, &gt_cols, dt_ids.len(), gt_ids.len())
}

/// One cell's annotation ids: borrowed from the index, or listed in
/// `params.cat_ids` order when that order is not the index's.
pub(super) type AnnIds<'a> = Cow<'a, [u64]>;

impl COCOeval {
    /// Compute the IoU/OKS matrix for a given image and category.
    ///
    /// **Shape contract:** the result is `None` (no ids on one side) or
    /// exactly `dt_ids.len() × gt_ids.len()`, with row `i` / column `j`
    /// corresponding to the `i`-th detection id / `j`-th ground-truth id —
    /// including annotations whose geometry is missing, which occupy all-zero
    /// rows/columns via [`scatter_full`]. `matching::gather_pair` indexes this
    /// matrix by position in the same id slices, so a builder that dropped a
    /// geometry-less annotation would silently shift every later annotation
    /// onto its neighbor's IoU row.
    pub(super) fn compute_iou_static(
        gts: Gts<'_>,
        dets: Dets<'_>,
        params: &Params,
        img_id: u64,
        cat_id: u64,
        eval_mode: EvalMode,
        segm_rles: Option<&SegmRles>,
    ) -> Option<IouMatrix> {
        let gt_anns = Self::get_anns_static(gts.index(), params, img_id, cat_id);
        let dt_anns = Self::get_anns_static(dets.index(), params, img_id, cat_id);
        let (gt_anns, dt_anns) = (&*gt_anns, &*dt_anns);

        if gt_anns.is_empty() || dt_anns.is_empty() {
            return None;
        }

        // Dispatch on the geometry axis, not the eval-config one: `SimKind` is
        // what selects a kernel, and every family (detection here, tracking and
        // panoptic later) branches on the same four values. The helpers below do
        // marshaling only — reshaping annotations into the kernel's input types.
        // A mask and an oriented box are still on the records, which a side
        // held as columns builds on first read: a box run asks for neither,
        // and keypoints are lent by a side that holds them as a column.
        let (coco_gt, records) = (|| gts.records(), || dets.records());
        let values = match SimKind::from(params.iou_type) {
            SimKind::Mask => Self::compute_segm_iou_static(
                |id| {
                    let flags = gts.get(id)?.flags;
                    let rle = SegmRles::gt_rle_or_convert(segm_rles, id, || gts.mask(id))?;
                    Some((rle, flags))
                },
                |id| SegmRles::dt_rle_or_convert(segm_rles, id, || dets.mask(id)),
                dt_anns,
                gt_anns,
                eval_mode,
            ),
            SimKind::Bbox => Self::compute_bbox_iou_static(
                |id| dets.bbox(id),
                |id| gts.bbox(id),
                dt_anns,
                gt_anns,
                eval_mode,
            ),
            SimKind::Oks => Self::compute_oks_static(
                |id| gts.pose(id),
                |id| dets.keypoints(id),
                params,
                dt_anns,
                gt_anns,
            ),
            SimKind::Obb => {
                Self::compute_obb_iou_static(coco_gt(), records(), dt_anns, gt_anns, eval_mode)
            }
        };
        Some(IouMatrix::new(values, gt_anns.len()))
    }

    /// The annotation ids one cell evaluates, as [`AnnIds`], in the order pycocotools lists
    /// them: the (image, category) pair's in array order, or with `use_cats`
    /// off, the image's category by category in `params.cat_ids` order, which
    /// leaves out a category not listed there. The order decides ties: the
    /// score sort is stable, and on equal IoU the later ground truth wins.
    pub(super) fn get_anns_static<'a>(
        index: &'a AnnIndex,
        params: &Params,
        img_id: u64,
        cat_id: u64,
    ) -> AnnIds<'a> {
        if params.use_cats {
            return Cow::Borrowed(index.for_img_cat(img_id, cat_id));
        }
        // The index groups an image's ids by category, ascending, so under the
        // default `cat_ids` — every category, ascending — the list is its slice.
        let ascending = params.cat_ids.is_sorted_by(|a, b| a < b);
        if ascending
            && index
                .cats_of(img_id)
                .all(|cat| params.cat_ids.binary_search(&cat).is_ok())
        {
            return Cow::Borrowed(index.for_img_by_cat(img_id));
        }
        Cow::Owned(
            params
                .cat_ids
                .iter()
                .flat_map(|&cat| index.for_img_cat(img_id, cat))
                .copied()
                .collect(),
        )
    }

    /// Compute segmentation mask IoU by converting annotations to RLE and calling `sim::mask_iou`.
    ///
    /// RLEs come through [`SegmRles::dt_rle_or_convert`]/[`SegmRles::gt_rle_or_convert`],
    /// which own the cache-or-convert policy. `gt_mask` reads a ground
    /// truth's mask and flags, and `dt_mask` a detection's mask, through
    /// them, from each side however the caller holds it.
    pub(super) fn compute_segm_iou_static<'a>(
        gt_mask: impl Fn(u64) -> Option<(Cow<'a, Rle>, GtFlags)>,
        dt_mask: impl Fn(u64) -> Option<Cow<'a, Rle>>,
        dt_ids: &[u64],
        gt_ids: &[u64],
        eval_mode: EvalMode,
    ) -> Vec<f64> {
        iou_scaffold(
            dt_ids,
            gt_ids,
            eval_mode,
            dt_mask,
            gt_mask,
            sim::mask_iou_flat_of,
        )
    }

    /// Compute bounding box IoU by extracting bbox arrays and calling `sim::bbox_iou`.
    pub(super) fn compute_bbox_iou_static(
        dt_box: impl Fn(u64) -> Option<[f64; 4]>,
        gt_box: impl Fn(u64) -> Option<([f64; 4], GtFlags)>,
        dt_ids: &[u64],
        gt_ids: &[u64],
        eval_mode: EvalMode,
    ) -> Vec<f64> {
        iou_scaffold(
            dt_ids,
            gt_ids,
            eval_mode,
            dt_box,
            gt_box,
            sim::bbox_iou_flat,
        )
    }

    /// Compute OKS (Object Keypoint Similarity) between detection and GT keypoints.
    ///
    /// OKS = mean_k[ exp( -d_k^2 / (2 * s_k^2 * area) ) ] where d_k is the Euclidean
    /// distance for keypoint k, s_k is the per-keypoint sigma, and area is the GT area.
    /// Only visible GT keypoints contribute. When no GT keypoints are visible, distance
    /// is measured to the GT bounding box boundary instead.
    pub(super) fn compute_oks_static<'a>(
        gt_pose: impl Fn(u64) -> Option<crate::primitives::sim::GtPose<'a>>,
        dt_keypoints: impl Fn(u64) -> Option<&'a [f64]>,
        params: &Params,
        dt_ids: &[u64],
        gt_ids: &[u64],
    ) -> Vec<f64> {
        // The OKS math lives in the shared `primitives::sim::oks_matrix` kernel
        // (COCO-decoupled, matrix-shaped). Here we only marshal the annotations
        // into the kernel's flat-slice form. A missing `keypoints` field maps to
        // an empty slice, which the kernel skips, leaving that row/column zero.
        // Only an id with no annotation record at all goes through
        // `scatter_full`'s zero-fill.
        let (gt_cols, gt): (Vec<usize>, Vec<crate::primitives::sim::GtPose<'_>>) = gt_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| Some((idx, gt_pose(id)?)))
            .unzip();
        let (dt_rows, dt_keypoints): (Vec<usize>, Vec<&[f64]>) = dt_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| Some((idx, dt_keypoints(id)?)))
            .unzip();

        let valid = sim::oks_matrix_flat(&dt_keypoints, &gt, &params.kpt_oks_sigmas);
        scatter_full(valid, &dt_rows, &gt_cols, dt_ids.len(), gt_ids.len())
    }

    /// Compute oriented bounding box IoU by extracting OBB arrays and calling `sim::obb_iou`.
    pub(super) fn compute_obb_iou_static(
        coco_gt: &COCO,
        coco_dt: &COCO,
        dt_ids: &[u64],
        gt_ids: &[u64],
        eval_mode: EvalMode,
    ) -> Vec<f64> {
        iou_scaffold(
            dt_ids,
            gt_ids,
            eval_mode,
            |id| coco_dt.get_ann(id)?.obb.as_deref().copied(),
            |id| {
                let ann = coco_gt.get_ann(id)?;
                Some((ann.obb.as_deref().copied()?, GtFlags::of(ann)))
            },
            sim::obb_iou_flat,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::coco::COCO;
    use crate::params::IouType;
    use crate::types::{Annotation, Category, Dataset, Image, Segmentation};

    use super::COCOeval;

    /// A whole-image, all-background RLE — pixel content is irrelevant here,
    /// only that `ann_to_rle` succeeds.
    fn blank_rle(h: u32, w: u32) -> Segmentation {
        Segmentation::UncompressedRle {
            size: [h, w],
            counts: vec![h * w],
        }
    }

    fn segm_ann(id: u64, category_id: u64, score: Option<f64>) -> Annotation {
        Annotation {
            id,
            image_id: 1,
            category_id,
            bbox: Some([0.0, 0.0, 4.0, 4.0]),
            area: Some(16.0),
            segmentation: Some(blank_rle(10, 10)),
            score,
            ..Default::default()
        }
    }

    /// Regression for candidate F: the segm RLE cache must hold ids from
    /// `(img, cat)` cells with both a GT and a DT, and skip ids from a
    /// DT-only cell — `compute_iou_static` never reads that cell's mask, so
    /// converting it was pure waste. Reverting `SegmRles::prepare` to convert
    /// every in-scope id regardless of pairing makes `cat 2`'s DT id 102
    /// reappear in the cache, and this test catches it.
    #[test]
    fn segm_rle_cache_skips_dt_only_cells() {
        let img = Image {
            id: 1,
            height: 10,
            width: 10,
            ..Default::default()
        };
        let gt = Dataset {
            images: vec![img.clone()],
            categories: vec![
                Category {
                    id: 1,
                    name: "matched".into(),
                    ..Default::default()
                },
                Category {
                    id: 2,
                    name: "dt_only".into(),
                    ..Default::default()
                },
            ],
            annotations: vec![segm_ann(1, 1, None)],
            ..Default::default()
        };
        let dt = Dataset {
            images: vec![img],
            categories: gt.categories.clone(),
            annotations: vec![
                segm_ann(101, 1, Some(0.9)), // cat 1: GT and DT both present
                segm_ann(102, 2, Some(0.8)), // cat 2: DT only, no GT
            ],
            ..Default::default()
        };

        let mut ev = COCOeval::new(
            COCO::from_dataset(gt),
            COCO::from_dataset(dt),
            IouType::Segm,
        );
        ev.evaluate().expect("evaluable inputs");

        let cache = ev
            .segm_rles
            .take()
            .expect("segm run always builds the RLE cache");
        assert!(
            cache.gt.contains_key(&1),
            "GT id in a both-non-empty cell must be cached"
        );
        assert!(
            cache.dt.contains_key(&101),
            "DT id in a both-non-empty cell must be cached"
        );
        assert!(
            !cache.dt.contains_key(&102),
            "DT id in a DT-only cell (cat 2 has no GT) must not be cached — \
             compute_iou_static never reads it"
        );
    }
}
