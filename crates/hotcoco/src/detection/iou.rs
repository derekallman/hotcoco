use std::borrow::Cow;

use crate::ann_index::AnnIndex;
use crate::coco::COCO;
use crate::mask::MaskView;
use crate::params::Params;
use crate::primitives::sim::{self, MaskBatch, Pushed, SimKind};

use super::dets::{Dets, Gts};
use super::matching::IouMatrix;
use super::{COCOeval, EvalMode};
use crate::table::GtFlags;

thread_local! {
    /// The buffers the last cell's masks were decoded into, for the next one.
    static CELL_MASKS: std::cell::Cell<MaskBatch> = std::cell::Cell::default();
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
    /// rows/columns via [`scatter_full`]. In LVIS mode, both sides are first
    /// filtered to `matching::lvis_area_admitted` (`0 < area < inf`), matching
    /// `matching::gather_pair` and `iou_matrices`. `matching::gather_pair`
    /// indexes this matrix by position in the same id slices, so a builder that
    /// dropped a geometry-less annotation would silently shift every later
    /// annotation onto its neighbor's IoU row.
    pub(super) fn compute_iou_static(
        gts: Gts<'_>,
        dets: Dets<'_>,
        params: &Params,
        img_id: u64,
        cat_id: u64,
        eval_mode: EvalMode,
    ) -> Option<IouMatrix> {
        let gt_raw = Self::get_anns_static(gts.index(), params, img_id, cat_id);
        let dt_raw = Self::get_anns_static(dets.index(), params, img_id, cat_id);
        let (gt_anns, dt_anns): (Cow<'_, [u64]>, Cow<'_, [u64]>) = if eval_mode == EvalMode::Lvis {
            let gt_filtered: Vec<u64> = gt_raw
                .iter()
                .copied()
                .filter(|&id| {
                    gts.get(id)
                        .is_some_and(|a| super::matching::lvis_area_admitted(a.area))
                })
                .collect();
            let dt_filtered: Vec<u64> = dt_raw
                .iter()
                .copied()
                .filter(|&id| {
                    dets.get(id)
                        .is_some_and(|a| super::matching::lvis_area_admitted(a.area))
                })
                .collect();
            (Cow::Owned(gt_filtered), Cow::Owned(dt_filtered))
        } else {
            (gt_raw, dt_raw)
        };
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
                |id| Some((gts.mask(id)?, gts.get(id)?.flags)),
                |id| dets.mask(id),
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

    /// Compute segmentation mask IoU. `gt_mask` reads a ground truth's mask
    /// and flags, and `dt_mask` a detection's mask, however the caller holds
    /// them.
    ///
    /// The cell's masks are decoded or drawn here and dropped with it, so an
    /// evaluation never holds more masks than its threads are reading. The
    /// cross-category matrices of TIDE and the confusion matrix read theirs
    /// the same way.
    pub(super) fn compute_segm_iou_static<'a>(
        gt_mask: impl Fn(u64) -> Option<(MaskView<'a>, GtFlags)>,
        dt_mask: impl Fn(u64) -> Option<MaskView<'a>>,
        dt_ids: &[u64],
        gt_ids: &[u64],
        eval_mode: EvalMode,
    ) -> Vec<f64> {
        // Taken, not borrowed: a large matrix fans out, and a thread that
        // waits on it may be handed another cell.
        let mut batch = CELL_MASKS.take();
        batch.clear();
        let mut push = |mask: Option<MaskView<'a>>| {
            match mask.map_or(Pushed::Invalid, |mask| batch.push(mask.as_ref())) {
                Pushed::Added => true,
                // No mask: a row or column of zeros.
                Pushed::Invalid => {
                    batch.push_empty();
                    true
                }
                Pushed::Unlike => false,
            }
        };
        let mut iscrowd = Vec::with_capacity(gt_ids.len());
        let alike = dt_ids.iter().all(|&id| push(dt_mask(id)))
            && gt_ids.iter().all(|&id| {
                let (mask, flags) = gt_mask(id).unzip();
                iscrowd.push(flags.is_some_and(|flags| uses_ioa(flags, eval_mode)));
                push(mask)
            });
        let values = if alike {
            batch.iou(dt_ids.len(), &iscrowd)
        } else {
            iou_scaffold(
                dt_ids,
                gt_ids,
                eval_mode,
                |id| dt_mask(id)?.into_rle(),
                |id| {
                    let (mask, flags) = gt_mask(id)?;
                    Some((mask.into_rle()?, flags))
                },
                sim::mask_iou_flat,
            )
        };
        CELL_MASKS.set(batch);
        values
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
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::mask::{RleRef, rle_to_string};
    use crate::types::Rle;

    /// A cell's matrix has a row and a column for every annotation, zeros for
    /// one with no mask or one that does not decode, and the IoU of the two
    /// masks everywhere else: whether the masks are all one size, and are
    /// read into one batch, or one of them is not.
    #[test]
    fn an_annotation_without_a_mask_keeps_its_row_and_column() {
        let rle = |h: u32, counts: &[u32]| Rle {
            h,
            w: 4,
            counts: counts.to_vec(),
        };
        let masks = [
            rle(5, &[2, 6, 12]),
            rle(5, &[0, 20]),
            rle(5, &[6, 3, 2, 4, 5]),
            rle(4, &[1, 9, 6]),
        ];
        let strings: Vec<String> = masks.iter().map(rle_to_string).collect();
        // Ids 0 to 3 are the masks, 4 has none, 5 decodes past its size, and
        // 6 is the first mask again, drawn rather than held.
        let mask = |id: u64| match id {
            4 => None,
            5 => Some(MaskView::Held(RleRef::Compressed {
                counts: &strings[1],
                h: 2,
                w: 4,
            })),
            6 => Some(MaskView::Drawn(masks[0].clone())),
            id => Some(MaskView::Held(RleRef::Compressed {
                counts: &strings[id as usize],
                h: masks[id as usize].h,
                w: 4,
            })),
        };
        let crowd = |id: u64| id == 2;
        let flags = |id: u64| {
            GtFlags::of(&crate::types::Annotation {
                iscrowd: crowd(id),
                ..Default::default()
            })
        };
        for (dt_ids, gt_ids) in [
            (vec![4, 0, 5, 1, 6], vec![2, 4, 1, 5, 0]),
            (vec![0, 4, 3, 1], vec![5, 2, 3, 0]),
        ] {
            let got = COCOeval::compute_segm_iou_static(
                |id| Some((mask(id)?, flags(id))),
                mask,
                &dt_ids,
                &gt_ids,
                EvalMode::Coco,
            );
            assert_eq!(got.len(), dt_ids.len() * gt_ids.len());
            for (i, &d) in dt_ids.iter().enumerate() {
                for (j, &g) in gt_ids.iter().enumerate() {
                    let pair = mask(d)
                        .and_then(MaskView::into_rle)
                        .zip(mask(g).and_then(MaskView::into_rle));
                    let want = pair.map_or(0.0, |(d, g)| {
                        sim::mask_iou(&[d], &[g], &[crowd(gt_ids[j])])[0][0]
                    });
                    assert_eq!(
                        got[i * gt_ids.len() + j],
                        want,
                        "detection {d}, ground truth {g}"
                    );
                }
            }
        }
    }
}
