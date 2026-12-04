//! `StreamingEval`: updates in any batching reach the numbers one batch
//! `COCOeval` reaches, and each update fixes up its ground truth the way a
//! batch run does (ids, missing areas, image dims).

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Dataset, Image, Segmentation};
use hotcoco::{COCO, COCOeval, EvalMode, Params, StreamingEval};

use crate::support::{
    AnnExt, ann, assert_close, cat, dataset, det, det_box_without_id, gt_box, image_with_dims, img,
    keypoint_datasets, numbered_cat, rect_mask, segm_datasets, square, stats, tie_heavy_datasets,
};

// ---------------------------------------------------------------------------
// Streaming evaluation: `StreamingEval::update`/`finalize` must give
// `accumulate()` the same input `COCOeval::evaluate()` does, one image at a
// time and in any order. The unit tests in `detection/streaming.rs` compare
// the lean cells directly; these compare what a user sees — accumulated
// arrays, stats, slices, comparisons — across geometries and modes.
// `tie_heavy_datasets()` is reused because tie order is where a wrong pair
// order would show, and a fixture without ties could not tell.
// ---------------------------------------------------------------------------

/// Stream the datasets behind `batch` — images in **reverse** id order, so
/// the layout `finalize()` produces is never the arrival order — under the
/// same `params` and mode, then assert `accumulate()` + `summarize()` give
/// bit-identical arrays, stats, and per-class results on both. Returns the
/// pair for further checks.
fn assert_streams_like_batch(
    gt_ds: &Dataset,
    dt_ds: &Dataset,
    mut batch: COCOeval,
) -> (COCOeval, COCOeval) {
    batch.evaluate().expect("evaluable inputs");
    let mut streamed = stream_datasets(gt_ds, dt_ds, batch.params.clone(), batch.eval_mode);

    batch.accumulate();
    streamed.accumulate();
    batch.summarize();
    streamed.summarize();

    let a = batch.accumulated().expect("batch accumulated");
    let b = streamed.accumulated().expect("streamed accumulated");
    assert_eq!(
        (a.shape.t, a.shape.r, a.shape.k, a.shape.a, a.shape.m),
        (b.shape.t, b.shape.r, b.shape.k, b.shape.a, b.shape.m),
        "accumulated shapes differ"
    );
    assert_eq!(a.precision, b.precision, "precision arrays differ");
    assert_eq!(a.recall, b.recall, "recall arrays differ");
    assert_eq!(a.scores, b.scores, "score arrays differ");
    assert_eq!(a.ap_all_points, b.ap_all_points, "ap_all_points differ");
    assert_eq!(batch.stats(), streamed.stats(), "summary stats differ");
    assert_eq!(
        batch.get_results(None, true),
        streamed.get_results(None, true),
        "per-class results differ"
    );
    (batch, streamed)
}

/// Stream `gt_ds`/`dt_ds` into a `StreamingEval`: images in reverse id
/// order, three to an `update()`, so no batch matches the final layout. Each
/// batch's annotations come from the dataset's own index.
fn stream_datasets(
    gt_ds: &Dataset,
    dt_ds: &Dataset,
    params: hotcoco::Params,
    mode: hotcoco::EvalMode,
) -> COCOeval {
    let (gt, dt) = (
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
    );
    let anns_of = |coco: &COCO, ids: &[u64]| -> Vec<Annotation> {
        coco.load_anns(&coco.get_ann_ids(ids, &[], None, None))
            .into_iter()
            .cloned()
            .collect()
    };
    let mut streaming = hotcoco::StreamingEval::new(params, mode, gt_ds.categories.clone())
        .expect("mode is supported");
    let mut images = gt_ds.images.clone();
    images.sort_by_key(|img| std::cmp::Reverse(img.id));
    for batch in images.chunks(3) {
        let ids: Vec<u64> = batch.iter().map(|img| img.id).collect();
        streaming
            .update(batch.to_vec(), anns_of(&gt, &ids), anns_of(&dt, &ids))
            .expect("scores are finite");
    }
    streaming.finalize()
}

/// Also covers what a streamed evaluator supports beyond `summarize()`:
/// `slice_by` and `compare` read the lean cells and `params.img_ids`, both
/// of which `finalize()` fills, and agree with the batch evaluator.
#[test]
fn streaming_matches_batch_on_tie_heavy_bbox() {
    let (gt_ds, dt_ds) = tie_heavy_datasets();
    let batch = COCOeval::new(
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
        IouType::Bbox,
    );
    let (batch, streamed) = assert_streams_like_batch(&gt_ds, &dt_ds, batch);

    let img_ids: Vec<u64> = gt_ds.images.iter().map(|i| i.id).collect();
    let (first, rest) = img_ids.split_at(img_ids.len() / 2);
    let slices = || {
        HashMap::from([
            ("first".to_string(), first.to_vec()),
            ("rest".to_string(), rest.to_vec()),
        ])
    };
    // `slices` comes back in hash-map order, so compare it by name.
    let by_name = |r: hotcoco::SlicedResults| {
        let mut out: Vec<(String, usize, _, _)> = std::iter::once(r.overall)
            .chain(r.slices)
            .map(|s| (s.name, s.num_images, s.metrics, s.delta))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    assert_eq!(
        by_name(batch.slice_by(slices()).unwrap()),
        by_name(streamed.slice_by(slices()).unwrap()),
        "slice_by differs between batch and streamed"
    );

    let opts = hotcoco::CompareOpts::default();
    assert_eq!(
        format!("{:?}", hotcoco::compare(&batch, &batch, &opts).unwrap()),
        format!("{:?}", hotcoco::compare(&batch, &streamed, &opts).unwrap()),
        "compare(batch, streamed) must read as compare(batch, batch)"
    );
}

/// LVIS federated filtering is read off each `Image` as it arrives: a
/// confirmed-negative category scores unmatched detections as false
/// positives, a not-exhaustive one ignores them, and a category with no
/// ground truth and no label in an image is dropped from that image.
#[test]
fn streaming_matches_batch_on_lvis_federated_categories() {
    let categories = vec![cat(1, "a"), cat(2, "b")];
    let images = vec![
        Image {
            neg_category_ids: vec![2],
            ..img(1)
        },
        Image {
            not_exhaustive_category_ids: vec![1],
            ..img(2)
        },
        img(3),
    ];
    let gts = vec![
        ann(1, [10.0, 10.0, 50.0, 50.0]).in_img(1).in_cat(1),
        ann(2, [10.0, 10.0, 50.0, 50.0]).in_img(2).in_cat(1),
    ];
    let dts = vec![
        // TP against gt 1.
        det(101, [12.0, 12.0, 50.0, 50.0], 0.9).in_img(1).in_cat(1),
        // No GT for cat 2 in image 1, but neg_category_ids confirms it
        // absent: scored as a false positive.
        det(102, [200.0, 200.0, 50.0, 50.0], 0.8)
            .in_img(1)
            .in_cat(2),
        // Unmatched against gt 2, but cat 1 is not_exhaustive in image 2:
        // ignored rather than a false positive.
        det(103, [300.0, 300.0, 50.0, 50.0], 0.7)
            .in_img(2)
            .in_cat(1),
        // No GT for cat 2 anywhere and image 3 confirms nothing: dropped.
        det(104, [50.0, 50.0, 50.0, 50.0], 0.6).in_img(3).in_cat(2),
    ];
    let gt_ds = dataset(images.clone(), categories.clone(), gts);
    let dt_ds = dataset(images, categories, dts);

    let batch = COCOeval::new_lvis(
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
        IouType::Bbox,
    );
    assert_streams_like_batch(&gt_ds, &dt_ds, batch);
}

/// Segm goes through the per-image RLE cache `evaluate()` prepares; the
/// one-image run must prepare its own.
#[test]
fn streaming_matches_batch_on_segm() {
    let (mut gt_ds, mut dt_ds) = segm_datasets();
    // A second image, so the per-batch RLE cache has more than one raster.
    gt_ds.images.push(img(2));
    dt_ds.images.push(img(2));
    gt_ds.annotations.push(
        ann(3, [100.0, 100.0, 40.0, 40.0])
            .in_img(2)
            .mask(rect_mask(640, 640, 100, 100, 40, 40)),
    );
    dt_ds.annotations.push(
        det(103, [100.0, 100.0, 40.0, 40.0], 0.7)
            .in_img(2)
            .mask(rect_mask(640, 640, 100, 100, 30, 40))
            .with_area(1200.0),
    );
    let batch = COCOeval::new(
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
        IouType::Segm,
    );
    assert_streams_like_batch(&gt_ds, &dt_ds, batch);
}

#[test]
fn streaming_matches_batch_on_keypoints() {
    let (gt_ds, dt_ds) = keypoint_datasets(2);
    let batch = COCOeval::new(
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
        IouType::Keypoints,
    );
    assert_streams_like_batch(&gt_ds, &dt_ds, batch);
}

#[test]
fn streaming_segm_update_errors_on_dimensionless_image() {
    let mut se = StreamingEval::new(
        Params::new(IouType::Segm),
        EvalMode::Coco,
        vec![numbered_cat(1)],
    )
    .unwrap();
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 50.0)]);
    let gt = Annotation {
        segmentation: Some(poly.clone()),
        ..gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0])
    };
    let dt = Annotation {
        segmentation: Some(poly),
        ..det_box_without_id(1, 1, [10.0, 10.0, 50.0, 50.0], 0.9)
    };

    let err = se
        .update(
            vec![image_with_dims(1, None)],
            vec![gt.clone()],
            vec![dt.clone()],
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("height"), "{err}");

    // The same batch with dims is a perfect match.
    se.update(
        vec![image_with_dims(1, Some((100, 100)))],
        vec![gt],
        vec![dt],
    )
    .unwrap();
    let mut ev = se.finalize();
    ev.accumulate();
    ev.summarize();
    assert_close(ev.stats().unwrap()[0], 1.0);
}

// ---------------------------------------------------------------------------
// Streaming ground truth: ids assigned, area derived
// ---------------------------------------------------------------------------

/// Targets from a data loader carry no `id`. Every ground truth then shared
/// id 0, and the id index resolved all of them to the batch's last annotation
/// — possibly in another image and category. Here image 1's only GT is a
/// `[0, 0, 10, 10]` box in category 1 and image 2's is `[100, 100, 10, 10]`
/// in category 3; before the fix image 1's detection was scored against image
/// 2's box and missed.
#[test]
fn streaming_update_assigns_gt_ids() {
    let cats = vec![numbered_cat(1), numbered_cat(3)];
    let images = vec![
        image_with_dims(1, Some((200, 200))),
        image_with_dims(2, Some((200, 200))),
    ];
    let gts = vec![
        Annotation {
            id: 0,
            area: None,
            ..gt_box(0, 1, 1, [0.0, 0.0, 10.0, 10.0])
        },
        Annotation {
            id: 0,
            area: None,
            ..gt_box(0, 2, 3, [100.0, 100.0, 10.0, 10.0])
        },
    ];
    let dts = vec![
        det_box_without_id(1, 1, [0.0, 0.0, 10.0, 10.0], 0.9),
        det_box_without_id(2, 3, [100.0, 100.0, 10.0, 10.0], 0.8),
    ];

    let mut se =
        StreamingEval::new(Params::new(IouType::Bbox), EvalMode::Coco, cats.clone()).unwrap();
    se.update(images.clone(), gts.clone(), dts.clone()).unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();

    // The batch path with proper ids and areas is the reference.
    let gt_coco = COCO::from_dataset(Dataset {
        images,
        annotations: vec![
            gt_box(1, 1, 1, [0.0, 0.0, 10.0, 10.0]),
            gt_box(2, 2, 3, [100.0, 100.0, 10.0, 10.0]),
        ],
        categories: cats,
        ..Default::default()
    });
    let dt_coco = gt_coco.load_res_anns(dts).unwrap();
    let batch = stats(&mut COCOeval::new(gt_coco, dt_coco, IouType::Bbox));

    assert_eq!(streamed.stats().unwrap(), batch.as_slice());
    assert_close(batch[0], 1.0);
}

/// Ground truth without `area` was read as area 0 by the matcher, so every
/// object landed in `small` while its detection (area derived as `w × h`)
/// landed where it belonged: APm/APl went to -1 and APs counted everything.
#[test]
fn streaming_update_derives_missing_gt_area_from_bbox() {
    // A 60×60 box: medium (32² ≤ area < 96²).
    let bbox = [10.0, 10.0, 60.0, 60.0];
    let images = vec![image_with_dims(1, Some((200, 200)))];
    let gt_no_area = Annotation {
        area: None,
        ..gt_box(1, 1, 1, bbox)
    };
    let dts = vec![det_box_without_id(1, 1, bbox, 0.9)];

    let mut se = StreamingEval::new(
        Params::new(IouType::Bbox),
        EvalMode::Coco,
        vec![numbered_cat(1)],
    )
    .unwrap();
    se.update(images.clone(), vec![gt_no_area], dts.clone())
        .unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();
    let s = streamed.stats().unwrap();

    // AP, APs, APm, APl at indices 0, 3, 4, 5.
    assert_close(s[0], 1.0);
    assert_eq!(s[3], -1.0, "no small ground truth: APs is not computed");
    assert_close(s[4], 1.0);
    assert_eq!(s[5], -1.0, "no large ground truth: APl is not computed");
}

/// Segm streaming derives an area-less polygon's area from its mask, and the
/// IoUs from the same mask: the batch rasterizes each such polygon once and
/// keeps the RLE. The triangle's box is `large` and its mask `medium`, so a
/// box-derived area, or a mask lost between the two uses, would show up here.
#[test]
fn streaming_segm_derives_area_from_the_mask_it_matches_on() {
    let tri = vec![10.0, 10.0, 110.0, 10.0, 10.0, 110.0];
    let bbox = [10.0, 10.0, 100.0, 100.0];
    let poly = Segmentation::Polygon(vec![tri.clone()]);
    let images = vec![image_with_dims(1, Some((200, 200)))];
    let gt = Annotation {
        area: None,
        segmentation: Some(poly.clone()),
        ..gt_box(1, 1, 1, bbox)
    };
    let dt = Annotation {
        segmentation: Some(poly),
        ..det_box_without_id(1, 1, bbox, 0.9)
    };

    let mut se = StreamingEval::new(
        Params::new(IouType::Segm),
        EvalMode::Coco,
        vec![numbered_cat(1)],
    )
    .unwrap();
    se.update(images.clone(), vec![gt.clone()], vec![dt.clone()])
        .unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();

    let mask_area = hotcoco::mask::area(&hotcoco::mask::fr_poly(&tri, 200, 200).unwrap()) as f64;
    let gt_coco = COCO::from_dataset(Dataset {
        images,
        annotations: vec![Annotation {
            area: Some(mask_area),
            ..gt
        }],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    let dt_coco = gt_coco.load_res_anns(vec![dt]).unwrap();
    let batch = stats(&mut COCOeval::new(gt_coco, dt_coco, IouType::Segm));

    assert_eq!(streamed.stats().unwrap(), batch.as_slice());
    assert_close(batch[4], 1.0);
    assert_eq!(batch[5], -1.0, "the mask is medium, not large");
}
