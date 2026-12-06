//! The gate for [`DetectionEval`]: whatever way its input arrives (one
//! update, batches in any order, columns, merged shards, a restored state), its
//! report is `COCOeval`'s over the same data, bit for bit.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use hotcoco::error::Error;
use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{
    BoxDetections, BoxFormat, COCO, COCOeval, DetectionEval, EvalMode, EvalReport, Predictions,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Ground truth with what changes matching: crowd regions, objects in every
/// area range, an image with no annotations, two categories with none, and
/// LVIS frequencies and image lists, so the same data serves both protocols.
fn ground_truth(seed: u64) -> COCO {
    let mut rng = StdRng::seed_from_u64(seed);
    let images: Vec<Image> = (1..=40)
        .map(|id| Image {
            id,
            width: 640,
            height: 480,
            neg_category_ids: if id % 5 == 0 { vec![6] } else { vec![] },
            not_exhaustive_category_ids: if id % 7 == 0 { vec![2] } else { vec![] },
            ..Default::default()
        })
        .collect();
    let categories: Vec<Category> = (1..=7)
        .map(|id| Category {
            id,
            name: format!("c{id}"),
            frequency: Some(["r", "c", "f"][id as usize % 3].into()),
            ..Default::default()
        })
        .collect();
    let mut annotations = Vec::new();
    for img in 1..=39u64 {
        for _ in 0..rng.random_range(0..9) {
            let (w, h) = (rng.random_range(4.0..300.0), rng.random_range(4.0..300.0));
            let (x, y) = (rng.random_range(0.0..300.0), rng.random_range(0.0..180.0));
            annotations.push(Annotation {
                id: annotations.len() as u64 + 1,
                image_id: img,
                category_id: rng.random_range(1..=5),
                bbox: Some([x, y, w, h]),
                area: Some(w * h),
                iscrowd: rng.random_bool(0.05),
                ..Default::default()
            });
        }
    }
    COCO::from_dataset(Dataset {
        images,
        annotations,
        categories,
        ..Default::default()
    })
}

/// Box detections: mostly jittered ground-truth boxes, some noise, scores
/// from a few values so ties are common, and a few on an image the ground
/// truth lacks.
fn detections(gt: &COCO, seed: u64, n: usize) -> Vec<Annotation> {
    let mut rng = StdRng::seed_from_u64(seed);
    let anns = &gt.dataset.annotations;
    (0..n)
        .map(|_| {
            let (image_id, category_id, bbox) = if rng.random_bool(0.6) {
                let a = &anns[rng.random_range(0..anns.len())];
                let b = a.bbox.unwrap();
                let bbox = std::array::from_fn(|k| b[k] * rng.random_range(0.85..1.15));
                let cat = if rng.random_bool(0.9) {
                    a.category_id
                } else {
                    rng.random_range(1..=7)
                };
                (a.image_id, cat, bbox)
            } else {
                let image_id = if rng.random_bool(0.02) {
                    999
                } else {
                    rng.random_range(1..=40)
                };
                let (w, h) = (rng.random_range(2.0..200.0), rng.random_range(2.0..200.0));
                let bbox = [
                    rng.random_range(0.0..400.0),
                    rng.random_range(0.0..300.0),
                    w,
                    h,
                ];
                (image_id, rng.random_range(1..=7), bbox)
            };
            Annotation {
                image_id,
                category_id,
                bbox: Some(bbox),
                score: Some(f64::from(rng.random_range(0..12u8)) / 11.0),
                ..Default::default()
            }
        })
        .collect()
}

fn batch_report(gt: COCO, dets: Vec<Annotation>, iou_type: IouType, mode: EvalMode) -> EvalReport {
    let dt = gt.load_res_anns(dets).unwrap();
    let mut ev = match mode {
        EvalMode::Coco => COCOeval::new(gt, dt, iou_type),
        EvalMode::Lvis => COCOeval::new_lvis(gt, dt, iou_type),
        EvalMode::OpenImages => unreachable!(),
    };
    ev.evaluate().unwrap();
    ev.accumulate();
    ev.summarize_lines();
    ev.report().unwrap()
}

fn native(iou_type: IouType, mode: EvalMode) -> DetectionEval {
    DetectionEval::new(mode.default_params(iou_type), mode, None).unwrap()
}

/// Every field but the version, which both share anyway.
fn assert_same_report(got: &EvalReport, want: &EvalReport) {
    assert_eq!(
        serde_json::to_value(got).unwrap(),
        serde_json::to_value(want).unwrap()
    );
}

/// `gt` cut into datasets of the images in each of `chunks`, each with
/// every category: `filter` keeps only the categories its annotations use.
fn split(gt: &COCO, chunks: &[Vec<u64>]) -> Vec<Arc<COCO>> {
    chunks
        .iter()
        .map(|ids| {
            let mut part = gt.filter(None, Some(ids), None, false);
            part.categories.clone_from(&gt.dataset.categories);
            Arc::new(COCO::from_dataset(part))
        })
        .collect()
}

fn on_images(dets: &[Annotation], ids: &[u64]) -> Predictions {
    Predictions::from_records(
        dets.iter()
            .filter(|d| ids.contains(&d.image_id))
            .cloned()
            .collect(),
    )
    .unwrap()
}

#[test]
fn one_update_is_cocoeval() {
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        for seed in 0..3 {
            let gt = ground_truth(seed);
            let dets = detections(&gt, seed + 100, 500);
            let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, mode);
            let mut ev = native(IouType::Bbox, mode);
            let warnings = ev
                .update(&Arc::new(gt), &Predictions::from_records(dets).unwrap())
                .unwrap();
            assert!(
                warnings.iter().any(|w| w.contains("image_id 999")),
                "{warnings:?}"
            );
            assert_same_report(&ev.compute().unwrap(), &want);
        }
    }
}

#[test]
fn batches_in_any_order_are_one_update() {
    let gt = ground_truth(7);
    let dets = detections(&gt, 8, 600);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let chunks: Vec<Vec<u64>> = vec![(1..=13).collect(), (14..=27).collect(), (28..=40).collect()];
    let parts = split(&gt, &chunks);
    for order in [[0, 1, 2], [2, 0, 1]] {
        let mut ev = native(IouType::Bbox, EvalMode::Coco);
        for i in order {
            ev.update(&parts[i], &on_images(&dets, &chunks[i])).unwrap();
        }
        assert_same_report(&ev.compute().unwrap(), &want);
    }
}

#[test]
fn box_columns_are_the_records() {
    let gt = ground_truth(3);
    let dets = detections(&gt, 4, 400);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let columns = BoxDetections {
        image_ids: dets.iter().map(|d| d.image_id).collect(),
        category_ids: dets.iter().map(|d| d.category_id).collect(),
        boxes: dets
            .iter()
            .map(|d| {
                let [x, y, w, h] = d.bbox.unwrap();
                [x, y, x + w, y + h]
            })
            .collect(),
        scores: dets.iter().map(|d| d.score.unwrap()).collect(),
    };
    let pred = Predictions::from_boxes(columns, BoxFormat::Xyxy).unwrap();
    let mut ev = native(IouType::Bbox, EvalMode::Coco);
    ev.update(&Arc::new(gt), &pred).unwrap();
    let got = ev.compute().unwrap();
    // Corners and back round each coordinate, so the boxes are not
    // bit-identical: compare to the batch run over the same rounded boxes.
    let rounded: Vec<Annotation> = pred.records().into_owned();
    let want_rounded = batch_report(ground_truth(3), rounded, IouType::Bbox, EvalMode::Coco);
    assert_same_report(&got, &want_rounded);
    let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() < 1e-9,
        (a, b) => a == b,
    };
    for (k, v) in &want.metrics {
        assert!(close(got.metrics[k], *v), "{k}");
    }
}

/// Polygon ground truth and RLE detections, the segm kinds `load_res` and
/// the area fill each treat their own way.
#[test]
fn a_segm_update_is_cocoeval() {
    let mut rng = StdRng::seed_from_u64(11);
    let (h, w) = (48u32, 64u32);
    let rect = |rng: &mut StdRng| {
        let (x, y) = (rng.random_range(0..40u32), rng.random_range(0..30u32));
        let (bw, bh) = (rng.random_range(3..24u32), rng.random_range(3..18u32));
        (x, y, bw, bh)
    };
    let mut annotations = Vec::new();
    let mut dets = Vec::new();
    let rle_of = |(x, y, bw, bh): (u32, u32, u32, u32)| {
        let mut mask = vec![0u8; (h * w) as usize];
        for col in x..(x + bw).min(w) {
            for row in y..(y + bh).min(h) {
                mask[(col * h + row) as usize] = 1;
            }
        }
        let rle = hotcoco::mask::encode(&mask, h, w).unwrap();
        Segmentation::CompressedRle {
            size: [h, w],
            counts: hotcoco::mask::rle_to_string(&rle),
        }
    };
    for img in 1..=6u64 {
        for _ in 0..rng.random_range(1..5) {
            let (x, y, bw, bh) = rect(&mut rng);
            let (x0, y0, x1, y1) = (x as f64, y as f64, (x + bw) as f64, (y + bh) as f64);
            let category_id = rng.random_range(1..=2);
            annotations.push(Annotation {
                id: annotations.len() as u64 + 1,
                image_id: img,
                category_id,
                segmentation: Some(Segmentation::Polygon(vec![vec![
                    x0, y0, x1, y0, x1, y1, x0, y1,
                ]])),
                bbox: Some([x0, y0, bw as f64, bh as f64]),
                ..Default::default()
            });
            // Most objects are found, a pixel or two off.
            if rng.random_bool(0.8) {
                let shifted = (
                    x + rng.random_range(0..2),
                    y + rng.random_range(0..2),
                    bw,
                    bh,
                );
                dets.push(Annotation {
                    image_id: img,
                    category_id,
                    segmentation: Some(rle_of(shifted)),
                    score: Some(rng.random_range(0.0..1.0)),
                    ..Default::default()
                });
            }
        }
        for _ in 0..rng.random_range(0..3) {
            dets.push(Annotation {
                image_id: img,
                category_id: rng.random_range(1..=2),
                segmentation: Some(rle_of(rect(&mut rng))),
                score: Some(rng.random_range(0.0..1.0)),
                ..Default::default()
            });
        }
    }
    let gt = COCO::from_dataset(Dataset {
        images: (1..=6)
            .map(|id| Image {
                id,
                height: h,
                width: w,
                ..Default::default()
            })
            .collect(),
        annotations,
        categories: (1..=2)
            .map(|id| Category {
                id,
                name: format!("c{id}"),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    let want = batch_report(gt.clone(), dets.clone(), IouType::Segm, EvalMode::Coco);
    assert!(want.metrics["AP"].unwrap() > 0.2, "{:?}", want.metrics);
    let mut ev = native(IouType::Segm, EvalMode::Coco);
    ev.update(&Arc::new(gt), &Predictions::from_records(dets).unwrap())
        .unwrap();
    assert_same_report(&ev.compute().unwrap(), &want);
}

/// With no categories anywhere, the labels seen are the categories, named
/// by id, and a label first seen in a later batch joins them: the run equals
/// one given every category up front.
#[test]
fn inferred_categories_grow_with_the_labels_seen() {
    let mut gt = ground_truth(5);
    // Labels 3 to 5 appear only from image 21 on.
    for ann in &mut gt.dataset.annotations {
        if ann.image_id <= 20 && ann.category_id > 2 {
            ann.category_id = 1;
        }
    }
    gt.dataset.categories.clear();
    gt.create_index();
    let dets: Vec<Annotation> = detections(&gt, 6, 300)
        .into_iter()
        .filter(|d| d.image_id <= 40 && (d.image_id > 20 || d.category_id <= 2))
        .collect();
    let chunks: Vec<Vec<u64>> = vec![(1..=20).collect(), (21..=40).collect()];
    let parts = split(&gt, &chunks);

    let mut inferred = native(IouType::Bbox, EvalMode::Coco);
    inferred
        .update(&parts[0], &on_images(&dets, &chunks[0]))
        .unwrap();
    assert_eq!(inferred.categories().unwrap().len(), 2);
    inferred
        .update(&parts[1], &on_images(&dets, &chunks[1]))
        .unwrap();
    let seen = inferred.categories().unwrap();
    assert!(seen.iter().all(|c| c.name == format!("cat_{}", c.id)));

    let mut given = DetectionEval::new(
        EvalMode::Coco.default_params(IouType::Bbox),
        EvalMode::Coco,
        Some(seen.to_vec()),
    )
    .unwrap();
    given
        .update(&Arc::new(gt), &Predictions::from_records(dets).unwrap())
        .unwrap();
    assert_same_report(&inferred.compute().unwrap(), &given.compute().unwrap());
}

#[test]
fn a_label_outside_the_fixed_categories_is_refused_and_changes_nothing() {
    let gt = ground_truth(2);
    let dets = detections(&gt, 3, 200);
    let chunks: Vec<Vec<u64>> = vec![(1..=20).collect(), (21..=40).collect()];
    let parts = split(&gt, &chunks);
    let mut ev = native(IouType::Bbox, EvalMode::Coco);
    ev.update(&parts[0], &on_images(&dets, &chunks[0])).unwrap();
    let before = ev.compute().unwrap();

    let mut stray: Vec<Annotation> = dets
        .iter()
        .filter(|d| chunks[1].contains(&d.image_id))
        .cloned()
        .collect();
    stray[0].category_id = 77;
    let err = ev
        .update(&parts[1], &Predictions::from_records(stray).unwrap())
        .unwrap_err();
    assert!(
        matches!(err, Error::UnknownCategoryIds(ref ids) if ids == &[77]),
        "{err:?}"
    );
    assert_same_report(&ev.compute().unwrap(), &before);
}

#[test]
fn compute_before_an_update_is_a_call_order_error() {
    let ev = native(IouType::Bbox, EvalMode::Coco);
    assert!(matches!(ev.compute(), Err(Error::InvalidState(_))));
    let given = DetectionEval::new(
        EvalMode::Coco.default_params(IouType::Bbox),
        EvalMode::Coco,
        Some(vec![]),
    )
    .unwrap();
    assert!(matches!(given.compute(), Err(Error::InvalidState(_))));
}

#[test]
fn merged_shards_and_restored_states_are_one_run() {
    let gt = ground_truth(9);
    let dets = detections(&gt, 10, 500);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let chunks: Vec<Vec<u64>> = vec![(1..=20).collect(), (21..=40).collect()];
    let parts = split(&gt, &chunks);
    let shard = |i: usize| {
        let mut ev = native(IouType::Bbox, EvalMode::Coco);
        ev.update(&parts[i], &on_images(&dets, &chunks[i])).unwrap();
        ev
    };
    let mut merged = shard(0);
    merged.merge(shard(1)).unwrap();
    assert_same_report(&merged.compute().unwrap(), &want);

    // A shard that saw nothing merges either way.
    let mut empty = native(IouType::Bbox, EvalMode::Coco);
    empty.merge(merged.clone()).unwrap();
    assert_same_report(&empty.compute().unwrap(), &want);
    merged.merge(native(IouType::Bbox, EvalMode::Coco)).unwrap();
    assert_same_report(&merged.compute().unwrap(), &want);

    // Bytes restore the same run, and an unused evaluator restores unused.
    let restored = DetectionEval::from_bytes(&merged.to_bytes()).unwrap();
    assert_same_report(&restored.compute().unwrap(), &want);
    let blank =
        DetectionEval::from_bytes(&native(IouType::Bbox, EvalMode::Coco).to_bytes()).unwrap();
    assert!(blank.categories().is_none());
    assert!(matches!(blank.compute(), Err(Error::InvalidState(_))));
    assert!(DetectionEval::from_bytes(b"HCSEnot a state").is_err());

    // Different configurations do not merge.
    let mut other = native(IouType::Bbox, EvalMode::Coco);
    let mut params = EvalMode::Coco.default_params(IouType::Bbox);
    params.max_dets = vec![1, 10, 50];
    let mismatched = DetectionEval::new(params, EvalMode::Coco, None).unwrap();
    assert!(other.merge(mismatched).is_err());
}

#[test]
fn inferred_shards_join_their_labels() {
    let mut gt = ground_truth(12);
    gt.dataset.categories.clear();
    gt.create_index();
    let dets: Vec<Annotation> = detections(&gt, 13, 400)
        .into_iter()
        .filter(|d| d.image_id <= 40)
        .collect();
    let chunks: Vec<Vec<u64>> = vec![(1..=20).collect(), (21..=40).collect()];
    let parts = split(&gt, &chunks);
    let shard = |i: usize| {
        let mut ev = native(IouType::Bbox, EvalMode::Coco);
        ev.update(&parts[i], &on_images(&dets, &chunks[i])).unwrap();
        ev
    };
    let mut merged = shard(0);
    merged.merge(shard(1)).unwrap();
    let mut whole = native(IouType::Bbox, EvalMode::Coco);
    whole
        .update(&Arc::new(gt), &Predictions::from_records(dets).unwrap())
        .unwrap();
    assert_same_report(&merged.compute().unwrap(), &whole.compute().unwrap());
}

#[test]
fn compute_leaves_the_evaluator_open_to_updates() {
    let gt = ground_truth(14);
    let dets = detections(&gt, 15, 300);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let chunks: Vec<Vec<u64>> = vec![(1..=20).collect(), (21..=40).collect()];
    let parts = split(&gt, &chunks);
    let mut ev = native(IouType::Bbox, EvalMode::Coco);
    ev.update(&parts[0], &on_images(&dets, &chunks[0])).unwrap();
    ev.compute().unwrap();
    ev.update(&parts[1], &on_images(&dets, &chunks[1])).unwrap();
    assert_same_report(&ev.compute().unwrap(), &want);
}

#[test]
fn open_images_is_refused_for_now() {
    let err = DetectionEval::new(
        EvalMode::OpenImages.default_params(IouType::Bbox),
        EvalMode::OpenImages,
        None,
    )
    .err()
    .unwrap();
    assert!(matches!(err, Error::InvalidInput(_)));
}

// --- update_images: a batch given image by image -----------------------------

use hotcoco::data::{self, ObjectColumns};
use hotcoco::detection::ImageUpdate;

/// One image's ground truth and predictions as columns that carry no image
/// ids, the way a validation loop has them.
fn bare_items(gt: &COCO, dets: &[Annotation]) -> Vec<(data::Annotations, data::Predictions)> {
    (gt.dataset.images.iter())
        .map(|image| {
            let rows: Vec<&Annotation> = (gt.dataset.annotations.iter())
                .filter(|a| a.image_id == image.id)
                .collect();
            let truth = ObjectColumns::new(rows.iter().map(|a| a.category_id).collect())
                .boxes(
                    rows.iter().map(|a| a.bbox.unwrap()).collect(),
                    BoxFormat::Xywh,
                )
                .crowd(rows.iter().map(|a| a.iscrowd).collect())
                .areas(rows.iter().map(|a| a.area.unwrap()).collect());
            let rows: Vec<&Annotation> = dets.iter().filter(|d| d.image_id == image.id).collect();
            let pred = ObjectColumns::new(rows.iter().map(|d| d.category_id).collect())
                .boxes(
                    rows.iter().map(|d| d.bbox.unwrap()).collect(),
                    BoxFormat::Xywh,
                )
                .scores(rows.iter().map(|d| d.score.unwrap()).collect());
            (
                data::Annotations::from_columns(truth).unwrap(),
                data::Predictions::from_columns(pred).unwrap(),
            )
        })
        .collect()
}

fn with_categories(gt: &COCO, mode: EvalMode) -> DetectionEval {
    let categories = Some(gt.dataset.categories.clone());
    DetectionEval::new(mode.default_params(IouType::Bbox), mode, categories).unwrap()
}

fn feed(ev: &mut DetectionEval, items: &[(data::Annotations, data::Predictions)], size: usize) {
    for batch in items.chunks(size) {
        let updates: Vec<ImageUpdate<'_>> = (batch.iter())
            .map(|(gt, pred)| ImageUpdate::new(gt, pred))
            .collect();
        assert_eq!(
            ev.update_images(&updates, None).unwrap(),
            Vec::<String>::new()
        );
    }
}

fn on_known_images(gt: &COCO, seed: u64, n: usize) -> Vec<Annotation> {
    let mut dets = detections(gt, seed, n);
    dets.retain(|d| d.image_id <= 40);
    dets
}

#[test]
fn images_given_one_by_one_are_the_whole_dataset() {
    let gt = ground_truth(21);
    let dets = on_known_images(&gt, 22, 600);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let items = bare_items(&gt, &dets);
    for size in [1, 7, 40] {
        let mut ev = with_categories(&gt, EvalMode::Coco);
        feed(&mut ev, &items, size);
        assert_same_report(&ev.compute().unwrap(), &want);
    }
}

#[test]
fn images_given_with_their_facts_are_the_whole_dataset_in_both_protocols() {
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        let gt = ground_truth(23);
        let dets = on_known_images(&gt, 24, 600);
        let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, mode);
        let dataset = data::Dataset::from_records(gt.dataset.clone()).unwrap();
        let items = bare_items(&gt, &dets);
        let mut ev = native(IouType::Bbox, mode);
        // Last batch first: the images carry their ids, so order is free.
        for (at, batch) in items.chunks(9).enumerate().rev() {
            let updates: Vec<ImageUpdate<'_>> = (batch.iter().enumerate())
                .map(|(i, (gt, pred))| {
                    ImageUpdate::new(gt, pred).image(&dataset.images()[at * 9 + i])
                })
                .collect();
            ev.update_images(&updates, Some(dataset.classes())).unwrap();
        }
        assert_same_report(&ev.compute().unwrap(), &want);
    }
}

/// A bare item cannot carry an image's two LVIS lists. Evaluated as if both
/// were empty it gave a different report with nothing to say so.
#[test]
fn an_lvis_item_that_is_not_an_image_is_refused() {
    let mut gt = ground_truth(25);
    let dets = on_known_images(&gt, 26, 600);
    let items = bare_items(&gt, &dets);
    let dataset = data::Dataset::from_records(gt.dataset.clone()).unwrap();
    let mut ev = with_categories(&gt, EvalMode::Lvis);
    let bare: Vec<ImageUpdate<'_>> = (items.iter().take(8))
        .map(|(gt, pred)| ImageUpdate::new(gt, pred))
        .collect();
    let err = ev.update_images(&bare, None).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.starts_with("gt[0]: the LVIS protocol")
            && m.contains("pass Image items")),
        "{err}"
    );
    // One bare item among images, with rows or without, is refused too.
    let none = (data::Annotations::default(), data::Predictions::default());
    for (gt_rows, pred_rows) in [(&items[1].0, &items[1].1), (&none.0, &none.1)] {
        let mixed = [
            ImageUpdate::new(&items[0].0, &items[0].1).image(&dataset.images()[0]),
            ImageUpdate::new(gt_rows, pred_rows).image_id(2),
        ];
        let err = ev.update_images(&mixed, None).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.starts_with("gt[1]: the LVIS protocol")),
            "{err}"
        );
    }
    assert!(matches!(ev.compute(), Err(Error::InvalidState(_))));
    // The COCO protocol reads no lists and takes the same items.
    let mut coco = with_categories(&gt, EvalMode::Coco);
    coco.update_images(&bare, None).unwrap();

    // What was pinned before: the lists do change the numbers on this data.
    let with_lists = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Lvis);
    for image in &mut gt.dataset.images {
        image.neg_category_ids.clear();
        image.not_exhaustive_category_ids.clear();
    }
    gt.create_index();
    let without = batch_report(gt, dets, IouType::Bbox, EvalMode::Lvis);
    assert_ne!(
        serde_json::to_value(&without).unwrap(),
        serde_json::to_value(&with_lists).unwrap(),
    );
}

#[test]
fn counted_shards_merge_one_after_the_other() {
    let gt = ground_truth(27);
    let dets = on_known_images(&gt, 28, 600);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let items = bare_items(&gt, &dets);
    let shard = |range: std::ops::Range<usize>| {
        let mut ev = with_categories(&gt, EvalMode::Coco);
        feed(&mut ev, &items[range], 6);
        ev
    };
    // Three shards, each numbering its images from 1.
    let mut merged = shard(0..13);
    merged.merge(shard(13..14)).unwrap();
    merged.merge(shard(14..40)).unwrap();
    assert_same_report(&merged.compute().unwrap(), &want);

    // A merged evaluator keeps counting where the shards ended, and so does
    // one restored from bytes.
    let mut first = shard(0..10);
    first.merge(shard(10..25)).unwrap();
    let mut restored = DetectionEval::from_bytes(&first.to_bytes()).unwrap();
    feed(&mut restored, &items[25..], 4);
    assert_same_report(&restored.compute().unwrap(), &want);

    // Into an evaluator that has seen nothing.
    let mut empty = with_categories(&gt, EvalMode::Coco);
    empty.merge(restored).unwrap();
    feed(&mut empty, &[], 1);
    assert_same_report(&empty.compute().unwrap(), &want);
}

#[test]
fn counted_and_given_ids_do_not_mix() {
    let gt = ground_truth(29);
    let dets = on_known_images(&gt, 30, 300);
    let items = bare_items(&gt, &dets);
    let whole = Arc::new(gt.clone());
    let pred = Predictions::from_records(dets.clone()).unwrap();

    let mut counted = with_categories(&gt, EvalMode::Coco);
    feed(&mut counted, &items[..5], 5);
    let before = counted.to_bytes();
    assert!(matches!(
        counted.update(&whole, &pred),
        Err(Error::InvalidState(_))
    ));

    let mut given = with_categories(&gt, EvalMode::Coco);
    given.update(&whole, &pred).unwrap();
    let bare = [ImageUpdate::new(&items[0].0, &items[0].1)];
    assert!(matches!(
        given.update_images(&bare, None),
        Err(Error::InvalidState(_))
    ));

    let err = counted.merge(given.clone()).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidState(m) if m.contains("image_ids")),
        "{err}"
    );
    assert!(matches!(
        given.merge(counted.clone()),
        Err(Error::InvalidState(_))
    ));
    assert_eq!(counted.to_bytes(), before, "a refused call changes nothing");
}

#[test]
fn an_item_is_one_image_and_an_update_holds_it_once() {
    let gt = ground_truth(31);
    let on = |image: u64, n: usize| {
        data::Annotations::from_columns(ObjectColumns::new(vec![1; n]).image_ids(vec![image; n]))
            .unwrap()
    };
    let boxed = |columns: ObjectColumns| {
        let n = columns.labels.len();
        columns.boxes(vec![[0.0, 0.0, 1.0, 1.0]; n], BoxFormat::Xywh)
    };
    let on_boxed = |image: u64, n: usize| {
        let columns = boxed(ObjectColumns::new(vec![1; n]).image_ids(vec![image; n]));
        data::Annotations::from_columns(columns).unwrap()
    };
    let none = data::Predictions::default();
    let bare = data::Annotations::from_columns(boxed(ObjectColumns::new(vec![1]))).unwrap();
    let two = boxed(ObjectColumns::new(vec![1, 1]).image_ids(vec![1, 2]));
    let two = data::Annotations::from_columns(two).unwrap();
    let cases: [(&[&data::Annotations], &str); 3] = [
        (&[&two], "gt[0]: image_ids name images 1 and 2"),
        (
            &[&on_boxed(3, 1), &bare],
            "gt[1] and pred[1] carry no image_ids",
        ),
        (
            &[&on_boxed(3, 1), &on_boxed(3, 2)],
            "gt[0] and gt[1] are both image 3",
        ),
    ];
    for (items, message) in cases {
        let mut ev = with_categories(&gt, EvalMode::Coco);
        let updates: Vec<ImageUpdate<'_>> = (items.iter())
            .map(|gt| ImageUpdate::new(gt, &none))
            .collect();
        let err = ev.update_images(&updates, None).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains(message)),
            "{err}"
        );
    }
    // An item that gives ids and has no rows on either side names no image:
    // it is left out, with a warning.
    let mut ev = with_categories(&gt, EvalMode::Coco);
    let empty = on(3, 0);
    let third = on_boxed(3, 1);
    let updates = [
        ImageUpdate::new(&third, &none),
        ImageUpdate::new(&empty, &none),
    ];
    let warnings = ev.update_images(&updates, None).unwrap();
    assert!(
        warnings.len() == 1 && warnings[0].contains("gt[1]"),
        "{warnings:?}"
    );
    // And when it is the whole batch: the evaluator's images still go by id.
    let before = ev.to_bytes();
    let warnings = ev.update_images(&updates[1..], None).unwrap();
    assert!(
        warnings.len() == 1 && warnings[0].contains("gt[0]"),
        "{warnings:?}"
    );
    assert_eq!(ev.to_bytes(), before);
    // An item with no `image_ids` column is the counted form, rows or none.
    let blank = data::Annotations::default();
    let err = ev
        .update_images(&[ImageUpdate::new(&blank, &none)], None)
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidState(m) if m.contains("gave image ids")),
        "{err}"
    );
    let mixed = [
        ImageUpdate::new(&third, &none),
        ImageUpdate::new(&blank, &none),
    ];
    let err = ev.update_images(&mixed, None).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("gt[1] and pred[1] carry no image_ids")),
        "{err}"
    );
    // Rows that no id names: the side with the column has none.
    let rows = data::Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 1.0, 1.0]], BoxFormat::Xywh)
            .scores(vec![0.5]),
    )
    .unwrap();
    let err = ev
        .update_images(&[ImageUpdate::new(&empty, &rows)], None)
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("have rows and name no image")),
        "{err}"
    );
}

/// The annotations and predictions of image `id` of the whole run, each
/// with its `image_ids` column, as `filter` by image gives them.
fn filtered(
    dataset: &data::Dataset,
    pred: &data::Predictions,
    id: u64,
) -> (data::Annotations, data::Predictions) {
    let on = data::ObjectFilter::new().image_ids([id]);
    (dataset.annotations().filter(&on), pred.filter(&on))
}

/// The defect: a first batch in which no item named an image made the
/// evaluator count its images, and every later update that gave ids was
/// refused. The form is what the caller gave, with rows or without.
#[test]
fn a_loop_whose_first_image_is_empty_goes_by_the_ids_it_gives() {
    let mut gt = ground_truth(51);
    gt.dataset.annotations.retain(|a| a.image_id != 1);
    gt.create_index();
    let mut dets = on_known_images(&gt, 52, 600);
    dets.retain(|d| d.image_id != 1);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let dataset = data::Dataset::from_records(gt.dataset.clone()).unwrap();
    let pred = data::Predictions::from_records(dets.clone(), |_| None).unwrap();

    // Rows filtered by image: the first image's are no rows, with the column.
    let mut ev = with_categories(&gt, EvalMode::Coco);
    for (at, image) in dataset.images().iter().enumerate() {
        let (truth, output) = filtered(&dataset, &pred, image.id());
        assert!(at != 0 || truth.is_empty() && output.is_empty());
        let warnings = ev
            .update_images(&[ImageUpdate::new(&truth, &output)], None)
            .unwrap();
        assert_eq!(
            warnings.len(),
            usize::from(truth.is_empty() && output.is_empty())
        );
    }
    assert_same_report(&ev.compute().unwrap(), &want);
    // The evaluator's images go by id, so the whole dataset may follow.
    let engine = Predictions::from_records(dets.clone()).unwrap();
    ev.update(&Arc::new(gt.clone()), &engine).unwrap();
    assert_same_report(&ev.compute().unwrap(), &want);

    // Images: each carries its id, so the empty one is an image like the rest.
    let mut ev = with_categories(&gt, EvalMode::Coco);
    for (at, image) in dataset.images().iter().enumerate() {
        let truth = dataset.annotations_of(at);
        let (_, output) = filtered(&dataset, &pred, image.id());
        let update = [ImageUpdate::new(&truth, &output).image(image)];
        assert_eq!(
            ev.update_images(&update, None).unwrap(),
            Vec::<String>::new()
        );
    }
    assert_same_report(&ev.compute().unwrap(), &want);

    // A first call in which every item is left out still sets the form.
    let mut ev = with_categories(&gt, EvalMode::Coco);
    let (truth, output) = filtered(&dataset, &pred, 1);
    assert!(truth.is_empty() && output.is_empty() && truth.image_ids().is_some());
    ev.update_images(&[ImageUpdate::new(&truth, &output)], None)
        .unwrap();
    assert!(
        matches!(ev.compute(), Err(Error::InvalidState(_))),
        "nothing matched yet"
    );
    let blank = (data::Annotations::default(), data::Predictions::default());
    let err = ev
        .update_images(&[ImageUpdate::new(&blank.0, &blank.1)], None)
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidState(m) if m.contains("gave image ids")),
        "{err}"
    );
    ev.update(&Arc::new(gt.clone()), &engine).unwrap();
    assert_same_report(&ev.compute().unwrap(), &want);

    // The counted form: an item with nothing on it is an image, numbered like
    // the rest, and the run is the whole run at any batch size.
    let items = bare_items(&gt, &dets);
    assert!(items[0].0.is_empty() && items[0].1.is_empty());
    for size in [1, 4] {
        let mut ev = with_categories(&gt, EvalMode::Coco);
        feed(&mut ev, &items, size);
        assert_same_report(&ev.compute().unwrap(), &want);
    }
    // And it sets the form too: ids cannot follow, empty first batch or not.
    let mut ev = with_categories(&gt, EvalMode::Coco);
    feed(&mut ev, &items[..1], 1);
    assert!(matches!(
        ev.update(&Arc::new(gt.clone()), &engine),
        Err(Error::InvalidState(_))
    ));
}

/// An id given for an item is its image, whatever order the items come in:
/// ties between equal scores break by image id, as in the whole run.
#[test]
fn items_given_an_image_id_in_any_order_are_the_whole_run() {
    let gt = ground_truth(53);
    let dets = on_known_images(&gt, 54, 600);
    let want = batch_report(gt.clone(), dets.clone(), IouType::Bbox, EvalMode::Coco);
    let items = bare_items(&gt, &dets);
    let ids: Vec<u64> = gt.dataset.images.iter().map(|i| i.id).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    let mut rng = StdRng::seed_from_u64(7);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.random_range(0..=i));
    }
    let mut ev = with_categories(&gt, EvalMode::Coco);
    let mut counted = with_categories(&gt, EvalMode::Coco);
    for batch in order.chunks(6) {
        let given: Vec<ImageUpdate<'_>> = (batch.iter())
            .map(|&i| {
                let update = ImageUpdate::new(&items[i].0, &items[i].1).image_id(ids[i]);
                // Half the items carry it on the predictions as well.
                if i % 2 == 0 {
                    update.pred_image_id(ids[i])
                } else {
                    update
                }
            })
            .collect();
        ev.update_images(&given, None).unwrap();
        let bare: Vec<ImageUpdate<'_>> = (batch.iter())
            .map(|&i| ImageUpdate::new(&items[i].0, &items[i].1))
            .collect();
        counted.update_images(&bare, None).unwrap();
    }
    assert_same_report(&ev.compute().unwrap(), &want);
    assert_ne!(
        serde_json::to_value(counted.compute().unwrap()).unwrap(),
        serde_json::to_value(&want).unwrap(),
        "numbered as they arrive, the shuffled images are another run, or this shows nothing"
    );
    // The two ids of an item agree, and a batch gives ids for all or none.
    let two = [ImageUpdate::new(&items[0].0, &items[0].1)
        .image_id(1)
        .pred_image_id(2)];
    let err = ev.update_images(&two, None).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("name images 1 and 2")),
        "{err}"
    );
    let some = [
        ImageUpdate::new(&items[0].0, &items[0].1).image_id(1),
        ImageUpdate::new(&items[1].0, &items[1].1),
    ];
    let err = ev.update_images(&some, None).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("gt[1] and pred[1] carry no image_ids")),
        "{err}"
    );
}

/// A run reads one geometry, and a side with rows must have its column: a
/// box is not drawn as a mask, as `load_res` draws one.
#[test]
fn a_side_without_the_column_its_geometry_reads_is_refused() {
    let columns = |boxes: bool, masks: bool, keypoints: bool| {
        let mut c = ObjectColumns::new(vec![1]);
        if boxes {
            c = c.boxes(vec![[0.0, 0.0, 2.0, 2.0]], BoxFormat::Xywh);
        }
        if masks {
            c = c.masks(data::Masks::from_rows(&[1, 1, 1, 1], 1, 2, 2).unwrap());
        }
        if keypoints {
            c = c.keypoints(vec![vec![1.0, 1.0, 2.0]]);
        }
        c
    };
    let truth =
        |b, m, k| data::Annotations::from_columns(columns(b, m, k).areas(vec![4.0])).unwrap();
    let output =
        |b, m, k| data::Predictions::from_columns(columns(b, m, k).scores(vec![0.5])).unwrap();
    let refused = |iou_type, gt: &data::Annotations, pred: &data::Predictions| {
        let mut ev = native(iou_type, EvalMode::Coco);
        let message = match ev.update_images(&[ImageUpdate::new(gt, pred)], None) {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("expected InvalidInput, got {other:?}"),
        };
        assert!(matches!(ev.compute(), Err(Error::InvalidState(_))));
        message
    };
    let cases = [
        (IouType::Bbox, "boxes", "box"),
        (IouType::Segm, "masks", "mask"),
        (IouType::Keypoints, "keypoints", "keypoints"),
    ];
    for (iou_type, column, geometry) in cases {
        let (b, m, k) = (
            iou_type == IouType::Bbox,
            iou_type == IouType::Segm,
            iou_type == IouType::Keypoints,
        );
        // Everything but the column the run reads, on one side at a time.
        assert_eq!(
            refused(iou_type, &truth(!b, !m, !k), &output(true, true, true)),
            format!("gt[0] has no {column}, which a {geometry} run reads")
        );
        assert_eq!(
            refused(iou_type, &truth(true, true, true), &output(!b, !m, !k)),
            format!("pred[0] has no {column}, which a {geometry} run reads")
        );
        // With the column on both sides the run goes, and a side with no rows
        // needs none.
        let mut ev = native(iou_type, EvalMode::Coco);
        let (gt, pred) = (truth(true, true, true), output(true, true, true));
        let none = (data::Annotations::default(), data::Predictions::default());
        let updates = [
            ImageUpdate::new(&gt, &pred),
            ImageUpdate::new(&none.0, &none.1),
            ImageUpdate::new(&gt, &none.1),
            ImageUpdate::new(&none.0, &pred),
        ];
        ev.update_images(&updates, None).unwrap();
        ev.compute().unwrap();
    }
    let obb = refused(
        IouType::Obb,
        &truth(true, true, true),
        &output(true, true, true),
    );
    assert_eq!(obb, "gt[0] has no oriented boxes, which an obb run reads");

    // A ground truth and predictions paired by id go by the same rule.
    let image = Image {
        id: 5,
        height: 2,
        width: 2,
        ..Default::default()
    };
    let category = Category {
        id: 1,
        name: "one".into(),
        ..Default::default()
    };
    let record = |bbox: bool, mask: bool, score: Option<f64>| Annotation {
        id: 1,
        image_id: 5,
        category_id: 1,
        bbox: bbox.then_some([0.0, 0.0, 2.0, 2.0]),
        segmentation: mask
            .then(|| Segmentation::Polygon(vec![vec![0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0]])),
        area: Some(4.0),
        score,
        ..Default::default()
    };
    let dataset = |annotations: Vec<Annotation>| {
        Arc::new(COCO::from_dataset(Dataset {
            images: vec![image.clone()],
            categories: vec![category.clone()],
            annotations,
            ..Default::default()
        }))
    };
    let paired = |iou_type, gt: &Arc<COCO>, pred: &Predictions| {
        let mut ev = native(iou_type, EvalMode::Coco);
        ev.update(gt, pred).map(|_| ev.compute().unwrap())
    };
    let message = |result: Result<EvalReport, Error>| match result {
        Err(Error::InvalidInput(message)) => message,
        other => panic!("expected InvalidInput, got {other:?}"),
    };
    let records =
        |bbox, mask| Predictions::from_records(vec![record(bbox, mask, Some(0.5))]).unwrap();
    let box_columns = Predictions::from_boxes(
        hotcoco::BoxDetections {
            image_ids: vec![5],
            category_ids: vec![1],
            boxes: vec![[0.0, 0.0, 2.0, 2.0]],
            scores: vec![0.5],
        },
        BoxFormat::Xywh,
    )
    .unwrap();
    let whole = dataset(vec![record(true, true, None)]);
    assert_eq!(
        message(paired(
            IouType::Bbox,
            &dataset(vec![record(false, true, None)]),
            &records(true, true)
        )),
        "the ground truth has no boxes, which a box run reads"
    );
    assert_eq!(
        message(paired(IouType::Bbox, &whole, &records(false, true))),
        "the predictions have no boxes, which a box run reads"
    );
    assert_eq!(
        message(paired(
            IouType::Segm,
            &dataset(vec![record(true, false, None)]),
            &records(true, true)
        )),
        "the ground truth has no masks, which a mask run reads"
    );
    // The rule `load_res` follows for these two would draw each box as a mask.
    for boxes in [&records(true, false), &box_columns] {
        assert_eq!(
            message(paired(IouType::Segm, &whole, boxes)),
            "the predictions have no masks, which a mask run reads"
        );
        paired(IouType::Bbox, &whole, boxes).unwrap();
        whole.load_res_anns(boxes.records().into_owned()).unwrap();
    }
    paired(IouType::Segm, &whole, &records(true, true)).unwrap();
    // No rows, no column needed.
    let empty = Predictions::from_records(Vec::new()).unwrap();
    paired(IouType::Segm, &whole, &empty).unwrap();
    paired(IouType::Segm, &dataset(Vec::new()), &records(false, true)).unwrap();
}

#[test]
fn two_categories_with_one_id_are_refused_at_construction() {
    let twice = (0..2)
        .map(|n| Category {
            id: 1,
            name: format!("c{n}"),
            ..Default::default()
        })
        .collect();
    let params = EvalMode::Coco.default_params(IouType::Bbox);
    let Err(err) = DetectionEval::new(params, EvalMode::Coco, Some(twice)) else {
        panic!("a category id twice must be refused");
    };
    let same = data::Dataset::from_records(Dataset {
        categories: (0..2)
            .map(|_| Category {
                id: 1,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    })
    .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("category id 1 appears more than once")),
        "{err}"
    );
    assert_eq!(err.to_string(), same.to_string());
}

#[test]
fn a_geometry_has_one_native_name() {
    for (iou_type, name) in [
        (IouType::Bbox, "box"),
        (IouType::Segm, "mask"),
        (IouType::Keypoints, "keypoints"),
        (IouType::Obb, "obb"),
    ] {
        assert_eq!(iou_type.geometry(), name);
        assert_eq!(IouType::from_geometry(name).unwrap(), iou_type);
    }
    for (legacy, native) in [("bbox", "\"box\""), ("segm", "\"mask\"")] {
        let err = IouType::from_geometry(legacy).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains(&format!("use {native}"))),
            "{err}"
        );
    }
    let err = IouType::from_geometry("polygon").unwrap_err();
    assert!(
        matches!(&err, Error::InvalidInput(m) if ["box", "mask", "keypoints", "obb"].iter().all(|w| m.contains(w))),
        "{err}"
    );
}

// --- update_columns: a ground truth held as columns ---------------------------

/// `ground_truth(seed)` made awkward for a ground truth read as columns:
/// sparse ids out of array order, every fourth annotation without an area,
/// one with neither an area nor a box, and an image nothing is on. With what
/// the fixture has already (crowd regions, image 40 without annotations,
/// which `detections` predicts on, and categories 6 and 7 without any) it is
/// every case the two ways of reading a ground truth could disagree on.
fn awkward_ground_truth(seed: u64) -> Dataset {
    let mut dataset = ground_truth(seed).dataset.clone();
    let n = dataset.annotations.len() as u64;
    for (i, ann) in dataset.annotations.iter_mut().enumerate() {
        ann.id = (n - i as u64) * 7 + 3;
        if i % 4 == 0 {
            ann.area = None;
        }
    }
    dataset.annotations.push(Annotation {
        id: 1,
        image_id: 3,
        category_id: 2,
        ..Default::default()
    });
    assert!(dataset.annotations.iter().any(|a| a.iscrowd));
    dataset.images.push(Image {
        id: 41,
        width: 640,
        height: 480,
        ..Default::default()
    });
    dataset
}

/// A box run fed the columns of a `data::Dataset` is the run fed its
/// records, bit for bit: the warnings, every pair's scores and match bits
/// under every area range (the saved state holds them), and the report. And
/// both are `COCOeval`'s.
#[test]
fn a_ground_truth_as_columns_is_its_records_bit_for_bit() {
    for seed in 0..4 {
        let records = awkward_ground_truth(seed);
        let coco = COCO::from_dataset(records.clone());
        // Ids and areas of the detections' own, which pairing replaces.
        let mut dets = detections(&ground_truth(seed), seed + 50, 700);
        for (i, det) in dets.iter_mut().enumerate() {
            det.id = 1000 - i as u64;
            det.area = Some(1.0);
        }
        assert!(
            dets.iter().any(|d| d.image_id == 40),
            "an image without ground truth"
        );
        assert!(
            dets.iter().any(|d| d.category_id > 5),
            "a category without ground truth"
        );
        let tied = |a: &&Annotation| {
            dets.iter()
                .any(|b| b.score == a.score && b.image_id != a.image_id)
        };
        assert!(dets.iter().any(|a| tied(&a)), "scores tied across images");

        let dataset = Arc::new(data::Dataset::from_records(records).unwrap());
        let columns = Arc::new(dataset.ground_truth());
        let as_records = Arc::new(dataset.to_coco());
        let pred = data::Predictions::from_records(dets.clone(), |_| Some((480, 640)))
            .unwrap()
            .to_engine()
            .unwrap();

        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let (mut by_columns, mut by_records) =
                (native(IouType::Bbox, mode), native(IouType::Bbox, mode));
            let warned = by_columns.update_columns(&columns, pred.clone()).unwrap();
            assert_eq!(warned, by_records.update(&as_records, &pred).unwrap());
            assert!(warned.iter().any(|w| w.contains("image_id 999")));
            assert!(
                by_columns.to_bytes() == by_records.to_bytes(),
                "{mode:?}, seed {seed}: the matches differ"
            );
            let got = by_columns.compute().unwrap();
            assert_same_report(&got, &by_records.compute().unwrap());
            let want = batch_report(coco.clone(), dets.clone(), IouType::Bbox, mode);
            assert_same_report(&got, &want);
        }
    }
}

/// `dataset` and `dets` with the geometry a run of `iou_type` reads, read
/// off each box. The ground truth keeps what makes it awkward (crowds,
/// missing areas, an annotation with no geometry) and gains what the
/// geometry and LVIS add: keypoints with none labeled and annotations
/// without keypoints, masks in every form a file holds, and `ignore` keys.
/// The detections carry the one geometry, as a results file does.
fn in_geometry(
    mut dataset: Dataset,
    mut dets: Vec<Annotation>,
    iou_type: IouType,
    seed: u64,
) -> (Dataset, Vec<Annotation>) {
    let mut rng = StdRng::seed_from_u64(seed + 900);
    let (h, w) = (480u32, 640u32);
    let pose = |b: [f64; 4], labeled: bool, rng: &mut StdRng| -> Vec<f64> {
        // The same places in every box, so a detection near a ground truth
        // has its keypoints near.
        (0..17u32)
            .flat_map(|k| {
                let x = b[0] + b[2] * f64::from(k * 7 % 17) / 17.0;
                let y = b[1] + b[3] * f64::from(k * 5 % 17) / 17.0;
                let v = if labeled {
                    f64::from(rng.random_range(0..3u8))
                } else {
                    0.0
                };
                [x, y, v]
            })
            .collect()
    };
    let rle = |b: [f64; 4]| hotcoco::mask::fr_bbox(&b, h, w).unwrap();
    let compressed = |b: [f64; 4]| Segmentation::CompressedRle {
        size: [h, w],
        counts: hotcoco::mask::rle_to_string(&rle(b)),
    };
    for (i, ann) in dataset.annotations.iter_mut().enumerate() {
        if i % 11 == 0 {
            ann.extra.insert("ignore", serde_json::json!(1));
        }
        let Some(b) = ann.bbox else { continue };
        match iou_type {
            IouType::Bbox => {}
            IouType::Keypoints if i % 9 == 0 => {}
            IouType::Keypoints => {
                let keypoints = pose(b, i % 5 != 0, &mut rng);
                let labeled = keypoints.chunks(3).filter(|p| p[2] > 0.0).count() as u32;
                ann.num_keypoints = (i % 2 == 0).then_some(labeled);
                ann.keypoints = Some(keypoints);
            }
            IouType::Segm => {
                let (x0, y0, x1, y1) = (b[0], b[1], b[0] + b[2], b[1] + b[3]);
                ann.segmentation = Some(match i % 3 {
                    0 => Segmentation::Polygon(vec![vec![x0, y0, x1, y0, x1, y1, x0, y1]]),
                    1 => compressed(b),
                    _ => Segmentation::UncompressedRle {
                        size: [h, w],
                        counts: rle(b).counts,
                    },
                });
            }
            IouType::Obb => {
                let angle = rng.random_range(-0.5..0.5);
                ann.obb = Some(Box::new([
                    b[0] + b[2] / 2.0,
                    b[1] + b[3] / 2.0,
                    b[2],
                    b[3],
                    angle,
                ]));
            }
        }
    }
    if iou_type == IouType::Segm {
        // The masks a ground truth held as columns cannot lend as they are,
        // which it reads as their records are read: a box and no
        // segmentation, drawn from the box; an RLE of another size than its
        // image's, which loads as unreadable; runs that stop short of the
        // canvas, kept as given; and a mask on an image the dataset lacks.
        let anns = &mut dataset.annotations;
        let with_box: Vec<usize> = (0..anns.len())
            .filter(|&i| anns[i].bbox.is_some())
            .collect();
        let [a, b, c, d] = [with_box[1], with_box[4], with_box[7], with_box[10]];
        anns[a].segmentation = None;
        let bb = anns[b].bbox.unwrap();
        anns[b].segmentation = Some(Segmentation::CompressedRle {
            size: [h + 1, w],
            counts: hotcoco::mask::rle_to_string(&hotcoco::mask::fr_bbox(&bb, h + 1, w).unwrap()),
        });
        let bb = anns[c].bbox.unwrap();
        let mut short = rle(bb);
        short.counts.pop();
        anns[c].segmentation = Some(Segmentation::CompressedRle {
            size: [h, w],
            counts: hotcoco::mask::rle_to_string(&short),
        });
        anns[d].image_id = 77;
    }
    for det in &mut dets {
        let b = det.bbox.unwrap();
        match iou_type {
            IouType::Bbox => continue,
            IouType::Keypoints => det.keypoints = Some(pose(b, true, &mut rng)),
            IouType::Segm => det.segmentation = Some(compressed(b)),
            IouType::Obb => {
                let angle = rng.random_range(-0.5..0.5);
                det.obb = Some(Box::new([
                    b[0] + b[2] / 2.0,
                    b[1] + b[3] / 2.0,
                    b[2],
                    b[3],
                    angle,
                ]));
            }
        }
        det.bbox = None;
    }
    (dataset, dets)
}

/// Every geometry under both protocols, fed the columns of a
/// `data::Dataset`, is the run fed its records, bit for bit: the warnings,
/// every pair's scores and match bits under every area range (the saved
/// state holds them), and the report. And both are `COCOeval`'s.
///
/// A box, keypoint, or mask run reads the columns themselves, a mask the
/// columns cannot lend as it is read as its record is. An oriented-box run
/// reads records built for it, without what it does not read. Either must
/// be the run over `to_coco()`.
#[test]
fn every_geometry_over_columns_is_the_run_over_records() {
    let geometries = [
        IouType::Bbox,
        IouType::Keypoints,
        IouType::Segm,
        IouType::Obb,
    ];
    for (seed, iou_type) in (0..2).flat_map(|seed| geometries.map(|g| (seed, g))) {
        let mut dets = detections(&ground_truth(seed), seed + 50, 800);
        // One image over the LVIS cap of 300, which that protocol trims.
        let crowded = detections(&ground_truth(seed), seed + 60, 320);
        dets.extend(crowded.into_iter().map(|d| Annotation { image_id: 2, ..d }));
        assert!(dets.iter().filter(|d| d.image_id == 2).count() > 300);
        let (records, dets) = in_geometry(awkward_ground_truth(seed), dets, iou_type, seed);
        let gt = &records.annotations;
        assert!(gt.iter().any(|a| a.iscrowd), "a crowd");
        assert!(gt.iter().any(|a| a.area.is_none()), "a missing area");
        assert!(dets.iter().any(|d| d.image_id == 40), "no ground truth");
        if iou_type == IouType::Keypoints {
            let unlabeled = |a: &&Annotation| {
                (a.keypoints.as_ref()).is_some_and(|k| k.chunks(3).all(|p| p[2] == 0.0))
            };
            assert!(gt.iter().any(|a| unlabeled(&a)), "no labeled keypoint");
            assert!(gt.iter().any(|a| a.keypoints.is_none()));
        }
        let coco = COCO::from_dataset(records.clone());

        let dataset = Arc::new(data::Dataset::from_records(records).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        let pred = data::Predictions::from_records(dets.clone(), |_| Some((480, 640)))
            .unwrap()
            .to_engine()
            .unwrap();

        for mode in [EvalMode::Coco, EvalMode::Lvis] {
            let what = format!("{iou_type:?}, {mode:?}, seed {seed}");
            // Fresh columns: nothing an earlier run built is there to read.
            let columns = Arc::new(dataset.ground_truth());
            let (mut by_columns, mut by_records) = (native(iou_type, mode), native(iou_type, mode));
            let warned = by_columns.update_columns(&columns, pred.clone()).unwrap();
            assert_eq!(
                warned,
                by_records.update(&as_records, &pred).unwrap(),
                "{what}"
            );
            assert!(
                warned.iter().any(|w| w.contains("image_id 999")),
                "{what}: {warned:?}"
            );
            assert!(
                by_columns.to_bytes() == by_records.to_bytes(),
                "{what}: the matches differ"
            );
            let got = by_columns.compute().unwrap();
            assert_same_report(&got, &by_records.compute().unwrap());
            let want = batch_report(coco.clone(), dets.clone(), iou_type, mode);
            assert_same_report(&got, &want);
            assert!(
                got.metrics["AP"].unwrap() > 0.02,
                "{what}: {:?}",
                got.metrics
            );
            // The same columns again, whatever the first update built, and
            // a third time, which reads the masks the second kept.
            for time in ["again", "a third time"] {
                let mut again = native(iou_type, mode);
                again.update_columns(&columns, pred.clone()).unwrap();
                assert!(again.to_bytes() == by_records.to_bytes(), "{what}: {time}");
            }
        }
    }
}

/// A mask run over a ground truth held as columns refuses a polygon on an
/// image without a size, as the run over its records does, word for word,
/// and builds no record to find it.
#[test]
fn a_polygon_on_an_unsized_image_is_refused_alike_over_columns() {
    let dets = detections(&ground_truth(0), 50, 300);
    let (mut records, dets) = in_geometry(awkward_ground_truth(0), dets, IouType::Segm, 0);
    let polygon = (records.annotations.iter())
        .find(|a| matches!(a.segmentation, Some(Segmentation::Polygon(_))))
        .unwrap();
    let sizeless = polygon.image_id;
    for image in &mut records.images {
        if image.id == sizeless {
            image.width = 0;
        }
    }
    let dataset = Arc::new(data::Dataset::from_records(records).unwrap());
    let as_records = Arc::new(dataset.to_coco());
    let pred = data::Predictions::from_records(dets, |_| Some((480, 640)))
        .unwrap()
        .to_engine()
        .unwrap();
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        let columns = Arc::new(dataset.ground_truth());
        let got = native(IouType::Segm, mode)
            .update_columns(&columns, pred.clone())
            .unwrap_err();
        let want = native(IouType::Segm, mode)
            .update(&as_records, &pred)
            .unwrap_err();
        assert_eq!(got.to_string(), want.to_string(), "{mode:?}");
        assert!(
            got.to_string().contains(&format!("ids {sizeless}")),
            "{mode:?}: {got}"
        );
    }
}

/// Box detections given what a pose model's results file holds beside the
/// box: keypoints near it on most, none labeled on some, no keypoints at all
/// on others, and an id and an area of their own, which pairing replaces.
/// Some boxes sit exactly on the edge between two area ranges, where an
/// area a hair off lands in one range fewer.
fn posed(mut dets: Vec<Annotation>) -> Vec<Annotation> {
    for (i, det) in dets.iter_mut().enumerate() {
        if i % 6 == 1 {
            let side = if i % 12 == 1 { 32.0 } else { 96.0 };
            det.bbox = det.bbox.map(|b| [b[0], b[1], side, side]);
        }
        let b = det.bbox.unwrap();
        det.id = 5000 - i as u64;
        det.area = Some(1.0 + i as f64);
        if i % 13 == 5 {
            continue;
        }
        let visibility = if i % 7 == 3 { 0.0 } else { 2.0 };
        let keypoints = (0..17u32).flat_map(|k| {
            let x = b[0] + 1.5 + b[2] * f64::from(k * 7 % 17) / 17.0;
            let y = b[1] - 0.5 + b[3] * f64::from(k * 5 % 17) / 17.0;
            [x, y, visibility]
        });
        det.keypoints = Some(keypoints.collect());
    }
    dets
}

/// Predictions with a box on every row and keypoints beside lend an
/// evaluator their keypoints when they are shared
/// (`data::Predictions::to_engine_shared`), where `to_engine` hands it a
/// record each. Both are one results set: the warnings, every pair's scores
/// and match bits under every area range (the saved state holds them), and
/// the report are the same bit for bit, for a keypoint run and a box run,
/// under both protocols, over a ground truth read as columns and as records.
/// And both are `COCOeval`'s.
#[test]
fn predictions_that_lend_their_keypoints_are_the_run_over_their_records() {
    for seed in 0..2 {
        let mut dets = detections(&ground_truth(seed), seed + 70, 800);
        // One image over the LVIS cap of 300, which that protocol trims: the
        // run then reads the records the columns stand for.
        let crowded = detections(&ground_truth(seed), seed + 80, 320);
        dets.extend(crowded.into_iter().map(|d| Annotation { image_id: 2, ..d }));
        let (records, _) = in_geometry(
            awkward_ground_truth(seed),
            Vec::new(),
            IouType::Keypoints,
            seed,
        );
        let dets = posed(dets);
        let gt = &records.annotations;
        assert!(gt.iter().any(|a| a.iscrowd), "a crowd");
        assert!(gt.iter().any(|a| a.area.is_none()), "a missing area");
        assert!(dets.iter().any(|d| d.image_id == 40), "no ground truth");
        assert!(dets.iter().any(|d| d.keypoints.is_none()), "no keypoints");
        let unlabeled = |d: &&Annotation| {
            (d.keypoints.as_ref()).is_some_and(|k| k.chunks(3).all(|p| p[2] == 0.0))
        };
        assert!(dets.iter().any(|d| unlabeled(&d)), "no labeled keypoint");
        let tied = |a: &&Annotation| {
            (dets.iter()).any(|b| b.score == a.score && b.image_id == a.image_id && b.id != a.id)
        };
        assert!(dets.iter().any(|a| tied(&a)), "scores tied within an image");
        let coco = COCO::from_dataset(records.clone());

        let dataset = Arc::new(data::Dataset::from_records(records).unwrap());
        let as_records = Arc::new(dataset.to_coco());
        let shared =
            Arc::new(data::Predictions::from_records(dets.clone(), |_| Some((480, 640))).unwrap());
        let lent = shared.to_engine_shared().unwrap();
        let copied = shared.to_engine().unwrap();
        // The records the lent form stands for are the records given.
        assert_eq!(
            serde_json::to_value(&*lent.records()).unwrap(),
            serde_json::to_value(&*copied.records()).unwrap()
        );

        for (iou_type, mode) in [IouType::Keypoints, IouType::Bbox]
            .into_iter()
            .flat_map(|g| [EvalMode::Coco, EvalMode::Lvis].map(|m| (g, m)))
        {
            let what = format!("{iou_type:?}, {mode:?}, seed {seed}");
            let columns = Arc::new(dataset.ground_truth());
            let (mut by_lent, mut by_copied) = (native(iou_type, mode), native(iou_type, mode));
            let warned = by_lent.update_columns(&columns, lent.clone()).unwrap();
            assert_eq!(
                warned,
                by_copied.update_columns(&columns, copied.clone()).unwrap(),
                "{what}"
            );
            assert!(
                warned.iter().any(|w| w.contains("image_id 999")),
                "{what}: {warned:?}"
            );
            assert!(
                by_lent.to_bytes() == by_copied.to_bytes(),
                "{what}: the matches differ"
            );
            let got = by_lent.compute().unwrap();
            assert_same_report(&got, &by_copied.compute().unwrap());
            let want = batch_report(coco.clone(), dets.clone(), iou_type, mode);
            assert_same_report(&got, &want);
            assert!(
                got.metrics["AP"].unwrap() > 0.02,
                "{what}: {:?}",
                got.metrics
            );
            // Over a ground truth held as records, and borrowed.
            let mut over_records = native(iou_type, mode);
            over_records.update(&as_records, &lent).unwrap();
            assert!(
                over_records.to_bytes() == by_copied.to_bytes(),
                "{what}: over records"
            );

            // Image by image, where the batch's predictions are joined and
            // shared: the same report.
            let mut by_image = native(iou_type, mode);
            let items: Vec<(data::Annotations, data::Predictions)> = (0..dataset.len())
                .map(|at| {
                    let id = dataset.images()[at].id();
                    let on_image = (dets.iter().filter(|d| d.image_id == id).cloned()).collect();
                    let pred = data::Predictions::from_records(on_image, |_| None).unwrap();
                    (dataset.annotations_of(at), pred)
                })
                .collect();
            for (at, batch) in items.chunks(9).enumerate() {
                let updates: Vec<ImageUpdate<'_>> = (batch.iter().enumerate())
                    .map(|(i, (gt, pred))| {
                        ImageUpdate::new(gt, pred).image(&dataset.images()[at * 9 + i])
                    })
                    .collect();
                by_image
                    .update_images(&updates, Some(dataset.classes()))
                    .unwrap();
            }
            assert_same_report(&by_image.compute().unwrap(), &want);
        }
    }
}
