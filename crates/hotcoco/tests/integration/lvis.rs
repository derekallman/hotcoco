//! LVIS federated evaluation: negative and not-exhaustive categories,
//! frequency groups, and the per-image detection cap.
//!
//! Where a test's doc comment names lvis-api, its expected value came from
//! lvis-api, not from hotcoco.

#![allow(clippy::unwrap_used)]

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image};
use hotcoco::{COCO, COCOeval, EvalMode, StreamingEval};

use crate::support::{
    AnnExt, ann, assert_close, cat, dataset, det, det_box_without_id, img, lvis_pair,
};

fn lvis_results(ev: &COCOeval) -> std::collections::BTreeMap<String, f64> {
    ev.get_results(None, false)
}

fn lvis_image(id: u64, neg: Vec<u64>) -> Image {
    Image {
        id,
        file_name: format!("img{id}.jpg"),
        height: 200,
        width: 200,
        neg_category_ids: neg,
        ..Default::default()
    }
}

fn lvis_ann(image_id: u64, category_id: u64, bbox: [f64; 4], score: Option<f64>) -> Annotation {
    Annotation {
        image_id,
        category_id,
        bbox: Some(bbox),
        area: Some(bbox[2] * bbox[3]),
        score,
        ..Default::default()
    }
}

/// `tests/test_parity_lvis.py::_build_over_300_per_image`, in Rust: 302
/// detections on image 1 across four categories. lvis-api's `LVISResults`
/// keeps the top 300 by score over the whole image (stable, so ties keep file
/// order), which drops cat 1's only detection — tied with the 300th score but
/// later in the file. lvis-api 0.5.3 reports AP = 2/3 and APr = 0 here; the
/// old per-cell cap kept the detection and reported AP = APr = 1.
fn over_300_fixture() -> (Vec<Image>, Vec<Category>, Vec<Annotation>, Vec<Annotation>) {
    let images = vec![lvis_image(1, vec![2]), lvis_image(2, vec![])];
    let categories = ["r", "c", "f", "f"]
        .iter()
        .enumerate()
        .map(|(i, f)| Category {
            id: i as u64 + 1,
            name: format!("cat{}", i + 1),
            frequency: Some((*f).into()),
            ..Default::default()
        })
        .collect();
    let mut gt = vec![
        lvis_ann(1, 1, [10.0, 10.0, 40.0, 40.0], None),
        lvis_ann(1, 3, [100.0, 100.0, 50.0, 50.0], None),
        lvis_ann(2, 4, [20.0, 20.0, 60.0, 60.0], None),
    ];
    for (i, a) in gt.iter_mut().enumerate() {
        a.id = i as u64 + 1;
    }
    let mut dt = vec![lvis_ann(1, 3, [100.0, 100.0, 50.0, 50.0], Some(0.995))];
    for i in 0..200u32 {
        let b = [f64::from(i % 150), f64::from((i * 7) % 150), 20.0, 20.0];
        dt.push(lvis_ann(1, 4, b, Some(f64::from(9900 - i) / 1e4)));
    }
    for i in 0..100u32 {
        let b = [f64::from((i * 3) % 150), f64::from(i % 150), 15.0, 15.0];
        dt.push(lvis_ann(1, 2, b, Some(f64::from(9600 - i) / 1e4)));
    }
    dt.push(lvis_ann(
        1,
        1,
        [10.0, 10.0, 40.0, 40.0],
        Some(f64::from(9600 - 98) / 1e4),
    ));
    dt.push(lvis_ann(2, 4, [20.0, 20.0, 60.0, 60.0], Some(0.9)));
    (images, categories, gt, dt)
}

// ---------------------------------------------------------------------------
// LVIS federated evaluation tests
// ---------------------------------------------------------------------------

/// LVIS test 1: neg_category_ids — unmatched DTs on an image where the
/// category is confirmed absent must count as FP.
///
/// Image 1 carries the only GT and a perfect detection (score 0.9); image 2
/// has no GT but lists category 1 in `neg_category_ids`, and the detector
/// fires there with a *higher* score (0.95). Counted as an FP, that detection
/// outranks the TP: the PR curve is (r=0, p=0) then (r=1, p=0.5), whose
/// envelope is 0.5 at every recall point → AP = 0.5 exactly, at every IoU
/// threshold.
///
/// The old assertion was `ap <= 0.0` against an empty-GT fixture, which passed
/// on the `-1.0` "not computed" sentinel (no GT anywhere → nothing computable)
/// — it could not tell "FP counted" from "FP dropped" from "nothing ran".
/// Here each failure mode lands on a distinct value: FP counted → 0.5, FP
/// wrongly dropped → 1.0, nothing computed → −1.0.
#[test]
fn test_lvis_neg_category_counts_as_fp() {
    let gt_ds = dataset(
        vec![
            img(1),
            Image {
                neg_category_ids: vec![1],
                ..img(2)
            },
        ],
        vec![Category {
            frequency: Some("r".into()),
            ..cat(1, "cat1")
        }],
        vec![ann(1, [0.0, 0.0, 20.0, 20.0])],
    );
    let dt_ds = dataset(
        vec![img(1), img(2)],
        vec![cat(1, "cat1")],
        vec![
            det(101, [0.0, 0.0, 20.0, 20.0], 0.9), // TP on image 1
            det(102, [0.0, 0.0, 20.0, 20.0], 0.95).in_img(2), // FP on the neg-cat image
        ],
    );

    let coco_gt = COCO::from_dataset(gt_ds);
    let coco_dt = COCO::from_dataset(dt_ds);

    let mut ev = COCOeval::new_lvis(coco_gt, coco_dt, IouType::Bbox);
    ev.run().expect("evaluable inputs");

    let results = ev.get_results(None, false);
    let ap = results["AP"];
    assert!(
        (ap - 0.5).abs() < 1e-9,
        "the neg-category FP must halve AP to exactly 0.5 \
         (1.0 means it was dropped; -1.0 means nothing was computed): got {ap}"
    );
}

/// LVIS test 2: unlisted category — DT fires on an image where the category
/// has neither GT nor a neg/not_exhaustive listing. The DT pair should be
/// silently dropped (not included in evaluation at all), so AP is unaffected.
#[test]
fn test_lvis_unlisted_category_not_penalized() {
    // Image A: has GT + matching DT (correct).
    // Image B: no GT, cat not listed anywhere, but DT fires.
    // Expected: the DT on image B is dropped; AP equals the single-image case.
    let gt_ds = dataset(
        vec![img(1), img(2)], // neither image lists neg or not_exhaustive
        vec![Category {
            frequency: Some("f".into()),
            ..cat(1, "cat1")
        }],
        vec![ann(1, [0.0, 0.0, 20.0, 20.0])], // GT only on image A
    );
    let dt_ds = dataset(
        vec![img(1), img(2)],
        vec![cat(1, "cat1")],
        vec![
            det(101, [0.0, 0.0, 20.0, 20.0], 0.9), // matches GT on image A
            det(102, [0.0, 0.0, 20.0, 20.0], 0.8).in_img(2), // fires on image B — should be dropped
        ],
    );

    let coco_gt_two = COCO::from_dataset(gt_ds.clone());
    let coco_dt_two = COCO::from_dataset(dt_ds);

    let mut ev_two = COCOeval::new_lvis(coco_gt_two, coco_dt_two, IouType::Bbox);
    ev_two.run().expect("evaluable inputs");

    // Baseline: only image A with its GT and matching DT (perfect AP = 1.0).
    let gt_ds_one = dataset(
        vec![img(1)],
        vec![Category {
            frequency: Some("f".into()),
            ..cat(1, "cat1")
        }],
        vec![ann(1, [0.0, 0.0, 20.0, 20.0])],
    );
    let dt_ds_one = dataset(
        vec![img(1)],
        vec![cat(1, "cat1")],
        vec![det(101, [0.0, 0.0, 20.0, 20.0], 0.9)],
    );

    let mut ev_one = COCOeval::new_lvis(
        COCO::from_dataset(gt_ds_one),
        COCO::from_dataset(dt_ds_one),
        IouType::Bbox,
    );
    ev_one.run().expect("evaluable inputs");

    let ap_two = ev_two.get_results(None, false)["AP"];
    let ap_one = ev_one.get_results(None, false)["AP"];

    assert!(
        (ap_two - ap_one).abs() < 1e-6,
        "Unlisted DT on image B should not change AP: two-image AP={ap_two:.6}, one-image AP={ap_one:.6}"
    );
}

/// LVIS test 3: not_exhaustive_category_ids — unmatched DTs in a
/// not-exhaustively-checked image are ignored (not FP).
#[test]
fn test_lvis_not_exhaustive_unmatched_ignored() {
    // 1 image, 1 category.
    // GT: 1 annotation (area=400).
    // DT: 2 detections — DT1 matches GT (TP), DT2 is unmatched.
    // Image has cat 1 in not_exhaustive_category_ids.
    // DT2 must be ignored → precision at recall=1 stays 1.0 → AP = 1.0.
    let gt_ds = dataset(
        vec![Image {
            not_exhaustive_category_ids: vec![1], // not_exhaustive for cat 1
            ..img(1)
        }],
        vec![Category {
            frequency: Some("c".into()),
            ..cat(1, "cat1")
        }],
        vec![ann(1, [0.0, 0.0, 20.0, 20.0])], // area 400
    );
    let dt_ds = dataset(
        vec![img(1)],
        vec![cat(1, "cat1")],
        vec![
            det(101, [0.0, 0.0, 20.0, 20.0], 0.9), // matches GT
            det(102, [0.0, 0.0, 10.0, 10.0], 0.5), // area 100, unmatched — should be ignored
        ],
    );

    let mut ev = COCOeval::new_lvis(
        COCO::from_dataset(gt_ds),
        COCO::from_dataset(dt_ds),
        IouType::Bbox,
    );
    ev.run().expect("evaluable inputs");

    let ap = ev.get_results(None, false)["AP"];
    assert!(
        (ap - 1.0).abs() < 1e-6,
        "Unmatched DT in not_exhaustive image should be ignored; AP should be 1.0, got {ap}"
    );
}

/// `params.cat_ids` narrowed between `evaluate()` and `accumulate()` makes a
/// one-slot K axis. The frequency groups used to be frozen at `evaluate()`
/// with positions 0..3, so APf read position 2 of a one-slot array: another
/// cell's precision, or out of bounds.
#[test]
fn lvis_frequency_groups_follow_the_accumulated_k_axis() {
    let (gt, dt) = lvis_pair();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.params.cat_ids = vec![3];
    ev.accumulate();
    ev.summarize();
    let r = lvis_results(&ev);
    assert_eq!(r["APr"], -1.0, "category 1 is not on the K axis");
    assert_eq!(r["APc"], -1.0, "category 2 is not on the K axis");
    assert_close(r["APf"], 1.0);

    // Reordered rather than narrowed: every bucket must still find its own
    // category, not the one that used to sit at its position.
    let (gt, dt) = lvis_pair();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.params.cat_ids = vec![3, 1];
    ev.accumulate();
    ev.summarize();
    let r = lvis_results(&ev);
    assert_close(r["APr"], 1.0);
    assert_eq!(r["APc"], -1.0);
    assert_close(r["APf"], 1.0);
}

/// A pooled (`use_cats = false`) LVIS run has one K slot and no category on
/// it. The batch path reported the frequency groups as `-1.0`; the streaming
/// path built them from `params.cat_ids` anyway and indexed past the slot.
#[test]
fn streaming_lvis_without_categories_reports_no_frequency_groups() {
    let (gt, _) = lvis_pair();
    let boxes = [
        [0.0, 0.0, 20.0, 20.0],
        [50.0, 50.0, 20.0, 20.0],
        [100.0, 100.0, 20.0, 20.0],
    ];
    let dts: Vec<Annotation> = (1..=3)
        .map(|c| det_box_without_id(1, c, boxes[c as usize - 1], 0.9))
        .collect();

    let mut params = EvalMode::Lvis.default_params(IouType::Bbox);
    params.use_cats = false;
    let mut se = StreamingEval::new(params, EvalMode::Lvis, gt.dataset.categories.clone()).unwrap();
    se.update(
        gt.dataset.images.clone(),
        gt.dataset.annotations.clone(),
        dts.clone(),
    )
    .unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();

    let dt = gt.load_res_anns(dts).unwrap();
    let mut batch = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    batch.params.use_cats = false;
    batch.run().expect("evaluable inputs");

    let s = lvis_results(&streamed);
    let b = lvis_results(&batch);
    assert_eq!(s, b);
    assert_eq!(s["APr"], -1.0);
    assert_eq!(s["APc"], -1.0);
    assert_eq!(s["APf"], -1.0);
    assert_close(s["AP"], 1.0);
}

#[test]
fn lvis_caps_detections_per_image_like_lvis_api() {
    let (images, categories, gt_anns, dt_anns) = over_300_fixture();
    let gt = COCO::from_dataset(Dataset {
        images: images.clone(),
        annotations: gt_anns.clone(),
        categories: categories.clone(),
        ..Default::default()
    });
    let dt = gt.load_res_anns(dt_anns.clone()).unwrap();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    let stats = ev.stats().unwrap().to_vec();
    // Order: AP, AP50, AP75, APs, APm, APl, APr, APc, APf, AR@300, ...
    assert!((stats[0] - 2.0 / 3.0).abs() < 1e-12, "AP {}", stats[0]);
    assert_eq!(stats[6], 0.0, "APr");
    assert!((stats[9] - 2.0 / 3.0).abs() < 1e-12, "AR@300 {}", stats[9]);

    // The streaming path runs the same `evaluate()` per batch, so an image
    // over the cap streams to the same numbers.
    let mut se = StreamingEval::new(
        EvalMode::Lvis.default_params(IouType::Bbox),
        EvalMode::Lvis,
        categories,
    )
    .unwrap();
    se.update(images, gt_anns, dt_anns).unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();
    assert_eq!(streamed.stats().unwrap(), stats.as_slice());
}

/// A results set already capped by `cap_detections_per_image` (Python
/// `LVISResults`) is evaluated as is, as lvis-api's `LVISEval` takes an
/// `LVISResults` unchanged: `max_dets=-1` (`None`) and `1000` both keep cat 1's
/// tied detection, so AP = APr = 1 where the default 300 cap gives 2/3 and 0.
/// A cap of 300 matches the uncapped-input result.
#[test]
fn lvis_keeps_a_results_set_capped_by_the_caller() {
    let (images, categories, gt_anns, dt_anns) = over_300_fixture();
    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: gt_anns,
        categories,
        ..Default::default()
    });
    let run = |max_det: Option<usize>| {
        let dt = gt
            .load_res_anns(dt_anns.clone())
            .unwrap()
            .cap_detections_per_image(max_det);
        let mut ev = COCOeval::new_lvis(gt.clone(), dt, IouType::Bbox);
        ev.evaluate().expect("evaluable inputs");
        ev.accumulate();
        ev.summarize();
        ev.stats().unwrap().to_vec()
    };
    for max_det in [None, Some(1000)] {
        let stats = run(max_det);
        assert!(
            (stats[0] - 1.0).abs() < 1e-12,
            "{max_det:?}: AP {}",
            stats[0]
        );
        assert!(
            (stats[6] - 1.0).abs() < 1e-12,
            "{max_det:?}: APr {}",
            stats[6]
        );
    }
    let stats = run(Some(300));
    assert!((stats[0] - 2.0 / 3.0).abs() < 1e-12, "AP {}", stats[0]);
    assert_eq!(stats[6], 0.0, "APr");
}

/// The per-image cap is lvis-api's `LVISResults` default — 300 — whatever
/// `params.max_dets` says, because `LVISEval` wraps a raw results list in
/// `LVISResults(lvis_gt, results)` without passing its own `max_dets`.
/// `StreamingEval` used to cap at `params.max_det()` instead, so a streaming
/// run with `max_dets = [1000]` kept cat 1's tied detection that the batch
/// path (and lvis-api) drops, and `[100]` dropped two hundred more.
#[test]
fn lvis_streaming_caps_like_batch_with_custom_max_dets() {
    let (images, categories, gt_anns, dt_anns) = over_300_fixture();
    for max_dets in [vec![100], vec![1000]] {
        let mut params = EvalMode::Lvis.default_params(IouType::Bbox);
        params.max_dets.clone_from(&max_dets);

        let gt = COCO::from_dataset(Dataset {
            images: images.clone(),
            annotations: gt_anns.clone(),
            categories: categories.clone(),
            ..Default::default()
        });
        let dt = gt.load_res_anns(dt_anns.clone()).unwrap();
        let mut batch = COCOeval::new_lvis(gt, dt, IouType::Bbox);
        batch.params = params.clone();
        batch.evaluate().expect("evaluable inputs");
        batch.accumulate();
        batch.summarize();

        let mut se = StreamingEval::new(params, EvalMode::Lvis, categories.clone()).unwrap();
        se.update(images.clone(), gt_anns.clone(), dt_anns.clone())
            .unwrap();
        let mut streamed = se.finalize();
        streamed.accumulate();
        streamed.summarize();

        let stats = batch.stats().unwrap();
        assert_eq!(streamed.stats().unwrap(), stats, "max_dets = {max_dets:?}");
        assert_eq!(
            stats[6], 0.0,
            "max_dets = {max_dets:?}: APr after the 300 cap"
        );
    }
}

/// The `Arc` form of the cap — what Python's `cap_detections_per_image` calls
/// on its shared dataset — used to copy the whole set on every call before
/// looking at it. It now hands the same set back when capping would change
/// nothing, and otherwise evaluates exactly like the by-value form.
#[test]
fn lvis_shared_cap_copies_only_when_it_changes_something() {
    use std::sync::Arc;
    let (images, categories, gt_anns, dt_anns) = over_300_fixture();
    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: gt_anns,
        categories,
        ..Default::default()
    });

    // Image 2's single detection: nothing over any cap.
    let small = Arc::new(
        gt.load_res_anns(dt_anns[dt_anns.len() - 1..].to_vec())
            .unwrap(),
    );
    for max_det in [Some(300), Some(1000), None] {
        let capped = Arc::clone(&small).cap_detections_per_image_shared(max_det);
        assert!(Arc::ptr_eq(&capped, &small), "{max_det:?}: no copy");
    }

    // Image 1 holds 302: every cap changes what LVIS evaluates.
    let full = Arc::new(gt.load_res_anns(dt_anns.clone()).unwrap());
    for (max_det, ap) in [(Some(300), 2.0 / 3.0), (Some(1000), 1.0), (None, 1.0)] {
        let capped = Arc::clone(&full).cap_detections_per_image_shared(max_det);
        assert!(!Arc::ptr_eq(&capped, &full), "{max_det:?}");
        let mut ev = COCOeval::new_lvis(gt.clone(), capped, IouType::Bbox);
        ev.evaluate().expect("evaluable inputs");
        ev.accumulate();
        ev.summarize();
        let stats = ev.stats().unwrap();
        assert!(
            (stats[0] - ap).abs() < 1e-12,
            "{max_det:?}: AP {}",
            stats[0]
        );
    }
}

/// LVIS drops annotations with `area <= 0` or non-finite area, matching
/// `lvis-api`'s `LVISEval._prepare()` -> `LVIS.get_ann_ids()` (`0 < area < inf`).
/// A sole zero-area GT also removes its category from `img_pl`, so positive-area
/// detections on a non-negative category are dropped too.
#[test]
fn lvis_drops_zero_area_gt_and_dt() {
    let images = vec![lvis_image(1, vec![2]), lvis_image(2, vec![])];
    let categories = vec![
        Category {
            id: 1,
            name: "cat1".into(),
            frequency: Some("f".into()),
            ..Default::default()
        },
        Category {
            id: 2,
            name: "cat2".into(),
            frequency: Some("c".into()),
            ..Default::default()
        },
    ];
    let gt_anns = vec![
        ann(1, [10.0, 10.0, 40.0, 40.0]),
        ann(2, [60.0, 60.0, 0.0, 20.0]),
        ann(3, [20.0, 20.0, 20.0, 0.0]).in_img(2).in_cat(2),
        ann(4, [5.0, 5.0, 30.0, 30.0]).in_img(2),
    ];
    let dt_anns = vec![
        lvis_ann(1, 1, [10.0, 10.0, 0.0, 20.0], Some(0.99)),
        lvis_ann(1, 2, [20.0, 20.0, 20.0, 0.0], Some(0.98)),
        lvis_ann(1, 1, [10.0, 10.0, 40.0, 40.0], Some(0.90)),
        lvis_ann(2, 1, [5.0, 5.0, 30.0, 30.0], Some(0.85)),
        lvis_ann(2, 2, [20.0, 20.0, 20.0, 20.0], Some(0.95)),
    ];
    let gt = COCO::from_dataset(Dataset {
        images: images.clone(),
        annotations: gt_anns.clone(),
        categories: categories.clone(),
        ..Default::default()
    });
    let dt = gt.load_res_anns(dt_anns.clone()).unwrap();
    let mut batch = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    batch.evaluate().expect("evaluable inputs");
    batch.accumulate();
    batch.summarize();

    let res = lvis_results(&batch);
    assert_close(res["AP"], 1.0);
    assert_close(res["APf"], 1.0);
    assert_eq!(res["APc"], -1.0, "cat2 has no positive-area GT");
    assert_close(res["AR@300"], 1.0);

    // StreamingEval in LVIS mode agrees with batch evaluation.
    let params = EvalMode::Lvis.default_params(IouType::Bbox);
    let mut se = StreamingEval::new(params, EvalMode::Lvis, categories).unwrap();
    se.update(images, gt_anns, dt_anns).unwrap();
    let mut streamed = se.finalize();
    streamed.accumulate();
    streamed.summarize();
    assert_eq!(streamed.stats().unwrap(), batch.stats().unwrap());
}

/// An empty-mask segmentation detection (`area == 0`) is dropped in LVIS segm.
#[test]
fn lvis_segm_drops_empty_mask_detection() {
    use hotcoco::types::Segmentation;
    let images = vec![lvis_image(1, vec![])];
    let categories = vec![Category {
        id: 1,
        name: "cat1".into(),
        frequency: Some("f".into()),
        ..Default::default()
    }];
    let poly = vec![vec![10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0]];
    let gt_anns = vec![Annotation {
        id: 1,
        image_id: 1,
        category_id: 1,
        segmentation: Some(Segmentation::Polygon(poly.clone())),
        bbox: Some([10.0, 10.0, 40.0, 40.0]),
        area: Some(1600.0),
        ..Default::default()
    }];
    let empty_rle = hotcoco::mask::encode(&vec![0u8; 200 * 200], 200, 200).unwrap();
    let dt_anns = vec![
        Annotation {
            image_id: 1,
            category_id: 1,
            segmentation: Some(Segmentation::CompressedRle {
                size: [empty_rle.h, empty_rle.w],
                counts: hotcoco::mask::rle_to_string(&empty_rle),
            }),
            score: Some(0.99),
            ..Default::default()
        },
        Annotation {
            image_id: 1,
            category_id: 1,
            segmentation: Some(Segmentation::Polygon(poly)),
            score: Some(0.80),
            ..Default::default()
        },
    ];
    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: gt_anns,
        categories,
        ..Default::default()
    });
    let dt = gt.load_res_anns(dt_anns).unwrap();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Segm);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    let res = lvis_results(&ev);
    assert_close(res["AP"], 1.0);
    assert_close(res["AR@300"], 1.0);
}

/// `LVISResults` caps each image at 300 detections *before* `LVISEval._prepare()`
/// applies its `0 < area < inf` filter: a high-scoring zero-area detection
/// still occupies one of the 300 slots and can push out a valid detection.
#[test]
fn lvis_per_image_cap_runs_before_zero_area_filter() {
    let images = vec![lvis_image(1, vec![])];
    let categories = vec![Category {
        id: 1,
        name: "cat1".into(),
        frequency: Some("f".into()),
        ..Default::default()
    }];
    let gt_anns = vec![ann(1, [10.0, 10.0, 40.0, 40.0])];
    // 300 zero-area detections at score 0.99 consume all 300 slots, pushing
    // out the single valid TP at score 0.50.
    let mut dt_anns: Vec<Annotation> = (0..300)
        .map(|_| lvis_ann(1, 1, [0.0, 0.0, 0.0, 10.0], Some(0.99)))
        .collect();
    dt_anns.push(lvis_ann(1, 1, [10.0, 10.0, 40.0, 40.0], Some(0.50)));

    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: gt_anns,
        categories,
        ..Default::default()
    });
    let dt = gt.load_res_anns(dt_anns).unwrap();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    let res = lvis_results(&ev);
    assert_eq!(res["AP"], 0.0, "valid TP pushed out by zero-area dets");
    assert_eq!(res["AR@300"], 0.0, "valid TP pushed out by zero-area dets");
}

/// `LVISeval::iou_matrices()` aligns with `eval_imgs()` when zero-area GTs and
/// DTs are present (and returns `None` when either side has only zero-area
/// annotations).
#[test]
fn lvis_iou_matrices_align_with_eval_imgs_on_zero_area() {
    let images = vec![lvis_image(1, vec![]), lvis_image(2, vec![])];
    let categories = vec![Category {
        id: 1,
        name: "cat1".into(),
        frequency: Some("f".into()),
        ..Default::default()
    }];
    let gt_anns = vec![
        ann(1, [0.0, 0.0, 0.0, 20.0]), // zero-area GT first (tests index shift)
        ann(2, [10.0, 10.0, 40.0, 40.0]), // valid GT
        ann(3, [10.0, 10.0, 0.0, 10.0]).in_img(2), // only zero-area GT on img 2
    ];
    let dt_anns = vec![
        lvis_ann(1, 1, [0.0, 0.0, 0.0, 20.0], Some(0.99)), // zero-area DT first
        lvis_ann(1, 1, [10.0, 10.0, 40.0, 40.0], Some(0.85)), // exact match on valid GT
        lvis_ann(2, 1, [10.0, 10.0, 20.0, 20.0], Some(0.90)), // valid DT, only zero-area GT
    ];
    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: gt_anns,
        categories,
        ..Default::default()
    });
    let dt = gt.load_res_anns(dt_anns).unwrap();
    let mut ev = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let eval_imgs = ev.eval_imgs();
    let ious = ev.iou_matrices();
    let all_range = ev.params.area_ranges[0].range;
    for ((img_id, cat_id), mat) in ious {
        let cell = eval_imgs
            .iter()
            .flatten()
            .find(|e| e.image_id == img_id && e.category_id == cat_id && e.area_rng == all_range);
        match (cell, mat) {
            (Some(e), Some(m)) => {
                assert_eq!(m.rows(), e.dt_ids.len(), "img {img_id} cat {cat_id} rows");
                assert_eq!(m.cols(), e.gt_ids.len(), "img {img_id} cat {cat_id} cols");
                // Valid DT matched valid GT exactly (IoU 1.0).
                assert_close(m.row(0).unwrap()[0], 1.0);
            }
            (Some(e), None) => {
                assert!(e.dt_ids.is_empty() || e.gt_ids.is_empty());
            }
            (None, None) => {}
            (None, Some(m)) => panic!(
                "img {img_id} cat {cat_id} has IoU matrix {}x{} without evalImg",
                m.rows(),
                m.cols()
            ),
        }
    }
}

/// With `max_dets = [0]`, DT-only images still produce an `EvalImg` record with
/// empty `dt_ids` (matching pycocotools) in both COCO and LVIS modes without
/// tripping any debug assert.
#[test]
fn max_dets_zero_keeps_dt_only_eval_img() {
    let images = vec![lvis_image(1, vec![1])];
    let categories = vec![Category {
        id: 1,
        name: "cat1".into(),
        frequency: Some("f".into()),
        ..Default::default()
    }];
    let gt = COCO::from_dataset(Dataset {
        images,
        annotations: vec![],
        categories,
        ..Default::default()
    });
    let dt = gt
        .load_res_anns(vec![lvis_ann(1, 1, [10.0, 10.0, 20.0, 20.0], Some(0.9))])
        .unwrap();

    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        let mut ev = match mode {
            EvalMode::Lvis => COCOeval::new_lvis(gt.clone(), dt.clone(), IouType::Bbox),
            _ => COCOeval::new(gt.clone(), dt.clone(), IouType::Bbox),
        };
        ev.params.max_dets = vec![0];
        ev.evaluate().expect("evaluable inputs");
        ev.accumulate();
        let all_range = ev.params.area_ranges[0].range;
        let cell = ev
            .eval_imgs()
            .iter()
            .flatten()
            .find(|e| e.image_id == 1 && e.category_id == 1 && e.area_rng == all_range);
        let cell = cell.unwrap_or_else(|| panic!("{mode:?}: expected EvalImg for DT-only image"));
        assert!(cell.dt_ids.is_empty(), "{mode:?}: max_dets=0 keeps no dts");
    }
}
