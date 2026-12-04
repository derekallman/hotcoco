//! `COCOeval` on boxes, masks, keypoints, and oriented boxes: `evaluate`,
//! `accumulate`, `summarize`, F-scores, and the input checks that run first.
//!
//! Many of these pin a case where a run produced a plausible wrong number:
//! IoU rows and columns shifting past an annotation with no geometry, a
//! threshold read by position instead of by value, an area derived on the
//! wrong side of the rule.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::Arc;

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{COCO, COCOeval};

use crate::support::{
    AnnExt, ann, assert_close, assert_eval_invariants, cat, dataset, det, det_box_without_id,
    fixture_eval, fixtures_dir, gt_box, gt_dataset, image_with_dims, img, ioa_of, iou_of,
    keypoint_datasets, lvis_pair, numbered_cat, rect_mask, segm_datasets, square, stats,
    summarized, tie_heavy_datasets, two_category_eval,
};

/// Helper to run bbox eval and return the 12 summary stats.
fn run_bbox_eval(coco_gt: COCO, coco_dt: COCO) -> Vec<f64> {
    let mut coco_eval = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    coco_eval.evaluate().expect("evaluable inputs");
    coco_eval.accumulate();
    coco_eval.summarize();
    coco_eval
        .stats()
        .expect("summarize should set stats")
        .to_vec()
}

// ── f_scores tests ────────────────────────────────────────────────────────────

fn make_perfect_eval() -> COCOeval {
    // One image, one GT bbox, one perfectly matching DT.
    let bbox = [10.0, 10.0, 50.0, 50.0];
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, bbox)],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![det(1, bbox, 1.0)],
    ));
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev
}

// ---------------------------------------------------------------------------
// Threshold-epsilon policy (pycocotools' `min(t, 1-1e-10)` match floor)
// ---------------------------------------------------------------------------

/// One image, one GT and one DT, both category 1, bboxes as given.
fn one_box_pair(
    image_id: u64,
    gt_bbox: [f64; 4],
    dt_bbox: [f64; 4],
) -> (Image, Annotation, Annotation) {
    let img = Image {
        id: image_id,
        file_name: format!("img{image_id}.jpg"),
        height: 200,
        width: 200,
        ..Default::default()
    };
    let gt = Annotation {
        id: image_id * 10,
        image_id,
        category_id: 1,
        bbox: Some(gt_bbox),
        area: Some(gt_bbox[2] * gt_bbox[3]),
        ..Default::default()
    };
    let dt = Annotation {
        id: image_id * 10 + 1,
        image_id,
        category_id: 1,
        bbox: Some(dt_bbox),
        area: Some(dt_bbox[2] * dt_bbox[3]),
        score: Some(0.9),
        ..Default::default()
    };
    (img, gt, dt)
}

// ---------------------------------------------------------------------------
// Segmentation (mask IoU) and keypoints (OKS) end-to-end evaluation
//
// Until these tests, `IouType::Segm` appeared zero times in this suite and
// `Keypoints` once (a provenance check) — `cargo test` never ran mask IoU or
// OKS through evaluate → accumulate → summarize, and real-data parity is
// local-only, so CI stayed green through a segm/keypoints regression. The
// fixtures are hand-computable: rectangle masks (exact pixel counts) and
// single-keypoint OKS values derived in the comments.
// ---------------------------------------------------------------------------

/// Shared P/R arithmetic for the two-detection fixtures below.
///
/// Both the segm and keypoints tests stage the same shape: two GTs, DT1 a
/// perfect match (similarity 1.0, score 0.9) and DT2 clearing only the 0.50
/// threshold (score 0.8). Per IoU threshold on the 0.50:0.05:0.95 grid:
///
/// - t = 0.50: both DTs are TPs. The PR curve reaches (recall 1.0,
///   precision 1.0) → 101-point AP = 1.0, recall = 1.0.
/// - t ≥ 0.55 (9 thresholds): DT1 TP, DT2 FP, ranked [TP@0.9, FP@0.8].
///   Recall stops at 0.5 with precision 1.0 there; the interpolated precision
///   envelope is 1.0 for the 51 recall grid points ≤ 0.50 and 0 above
///   → AP = 51/101, recall = 0.5.
///
/// So AP = (101 + 9·51)/1010 = 56/101 ≈ 0.554455, AP50 = 1.0,
/// AP75 = 51/101 ≈ 0.504950, and mean recall over the sweep
/// = (1.0 + 9·0.5)/10 = 0.55.
const AP_FULL_SWEEP: f64 = (101.0 + 9.0 * 51.0) / 1010.0;

const AP_AT_075: f64 = 51.0 / 101.0;

const AR_FULL_SWEEP: f64 = 0.55;

/// Assert a stats vector against hand-derived expectations, treating the
/// `-1.0` "not computed" sentinel as exact — a sentinel that arrives as a
/// nearby score, or vice versa, must fail even inside the tolerance.
fn assert_stats(stats: &[f64], expected: &[f64], names: &[&str]) {
    assert_eq!(stats.len(), expected.len(), "stats length");
    for (i, (&got, &exp)) in stats.iter().zip(expected.iter()).enumerate() {
        let name = names[i];
        if exp == -1.0 {
            assert_eq!(got, -1.0, "{name}: expected the -1.0 sentinel, got {got}");
        } else {
            assert!(
                (got - exp).abs() < 1e-9,
                "{name}: got {got:.9}, expected {exp:.9}"
            );
            assert_ne!(got, -1.0, "{name}: real score expected, got the sentinel");
        }
    }
}

const BBOX_SEGM_KEYS: [&str; 12] = [
    "AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
];

/// Ground-truth annotation with geometry; `bbox: None` models a real dataset's
/// geometry-less record.
fn ann_maybe_box(id: u64, bbox: Option<[f64; 4]>) -> Annotation {
    Annotation {
        id,
        image_id: 1,
        category_id: 1,
        bbox,
        area: bbox.map(|b| b[2] * b[3]),
        ..Default::default()
    }
}

/// Detection — an [`ann`] carrying a score.
fn det_maybe_box(id: u64, bbox: Option<[f64; 4]>, score: f64) -> Annotation {
    Annotation {
        score: Some(score),
        ..ann_maybe_box(id, bbox)
    }
}

fn coco_from(anns: Vec<Annotation>) -> COCO {
    COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, Some((200, 200)))],
        annotations: anns,
        categories: vec![cat(1, "thing")],
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------
// Found by tests/fuzz_dropin.py: a keypoint GT without `num_keypoints`
// read the field as 0 and was ignored — every ground truth in a file that
// omits the field, so keypoint AP scored a dataset with nothing to match.
// ---------------------------------------------------------------------------

fn keypoint_pair(with_num_keypoints: bool) -> (COCO, COCO) {
    // 17 COCO keypoints, five labeled, the rest absent.
    let mut kps = vec![0.0; 51];
    for k in 0..5 {
        kps[k * 3] = 10.0 + k as f64;
        kps[k * 3 + 1] = 10.0 + k as f64;
        kps[k * 3 + 2] = 2.0;
    }
    let gt_ann = Annotation {
        id: 1,
        image_id: 1,
        category_id: 1,
        bbox: Some([5.0, 5.0, 20.0, 20.0]),
        area: Some(400.0),
        keypoints: Some(kps),
        num_keypoints: with_num_keypoints.then_some(5),
        ..Default::default()
    };
    let dt_ann = Annotation {
        score: Some(0.9),
        num_keypoints: None,
        ..gt_ann.clone()
    };
    (coco_from(vec![gt_ann]), coco_from(vec![dt_ann]))
}

#[test]
fn test_bbox_evaluation_runs() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut coco_eval = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    coco_eval.evaluate().expect("evaluable inputs");
    coco_eval.accumulate();

    let eval = coco_eval.accumulated().expect("Accumulate should set eval");

    // Verify dimensions
    assert_eq!(eval.shape.t, 10); // IoU thresholds
    assert_eq!(eval.shape.r, 101); // recall thresholds
    assert_eq!(eval.shape.k, 2); // categories
    assert_eq!(eval.shape.a, 4); // area ranges
    assert_eq!(eval.shape.m, 3); // max_dets

    // The precision array should have valid values (not all -1)
    let has_valid = eval.precision.iter().any(|&v| v >= 0.0);
    assert!(has_valid, "Should have some valid precision values");

    // Check that recall is non-negative for at least some entries
    let has_recall = eval.recall.iter().any(|&v| v >= 0.0);
    assert!(has_recall, "Should have some valid recall values");

    // For perfect matches at IoU=0.5 (dt bboxes closely match gt),
    // we should get high AP values
    // At IoU=0.5, our detections are good matches
    let ap_50_idx = eval.precision_idx(0, 0, 0, 0, 2); // t=0 (IoU=0.5), r=0, k=0 (cat), a=0 (all), m=2 (maxDet=100)
    let ap_50 = eval.precision[ap_50_idx];
    assert!(
        ap_50 > 0.0,
        "AP@0.5 for category 'cat' should be positive, got {}",
        ap_50
    );
}

#[test]
fn test_summarize_prints() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut coco_eval = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    coco_eval.evaluate().expect("evaluable inputs");
    coco_eval.accumulate();

    // `summarize_lines` is what `summarize()` prints; asserting on the strings
    // means this covers the formatting contract instead of only "did not panic",
    // which is all it did before.
    let lines = coco_eval.summarize_lines();
    assert_eq!(
        lines.len(),
        12,
        "bbox summary is 12 lines, got:\n{}",
        lines.join("\n")
    );

    for line in &lines {
        assert!(
            line.starts_with(" Average Precision") || line.starts_with(" Average Recall"),
            "unexpected summary line: {line:?}"
        );
        assert!(
            line.contains("IoU=") && line.contains("area=") && line.contains("maxDets="),
            "summary line is missing its parameter annotation: {line:?}"
        );
        // Every line ends in a formatted metric — `-1.000` for "not computed",
        // otherwise a value in [0, 1]. A NaN or an unformatted float shows up here.
        let value = line
            .rsplit('=')
            .next()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(|| panic!("summary line has no parseable value: {line:?}"));
        assert!(
            value == -1.0 || (0.0..=1.0).contains(&value),
            "summary value {value} is neither the -1.0 sentinel nor in [0, 1]: {line:?}"
        );
    }

    // stats() is populated as a side effect and must agree with what was printed.
    assert_eq!(coco_eval.stats().expect("summarize sets stats").len(), 12);
}

/// Regression test for the iscrowd-vs-gt_ignore matching bug.
///
/// When a non-crowd GT is area-ignored (area outside the evaluated range),
/// it can be matched once by a detection (making that detection "ignored"),
/// but must NOT be re-matched by additional detections. Only crowd GTs
/// allow re-matching. The bug let area-ignored non-crowd GTs absorb
/// multiple detections as "ignored" instead of counting them as FP,
/// which inflated AP for medium/large area ranges.
#[test]
fn test_area_ignored_gt_does_not_absorb_multiple_detections() {
    // One image, one category, custom area range [500, 1e10].
    // GT_A: area 400, non-crowd → area-ignored (below 500)
    // GT_B: area 10000 → in range
    let gt_dataset = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [10.0, 10.0, 20.0, 20.0]),   // area 400 → area-ignored
            ann(2, [50.0, 50.0, 100.0, 100.0]), // area 10000 → in range
        ],
    );

    // DT1: matches GT_A exactly (IoU 1.0), area=400 (out of range), score=0.9
    //       → matches area-ignored GT_A → DT1 is "ignored"
    // DT2: overlaps GT_A (IoU 0.8, asserted below), area=500 (in range), score=0.8
    //       With fix: GT_A already matched, not crowd → can't re-match → FP
    //       With bug: GT_A is "ignorable" → re-match → DT2 also "ignored"
    // DT3: matches GT_B perfectly, area=10000 (in range), score=0.7 → TP
    //
    // Crucially, DT2 (the FP) has higher score than DT3 (the TP), so
    // the FP appears before the TP in the precision-recall curve,
    // reducing AP from 1.0 to ~0.5.
    assert!((iou_of([10.0, 10.0, 25.0, 20.0], [10.0, 10.0, 20.0, 20.0]) - 0.8).abs() < 1e-12);
    let dt_dataset = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            det(101, [10.0, 10.0, 20.0, 20.0], 0.9),
            det(102, [10.0, 10.0, 25.0, 20.0], 0.8),
            det(103, [50.0, 50.0, 100.0, 100.0], 0.7),
        ],
    );

    let coco_gt = COCO::from_dataset(gt_dataset);
    let coco_dt = COCO::from_dataset(dt_dataset);

    let mut coco_eval = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    // Custom area range: [500, 1e10] so GT_A (area=400) is area-ignored
    coco_eval.params.area_ranges = vec![hotcoco::AreaRange {
        label: "custom".into(),
        range: [500.0, 1e10],
    }];
    coco_eval.evaluate().expect("evaluable inputs");
    coco_eval.accumulate();

    let eval = coco_eval.accumulated().unwrap();
    let m_idx = eval.shape.m - 1;

    // Correct behavior:
    //   Sorted by score: DT1(0.9), DT2(0.8), DT3(0.7)
    //   DT1 matches area-ignored GT_A → DT1 is "ignored".
    //   DT2 overlaps GT_A (IoU≈0.8) but GT_A already matched and not crowd → skip.
    //   DT2 unmatched, area=500 in range → FP.
    //   DT3 matches GT_B → TP.
    //   Non-ignored dets: DT2(FP, score=0.8), DT3(TP, score=0.7).
    //   AP@0.5 ≈ 0.5 (FP before TP in ranking).
    //
    // Buggy behavior (gt_ignore instead of iscrowd):
    //   DT2 re-matches area-ignored GT_A → DT2 also "ignored".
    //   Non-ignored dets: only DT3(TP). AP@0.5 = 1.0.
    let ap_sum: f64 = (0..eval.shape.r)
        .map(|r| {
            let idx = eval.precision_idx(0, r, 0, 0, m_idx);
            let p = eval.precision[idx];
            if p < 0.0 { 0.0 } else { p }
        })
        .sum();
    let ap = ap_sum / eval.shape.r as f64;

    assert!(
        ap < 0.9,
        "AP should be ~0.5 (with FP counted), got {ap:.4}. \
         If AP ≈ 1.0, area-ignored non-crowd GT is incorrectly absorbing multiple detections."
    );
    assert!(ap > 0.3, "AP should be ~0.5, got {ap:.4}");
}

/// Edge case test fixture covering crowd re-matching, bbox at origin,
/// tied scores, all-FP images, all-miss images, area boundaries, and
/// empty categories.
#[test]
fn test_edge_cases() {
    let gt_path = fixtures_dir().join("edge_gt.json");
    let dt_path = fixtures_dir().join("edge_dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load edge GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load edge DT");

    let stats = run_bbox_eval(coco_gt, coco_dt);
    assert_eq!(stats.len(), 12);

    // Expected values from running the evaluator on the edge fixtures.
    // The fixture exercises:
    // - Crowd GT re-matching (image 1): 3 dets match crowd, none are FP
    // - Bbox at origin [0,0,20,20] (image 2): correct zero-length RLE run handling
    // - Tied scores 0.5 (image 3): deterministic matching of 2 non-overlapping GTs
    // - All-FP (image 4): cat=2 dets with no GT → precision=0 for cat 2
    // - All-miss (image 5): 2 GTs with no dets → recall=0
    // - Area boundaries (image 6): 32²=1024 (medium), 96²=9216 (large boundary)
    // - Empty category (cat 3): no GT, no DT → does not affect metrics
    #[rustfmt::skip]
    let expected: &[f64] = &[
        0.712871,  // AP @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
        0.712871,  // AP @[ IoU=0.50      | area=   all | maxDets=100 ]
        0.712871,  // AP @[ IoU=0.75      | area=   all | maxDets=100 ]
        0.663366,  // AP @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
        1.000000,  // AP @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
        1.000000,  // AP @[ IoU=0.50:0.95 | area= large | maxDets=100 ]
        0.428571,  // AR @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ]
        0.714286,  // AR @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ]
        0.714286,  // AR @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
        0.666667,  // AR @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
        1.000000,  // AR @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
        1.000000,  // AR @[ IoU=0.50:0.95 | area= large | maxDets=100 ]
    ];

    let tol = 1e-4;
    for (i, (&got, &exp)) in stats.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < tol,
            "stats[{i}] mismatch: got {got:.6}, expected {exp:.6}"
        );
    }
}

/// Test that crowd GTs allow re-matching by multiple detections.
/// All detections overlapping a crowd GT should be "ignored" (not FP).
#[test]
fn test_crowd_rematching() {
    let gt_dataset = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, [10.0, 10.0, 50.0, 50.0]).crowd()],
    );

    // 3 detections, all nested inside the crowd region.
    let dt_dataset = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            det(101, [10.0, 10.0, 50.0, 50.0], 0.9),
            det(102, [12.0, 12.0, 48.0, 48.0], 0.8),
            det(103, [15.0, 15.0, 45.0, 45.0], 0.7),
        ],
    );

    let coco_gt = COCO::from_dataset(gt_dataset);
    let coco_dt = COCO::from_dataset(dt_dataset);

    let mut coco_eval = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    coco_eval.evaluate().expect("evaluable inputs");
    coco_eval.accumulate();

    let eval = coco_eval.accumulated().unwrap();
    let m_idx = eval.shape.m - 1; // maxDets=100

    // With only a crowd GT and no non-crowd GTs:
    // - All 3 detections should match the crowd GT (re-matching allowed)
    // - All 3 detections become "ignored" (matched to crowd)
    // - No non-ignored detections remain → no FPs
    // - But also no non-crowd GT → recall is -1 (undefined)
    //
    // The key assertion: recall should be -1 (no non-crowd GT to measure against)
    // and precision entries should all be -1 (no valid recall points).
    let recall_idx = eval.recall_idx(0, 0, 0, m_idx); // t=0, k=0, a=0, m=maxDets
    let recall = eval.recall[recall_idx];
    assert!(
        recall < 0.0,
        "Recall should be -1 (no non-crowd GT), got {recall:.4}"
    );

    // Verify no FPs: if crowd re-matching is broken, some detections would be
    // FP and precision would show valid (non-negative) values at some recall points.
    // With correct behavior, all precision values should be -1.
    let all_neg = (0..eval.shape.r).all(|r| {
        let idx = eval.precision_idx(0, r, 0, 0, m_idx);
        eval.precision[idx] < 0.0
    });
    assert!(
        all_neg,
        "All precision values should be -1 (no non-crowd GT), \
         but some are non-negative — crowd re-matching may be broken"
    );
}

/// Test that 0-based annotation/image/category IDs work correctly.
/// Previously, `dt_matches`/`gt_matches` used 0 as the "unmatched" sentinel,
/// so a valid match to annotation id=0 was treated as unmatched → false positive.
#[test]
fn test_zero_based_ids() {
    let gt_path = fixtures_dir().join("zero_gt.json");
    let dt_path = fixtures_dir().join("zero_dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load zero GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load zero DT");

    let stats = run_bbox_eval(coco_gt, coco_dt);

    // Perfect detections for all 3 GTs → AP and AR should be 1.0
    let ap = stats[0]; // AP @[ IoU=0.50:0.95 | area=all | maxDets=100 ]
    let ap50 = stats[1]; // AP @[ IoU=0.50 | area=all | maxDets=100 ]
    let ar100 = stats[8]; // AR @[ IoU=0.50:0.95 | area=all | maxDets=100 ]
    assert!(
        (ap - 1.0).abs() < 1e-6,
        "AP should be 1.0 for perfect detections with 0-based IDs, got {ap:.6}"
    );
    assert!(
        (ap50 - 1.0).abs() < 1e-6,
        "AP@0.5 should be 1.0, got {ap50:.6}"
    );
    assert!(
        (ar100 - 1.0).abs() < 1e-6,
        "AR@100 should be 1.0, got {ar100:.6}"
    );
}

/// Test that `load_res` unconditionally reassigns annotation IDs.
#[test]
fn test_zero_based_ids_load_res() {
    let gt_path = fixtures_dir().join("zero_gt.json");
    let dt_path = fixtures_dir().join("zero_dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load zero GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load zero DT");

    // load_res should assign IDs 1, 2, 3 unconditionally
    let ids: Vec<u64> = coco_dt.dataset.annotations.iter().map(|a| a.id).collect();
    assert_eq!(
        ids,
        vec![1, 2, 3],
        "load_res should assign 1-indexed IDs unconditionally"
    );
}

/// Regression test: sparse evaluate() + grouped accumulate() must produce identical metrics
/// to the previous dense implementation.
///
/// Expected values were captured from the edge fixtures on the `main` branch before the
/// sparse refactor and cross-validated with the `test_edge_cases` test above.
/// Running `data/bench_parity.py` against val2017 further confirms parity with pycocotools
/// (bbox ≤1e-4, segm ≤2e-4, keypoints exact).
#[test]
fn empty_image_category_pairs_do_not_change_metrics() {
    // The premise the sparse evaluation path rests on: `collect_sparse_pairs`
    // drives evaluation from the annotation index, skipping every (image,
    // category) pair with neither ground truth nor a detection. That is only
    // sound if such pairs contribute nothing — so pad the dataset with them and
    // require the metrics to come out bit-identical.
    //
    // This test used to be `test_evaluate_sparse_matches_dense`, which claimed to
    // compare the sparse path against "the previously-verified dense
    // implementation". There is no dense implementation — it was removed — so the
    // body simply re-asserted `test_edge_cases`' twelve constants against the same
    // fixture, and no second computation ever ran.
    let coco_gt = COCO::new(&fixtures_dir().join("edge_gt.json")).expect("Failed to load edge GT");
    let coco_dt = coco_gt
        .load_res(&fixtures_dir().join("edge_dt.json"))
        .expect("Failed to load edge DT");
    let baseline = run_bbox_eval(coco_gt, coco_dt);

    // Same data, plus images that carry no annotations at all and a category that
    // appears in no annotation — pure empty pairs, nothing else changed.
    let mut gt = COCO::new(&fixtures_dir().join("edge_gt.json"))
        .expect("Failed to load edge GT")
        .dataset
        .clone();
    let next_img_id = gt.images.iter().map(|i| i.id).max().unwrap_or(0) + 1;
    for k in 0..5 {
        gt.images.push(img(next_img_id + k));
    }
    let next_cat_id = gt.categories.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    gt.categories.push(cat(next_cat_id, "never_annotated"));

    let padded_gt = COCO::from_dataset(gt);
    let padded_dt = padded_gt
        .load_res(&fixtures_dir().join("edge_dt.json"))
        .expect("Failed to load edge DT against padded GT");
    let padded = run_bbox_eval(padded_gt, padded_dt);

    assert_eq!(baseline.len(), padded.len());
    for (i, (&base, &pad)) in baseline.iter().zip(padded.iter()).enumerate() {
        assert_eq!(
            base, pad,
            "stats[{i}] changed when empty (image, category) pairs were added: \
             {base} -> {pad}"
        );
    }
}

#[test]
fn test_f_scores_empty_before_accumulate() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("load DT");
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    assert!(ev.f_scores(1.0).is_empty());
}

#[test]
fn test_f_scores_keys_and_range() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("load DT");
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();

    let f1 = ev.f_scores(1.0);
    assert_eq!(f1.len(), 3);
    assert!(f1.contains_key("F1") && f1.contains_key("F1_50") && f1.contains_key("F1_75"));
    for (k, v) in &f1 {
        assert!((0.0..=1.0).contains(v), "{k} = {v} outside [0, 1]");
    }

    // beta variant gets correct key prefix
    let fb = ev.f_scores(0.5);
    assert!(fb.contains_key("F0.5") && fb.contains_key("F0.5_50") && fb.contains_key("F0.5_75"));
}

#[test]
fn test_f_scores_perfect_detection() {
    let scores = make_perfect_eval().f_scores(1.0);
    assert!((scores["F1"] - 1.0).abs() < 1e-9, "F1={}", scores["F1"]);
    assert!(
        (scores["F1_50"] - 1.0).abs() < 1e-9,
        "F1_50={}",
        scores["F1_50"]
    );
}

#[test]
fn test_accumulate_unchanged_after_refactor() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).unwrap();
    let coco_dt = coco_gt.load_res(&dt_path).unwrap();

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();

    // The name promises numeric stability across a refactor, so pin the numbers.
    // Asserting only the array shape and "some value is non-negative" would pass
    // with every metric wrong, which is what it did before.
    //
    // These twelve come from **pycocotools** on this same fixture, not from a
    // recording of hotcoco's own output — a snapshot would pin whatever the code
    // happened to do on the day it was written, including a bug. Regenerate with:
    //
    //   uv run python -c "from pycocotools.coco import COCO; \
    //     from pycocotools.cocoeval import COCOeval; \
    //     gt=COCO('crates/hotcoco/tests/fixtures/gt.json'); \
    //     dt=gt.loadRes('crates/hotcoco/tests/fixtures/dt.json'); \
    //     e=COCOeval(gt,dt,'bbox'); e.evaluate().expect("evaluable inputs"); e.accumulate(); e.summarize()"
    ev.summarize();
    let stats = ev.stats().expect("summarize sets stats");

    #[rustfmt::skip]
    let expected: &[f64] = &[
        0.908416,  // AP  @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
        1.000000,  // AP  @[ IoU=0.50      | area=   all | maxDets=100 ]
        1.000000,  // AP  @[ IoU=0.75      | area=   all | maxDets=100 ]
        0.925743,  // AP  @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
        0.900000,  // AP  @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
       -1.000000,  // AP  @[ IoU=0.50:0.95 | area= large | maxDets=100 ]
        0.791667,  // AR  @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ]
        0.908333,  // AR  @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ]
        0.908333,  // AR  @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
        0.925000,  // AR  @[ IoU=0.50:0.95 | area= small | maxDets=100 ]
        0.900000,  // AR  @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]
       -1.000000,  // AR  @[ IoU=0.50:0.95 | area= large | maxDets=100 ]
    ];

    assert_eq!(stats.len(), expected.len());
    for (i, (&got, &exp)) in stats.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "stats[{i}]: got {got:.6}, expected {exp:.6}"
        );
    }

    let eval = ev.accumulated().unwrap();
    assert_eq!(eval.shape.t, 10);
    assert_eq!(eval.shape.k, 2);
}

// =============================================================================
// OBB (Oriented Bounding Box) evaluation tests
// =============================================================================

/// One ground truth and one detection in category 1, each given as
/// `(bbox, area, obb)`, run through an OBB evaluation; returns the 12 stats.
fn obb_stats(gt: ([f64; 4], f64, [f64; 5]), dt: ([f64; 4], f64, [f64; 5]), score: f64) -> Vec<f64> {
    let one = |(bbox, area, obb): ([f64; 4], f64, [f64; 5]), score| {
        COCO::from_dataset(dataset(
            vec![img(1)],
            vec![cat(1, "vehicle")],
            vec![Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some(bbox),
                area: Some(area),
                obb: Some(Box::new(obb)),
                score,
                ..Default::default()
            }],
        ))
    };
    let mut ev = COCOeval::new(one(gt, None), one(dt, Some(score)), IouType::Obb);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    ev.stats().unwrap().to_vec()
}

#[test]
fn test_obb_eval_basic() {
    // GT: one rotated box, DT: same box with high score → AP ≈ 1.0
    let b = (
        [90.0, 90.0, 220.0, 120.0],
        20000.0,
        [200.0, 150.0, 200.0, 100.0, 0.3],
    );
    let stats = obb_stats(b, b, 0.99);
    // 12 metrics (same as bbox)
    assert_eq!(stats.len(), 12, "OBB should produce 12 metrics");
    // AP should be 1.0 (perfect detection)
    assert!(
        stats[0] > 0.99,
        "AP should be ~1.0 for identical OBBs, got {}",
        stats[0]
    );
}

#[test]
fn test_obb_eval_no_overlap() {
    // GT and DT have non-overlapping OBBs → AP = 0 (or -1)
    let stats = obb_stats(
        (
            [0.0, 0.0, 50.0, 50.0],
            2500.0,
            [25.0, 25.0, 50.0, 50.0, 0.0],
        ),
        (
            [700.0, 500.0, 50.0, 50.0],
            2500.0,
            [725.0, 525.0, 50.0, 50.0, 0.0],
        ),
        0.9,
    );
    assert_eq!(stats.len(), 12);
    // There *is* a ground truth (2500 px², medium), so AP is a computed 0.0 —
    // not the -1.0 "not computed" sentinel the old `<= 0.0` also accepted.
    assert_eq!(
        stats[0], 0.0,
        "AP must be exactly 0.0 for non-overlapping OBBs (-1.0 would mean the \
         cell was never computed)"
    );
    assert_eq!(stats[4], 0.0, "APm: the medium GT was evaluated and missed");
    assert_eq!(stats[3], -1.0, "APs: no small GT, so the sentinel");
}

/// At `iou_thr == 1.0`, pycocotools searches from `min(t, 1-1e-10)`, so a pair
/// whose IoU lies in `[1-1e-10, 1.0)` still matches. hotcoco applies the same
/// clamp in the detection `evaluate()` path via
/// `primitives::greedy::coco_match_floor`.
///
/// Image 1 is *near*-identical: a 100x100 GT against a 100 x 100.000000005 DT,
/// giving IoU = 1/(1 + 5e-11) ~= 1 - 5e-11, which sits above the 1-1e-10 floor
/// but strictly below 1.0. Image 2 is exactly identical (IoU exactly 1.0).
///
/// Clamped (correct): both match, AP = 1.0.
/// Unclamped (pre-1.0 behavior): only image 2 matches, AP = 0.5.
#[test]
fn test_match_floor_clamped_at_iou_threshold_one() {
    let (img1, gt1, dt1) = one_box_pair(
        1,
        [0.0, 0.0, 100.0, 100.0],
        [0.0, 0.0, 100.0, 100.000000005],
    );
    let (img2, gt2, dt2) = one_box_pair(2, [0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 100.0]);

    let categories = vec![Category {
        id: 1,
        name: "thing".into(),
        ..Default::default()
    }];

    let gt_dataset = Dataset {
        info: None,
        images: vec![img1.clone(), img2.clone()],
        annotations: vec![gt1, gt2],
        categories: categories.clone(),
        licenses: vec![],
    };
    let dt_dataset = Dataset {
        info: None,
        images: vec![img1, img2],
        annotations: vec![dt1, dt2],
        categories,
        licenses: vec![],
    };

    let coco_gt = COCO::from_dataset(gt_dataset);
    let coco_dt = COCO::from_dataset(dt_dataset);

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.params.iou_thrs = vec![1.0];
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();

    let ap = ev.stats().expect("stats")[0];
    assert!(
        (ap - 1.0).abs() < 1e-12,
        "AP at iou_thr=1.0 should be 1.0 with the pycocotools match floor \
         (got {ap}); 0.5 means the near-identical pair was not matched, i.e. \
         the min(t, 1-1e-10) clamp is missing"
    );
}

/// The clamp must be inert below 1.0 — otherwise it would perturb the default
/// 0.50:0.05:0.95 sweep, which is the whole reason it is safe to apply.
#[test]
fn test_match_floor_is_inert_below_one() {
    use hotcoco::primitives::greedy::coco_match_floor;
    for t in [0.0, 0.1, 0.5, 0.75, 0.95, 0.99, 0.999999] {
        assert_eq!(coco_match_floor(t), t, "clamp must not fire at t={t}");
    }
    assert_eq!(coco_match_floor(1.0), 1.0 - 1e-10);
}

#[test]
fn eval_invariants_hold_across_fixtures() {
    for (gt_name, dt_name) in [
        ("gt.json", "dt.json"),
        ("edge_gt.json", "edge_dt.json"),
        ("zero_gt.json", "zero_dt.json"),
    ] {
        let gt = COCO::new(&fixtures_dir().join(gt_name)).unwrap();
        let dt = gt.load_res(&fixtures_dir().join(dt_name)).unwrap();
        let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
        ev.run().expect("evaluable inputs");

        assert_eval_invariants(&ev, gt_name);

        // Summary metrics obey the same domain as the cells they average.
        for (i, &v) in ev.stats().unwrap().iter().enumerate() {
            assert!(
                v == -1.0 || (0.0..=1.0).contains(&v),
                "{gt_name}: stats[{i}] = {v} outside [0,1] and not the -1.0 sentinel"
            );
        }
    }
}

/// Evaluation must be independent of the rayon thread count, bitwise.
///
/// It is today — verified across 1/2/4/8 threads on val2017 — because no float
/// accumulation runs in parallel: every `par_iter` either collects by index or
/// reduces `u64` counters, and the `f64` sums in `summarize` and `counts` walk a
/// deterministically-ordered slice. But that holds by discipline, not by a guard,
/// and `tests/integration/architecture.rs` does not forbid a future `par_iter().sum::<f64>()`.
/// Float addition is not associative, so such a reduction would make AP depend on
/// how rayon happened to split the work.
#[test]
fn evaluation_is_independent_of_thread_count() {
    fn eval_on(threads: usize) -> Vec<f64> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        pool.install(|| {
            let gt = COCO::new(&fixtures_dir().join("edge_gt.json")).unwrap();
            let dt = gt.load_res(&fixtures_dir().join("edge_dt.json")).unwrap();
            run_bbox_eval(gt, dt)
        })
    }

    let single = eval_on(1);
    for threads in [2usize, 3, 4, 8] {
        let many = eval_on(threads);
        assert_eq!(single.len(), many.len());
        for (i, (&a, &b)) in single.iter().zip(many.iter()).enumerate() {
            // Bitwise, not approximate: the claim is determinism, and a tolerance
            // would pass for exactly the parallel float reduction this forbids.
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "stats[{i}] differs between 1 thread ({a}) and {threads} threads ({b})"
            );
        }
    }
}

/// `accumulate()`'s arrays must be independent of the rayon thread count,
/// bitwise, on a dataset where the order of tied detections decides the answer.
///
/// `evaluation_is_independent_of_thread_count` above checks the twelve summary
/// numbers on a small fixture. This one checks every `precision`, `recall`,
/// `scores`, and `ap_all_points` entry, plus a filtered re-accumulation through
/// `slice_by`, on a dataset built to have equal scores across images and
/// categories with a true positive on one side of a tie and a false positive on
/// the other. The bucketing that feeds the stable score sort is built in
/// parallel runs whose boundaries move with the thread count; a run concatenated
/// out of order swaps tied detections between images and moves a precision
/// value. `tie_heavy_datasets` supplies the ties.
#[test]
fn accumulate_arrays_are_independent_of_thread_count() {
    let (gt_ds, dt_ds) = tie_heavy_datasets();
    let slices: HashMap<String, Vec<u64>> = HashMap::from([
        (
            "odd".to_string(),
            (1..=12u64).filter(|i| i % 2 == 1).collect(),
        ),
        ("first-third".to_string(), (1..=4u64).collect()),
    ]);

    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        pool.install(|| {
            let coco_gt = COCO::from_dataset(gt_ds.clone());
            let coco_dt = COCO::from_dataset(dt_ds.clone());
            let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
            ev.params.max_dets = vec![1, 5, 100];
            ev.evaluate().expect("evaluable inputs");
            ev.accumulate();
            let sliced = ev.slice_by(slices.clone()).expect("slice_by");
            (
                ev.accumulated().expect("accumulate sets eval").clone(),
                sliced.slices,
            )
        })
    };

    let assert_bits_eq = |name: &str, threads: usize, a: &[f64], b: &[f64]| {
        assert_eq!(
            a.len(),
            b.len(),
            "{name}: length differs at {threads} threads"
        );
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            // Bitwise, not approximate: the claim is determinism.
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{name}[{i}] differs between 1 thread ({x}) and {threads} threads ({y})"
            );
        }
    };

    let (single, single_slices) = run(1);
    // Precondition: the arrays carry real curves, not only sentinels.
    assert!(single.precision.iter().any(|&p| p > 0.0 && p < 1.0));
    for threads in [2usize, 3, 5, 8, 16] {
        let (many, many_slices) = run(threads);
        assert_bits_eq("precision", threads, &single.precision, &many.precision);
        assert_bits_eq("recall", threads, &single.recall, &many.recall);
        assert_bits_eq("scores", threads, &single.scores, &many.scores);
        assert_bits_eq(
            "ap_all_points",
            threads,
            &single.ap_all_points,
            &many.ap_all_points,
        );
        assert_eq!(single_slices.len(), many_slices.len());
        for (sa, sb) in single_slices.iter().zip(&many_slices) {
            assert_eq!(sa.name, sb.name);
            assert_eq!(sa.metrics.len(), sb.metrics.len());
            for ((ka, va), (kb, vb)) in sa.metrics.iter().zip(&sb.metrics) {
                assert_eq!(ka, kb);
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "slice {} metric {ka} differs between 1 thread ({va}) and {threads} threads ({vb})",
                    sa.name
                );
            }
        }
    }
}

/// A results set built from a dataset — the way a `COCO` assigned a dict is —
/// never passed through `load_res`, so the evaluator refuses the NaN score
/// itself, with the same words.
#[test]
fn evaluate_rejects_a_nan_score_the_loader_never_saw() {
    let cats = vec![cat(1, "a")];
    let gt = dataset(
        vec![img(1)],
        cats.clone(),
        vec![ann(1, [10.0, 10.0, 50.0, 50.0])],
    );
    let mut bad = det(1, [10.0, 10.0, 50.0, 50.0], 0.9);
    bad.score = Some(f64::NAN);
    let dt = dataset(vec![img(1)], cats, vec![bad]);
    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Bbox,
    );
    let msg = match ev.evaluate() {
        Ok(()) => panic!("a NaN score must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("NaN score"),
        "error should name the problem, got: {msg}"
    );
    assert!(
        msg.contains("id 1, image_id 1"),
        "error should name the annotation, got: {msg}"
    );
}

/// pycocotools' `evaluateImg` skips a cell only when the raw ground-truth and
/// detection lists are *both* empty. A cell with detections but no ground
/// truth survives even when the area range ignores every detection: it has
/// nothing to match, but its detections still occupy ranks in the score order
/// `accumulate()` samples `scores` from. Two images, one category, the small
/// range: image 2's lone large detection at 0.9 must sit at rank 0, so the
/// score sampled at recall 0 is 0.9 — not image 1's 0.5 true positive.
#[test]
fn test_gt_less_all_ignored_cell_still_fills_score_ranks() {
    let categories = vec![cat(1, "object")];
    let gt_ds = dataset(
        vec![img(1), img(2)],
        categories.clone(),
        vec![ann(1, [0.0, 0.0, 10.0, 10.0])],
    );
    let dt_ds = dataset(
        vec![img(1), img(2)],
        categories,
        vec![
            det(1, [0.0, 0.0, 10.0, 10.0], 0.5),
            det(2, [0.0, 0.0, 100.0, 100.0], 0.9).in_img(2),
        ],
    );
    let mut ev = COCOeval::new(
        COCO::from_dataset(gt_ds),
        COCO::from_dataset(dt_ds),
        IouType::Bbox,
    );
    ev.evaluate().expect("evaluable inputs");

    let small_idx = ev
        .params
        .area_range_idx("small")
        .expect("bbox params define a small range");
    let small = ev.params.area_ranges[small_idx].range;
    let cell = ev
        .eval_imgs()
        .iter()
        .flatten()
        .find(|e| e.image_id == 2 && e.area_rng == small)
        .expect(
            "a GT-less cell with every detection area-ignored is kept, as pycocotools keeps it",
        );
    assert_eq!(cell.gt_ids, Vec::<u64>::new());
    assert_eq!(cell.dt_ids, vec![2]);
    assert!(
        cell.dt_ignore.row(0).iter().all(|&ignored| ignored),
        "the large detection is area-ignored under small"
    );

    ev.accumulate();
    let eval = ev.accumulated().unwrap();
    let m_100 = ev.params.max_dets.iter().position(|&m| m == 100).unwrap();
    let at_recall_zero = eval.precision_idx(0, 0, 0, small_idx, m_100);
    assert_eq!(
        eval.scores[at_recall_zero], 0.9,
        "rank 0 belongs to the ignored detection, as in pycocotools"
    );
}

/// `max_dets` order must not change any number.
///
/// Before `Params::max_det()` owned the cap, `evaluate()` stamped eval_imgs
/// with `max_dets.last()` while `image_diagnostics` filtered on the maximum:
/// with `[100, 10, 1]` the filter matched nothing and diagnostics came back
/// empty. pycocotools sorts `maxDets` in-place; hotcoco keeps the caller's
/// order on the M axis, so equality here is by value, not by index.
#[test]
fn test_max_dets_order_is_irrelevant() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");

    let run = |max_dets: Vec<usize>| {
        let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
        let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");
        let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
        ev.params.max_dets = max_dets;
        ev.evaluate().expect("evaluable inputs");
        ev.accumulate();
        ev.summarize();
        ev
    };

    let sorted = run(vec![1, 10, 100]);
    let unsorted = run(vec![100, 10, 1]);

    // Summary metrics look up the M axis by value, so the stats vectors must
    // be identical element-for-element.
    assert_eq!(
        sorted.stats().expect("summarize sets stats"),
        unsorted.stats().expect("summarize sets stats"),
        "stats must not depend on max_dets order"
    );

    // The diagnostics filter is the site that used to disagree with the
    // evaluate() cap: it must find eval_imgs, not an empty intersection.
    let diag_sorted = sorted
        .image_diagnostics(0.5, 0.5)
        .expect("diagnostics on sorted max_dets");
    let diag_unsorted = unsorted
        .image_diagnostics(0.5, 0.5)
        .expect("diagnostics on unsorted max_dets");
    assert!(
        !diag_unsorted.images.is_empty(),
        "diagnostics must see eval_imgs regardless of max_dets order"
    );
    assert_eq!(
        diag_sorted.images.len(),
        diag_unsorted.images.len(),
        "diagnostics coverage must not depend on max_dets order"
    );
}

/// One shared score order per `(category, area)` must reproduce every per-cap
/// accumulation exactly.
///
/// `accumulate()` gathers each cell once at the largest cap, sorts once, and
/// derives each M slot by a stable filter on the detection's rank inside its
/// cell. The claim is that this equals pycocotools' per-`maxDet` recipe —
/// concatenate `dtScores[0:maxDet]`, mergesort — bit for bit, ties included. A
/// fresh single-cap run never takes the filter branch (its cap *is* the cap),
/// so it is an independent oracle for the filtered slices of a multi-cap run.
///
/// Ties are the whole burden — an unstable filter or a reversed tie-break moves
/// a precision value — and `tie_heavy_datasets` supplies them. Its cells hold
/// more detections than the middle cap, so both truncation and the filter fire.
#[test]
fn test_accumulate_shared_order_equals_per_cap_runs() {
    let (gt_ds, dt_ds) = tie_heavy_datasets();

    // `acc_max_dets` re-assigns the caps between `evaluate()` and
    // `accumulate()` — pycocotools' `accumulate(p)` idiom, which leaves cells
    // holding more detections than the current cap.
    let run = |max_dets: Vec<usize>, acc_max_dets: Option<Vec<usize>>| {
        let coco_gt = COCO::from_dataset(gt_ds.clone());
        let coco_dt = COCO::from_dataset(dt_ds.clone());
        let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
        ev.params.max_dets = max_dets;
        ev.evaluate().expect("evaluable inputs");
        if let Some(md) = acc_max_dets {
            ev.params.max_dets = md;
        }
        ev.accumulate();
        ev.accumulated().expect("accumulate sets eval").clone()
    };

    // Bit equality of one M slot against another, over all four arrays.
    fn assert_slot_eq(
        x: &hotcoco::AccumulatedEval,
        mx: usize,
        y: &hotcoco::AccumulatedEval,
        my: usize,
        what: &str,
    ) {
        let (sx, sy) = (&x.shape, &y.shape);
        assert_eq!(
            (sx.t, sx.r, sx.k, sx.a),
            (sy.t, sy.r, sy.k, sy.a),
            "{what}: shape"
        );
        for t in 0..sx.t {
            for k in 0..sx.k {
                for a in 0..sx.a {
                    let (i, j) = (x.recall_idx(t, k, a, mx), y.recall_idx(t, k, a, my));
                    assert_eq!(
                        x.recall[i].to_bits(),
                        y.recall[j].to_bits(),
                        "{what}: recall t={t} k={k} a={a}"
                    );
                    assert_eq!(
                        x.ap_all_points[i].to_bits(),
                        y.ap_all_points[j].to_bits(),
                        "{what}: ap_all_points t={t} k={k} a={a}"
                    );
                    for r in 0..sx.r {
                        let (i, j) = (
                            x.precision_idx(t, r, k, a, mx),
                            y.precision_idx(t, r, k, a, my),
                        );
                        assert_eq!(
                            x.precision[i].to_bits(),
                            y.precision[j].to_bits(),
                            "{what}: precision t={t} r={r} k={k} a={a}"
                        );
                        assert_eq!(
                            x.scores[i].to_bits(),
                            y.scores[j].to_bits(),
                            "{what}: scores t={t} r={r} k={k} a={a}"
                        );
                    }
                }
            }
        }
    }

    let fresh_1 = run(vec![1], None);
    let fresh_10 = run(vec![10], None);
    let fresh_100 = run(vec![100], None);
    let multi = run(vec![1, 10, 100], None);

    // The caps must be distinguishable, or the filtered slices prove nothing.
    assert!(
        fresh_1
            .precision
            .iter()
            .zip(&fresh_10.precision)
            .any(|(p, q)| p.to_bits() != q.to_bits()),
        "cap 1 and cap 10 must yield different curves"
    );
    assert!(
        fresh_10.precision.iter().any(|&p| p > 0.0 && p < 1.0),
        "curves must be non-trivial"
    );

    // Filtered slices (m < cap) against the unfiltered oracle.
    assert_slot_eq(&multi, 0, &fresh_1, 0, "[1,10,100] m=1 vs fresh [1]");
    assert_slot_eq(&multi, 1, &fresh_10, 0, "[1,10,100] m=10 vs fresh [10]");
    assert_slot_eq(&multi, 2, &fresh_100, 0, "[1,10,100] m=100 vs fresh [100]");

    // Caller order on the M axis is preserved, slot by slot.
    let permuted = run(vec![100, 1, 10], None);
    assert_slot_eq(
        &permuted,
        0,
        &multi,
        2,
        "[100,1,10] m=100 vs [1,10,100] m=100",
    );
    assert_slot_eq(&permuted, 1, &fresh_1, 0, "[100,1,10] m=1 vs fresh [1]");
    assert_slot_eq(&permuted, 2, &fresh_10, 0, "[100,1,10] m=10 vs fresh [10]");

    // Caps lowered after `evaluate()`: the gather truncates the stored cells to
    // the current cap, then the filter derives the smaller slot.
    let lowered = run(vec![1, 10, 100], Some(vec![10, 1]));
    assert_slot_eq(
        &lowered,
        0,
        &fresh_10,
        0,
        "evaluate [1,10,100] accumulate [10,1] m=10 vs fresh [10]",
    );
    assert_slot_eq(
        &lowered,
        1,
        &fresh_1,
        0,
        "evaluate [1,10,100] accumulate [10,1] m=1 vs fresh [1]",
    );

    // The image filter rides the same identity: a filtered accumulation is a
    // stable filter of the grouping's one order, so a slice's numbers must equal
    // a from-scratch evaluation of just those images — tie order included, since
    // the 0.70 TP (image 1) and FP (image 2) land in different halves.
    let mut ev = COCOeval::new(
        COCO::from_dataset(gt_ds.clone()),
        COCO::from_dataset(dt_ds.clone()),
        IouType::Bbox,
    );
    ev.evaluate().expect("evaluable inputs");
    let odd: Vec<u64> = (1..=12).filter(|i| i % 2 == 1).collect();
    let even: Vec<u64> = (1..=12).filter(|i| i % 2 == 0).collect();
    let sliced = ev
        .slice_by(
            vec![
                ("odd".to_string(), odd.clone()),
                ("even".to_string(), even.clone()),
            ]
            .into_iter()
            .collect(),
        )
        .expect("slice_by on an evaluated COCOeval");
    for (name, ids) in [("odd", odd), ("even", even)] {
        let slice = sliced
            .slices
            .iter()
            .find(|s| s.name == name)
            .expect("slice present");
        let mut fresh = COCOeval::new(
            COCO::from_dataset(gt_ds.clone()),
            COCO::from_dataset(dt_ds.clone()),
            IouType::Bbox,
        );
        fresh.params.img_ids = ids;
        fresh.run().expect("evaluable inputs");
        let expected = fresh.get_results(None, false);
        assert_eq!(
            slice.metrics.len(),
            expected.len(),
            "{name}: metric key sets"
        );
        for (key, &val) in &slice.metrics {
            assert_eq!(
                val.to_bits(),
                expected[key].to_bits(),
                "{name} {key}: slice {val} vs fresh subset {}",
                expected[key]
            );
        }
    }
}

/// Per-class AP, the F-scores and `report()`'s PR curves must read the M-axis
/// slot holding `max_det()`, not the last one.
///
/// `Params::max_dets` is the caller's list and hotcoco does not sort it (the
/// accumulated M axis follows the caller's order), so `[100, 10, 1]` puts the cap
/// at slot 0 while `[1, 10, 100]` puts it at slot 2. Three sites took
/// `shape.m - 1` regardless, which meant a single `report()` disagreed with
/// itself: the headline `AP` was computed at `maxDets = 100` and every per-class
/// `AP` beside it at `maxDets = 1`.
///
/// The scenario needs more than one detection per image per class, or the cap
/// makes no difference and the test passes against the defect.
#[test]
fn per_class_metrics_follow_max_det_not_the_last_slot() {
    let gt_ds = dataset(
        vec![img(1)],
        vec![cat(1, "a"), cat(2, "b")],
        vec![
            ann(1, [0.0, 0.0, 10.0, 10.0]),
            ann(2, [20.0, 0.0, 10.0, 10.0]),
            ann(3, [0.0, 20.0, 10.0, 10.0]).in_cat(2),
            ann(4, [20.0, 20.0, 10.0, 10.0]).in_cat(2),
        ],
    );
    // Two true positives per class. At maxDets = 1 only the top-scoring one
    // survives, halving recall and therefore AP.
    let dets = vec![
        det(1, [0.0, 0.0, 10.0, 10.0], 0.9),
        det(2, [20.0, 0.0, 10.0, 10.0], 0.8),
        det(3, [0.0, 20.0, 10.0, 10.0], 0.7).in_cat(2),
        det(4, [20.0, 20.0, 10.0, 10.0], 0.6).in_cat(2),
    ];

    let run = |max_dets: Vec<usize>| {
        let gt = COCO::from_dataset(gt_ds.clone());
        let dt = gt.load_res_anns(dets.clone()).unwrap();
        let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
        ev.params.max_dets = max_dets;
        ev.run().expect("evaluable inputs");
        let report = ev.report().unwrap();
        let per_class: Vec<f64> = report
            .per_class
            .values()
            .filter_map(|m| m.get("AP").copied())
            .collect();
        let f1 = ev.f_scores(1.0).get("F1").copied().unwrap();
        let curve = report.curves["pr@0.50"].clone();
        (report.metric("AP").unwrap(), per_class, f1, curve)
    };

    let (ap_sorted, per_class_sorted, f1_sorted, curve_sorted) = run(vec![1, 10, 100]);
    let (ap_unsorted, per_class_unsorted, f1_unsorted, curve_unsorted) = run(vec![100, 10, 1]);

    // The cap is the same value either way, so every one of these is the same
    // number — the ordering of `max_dets` is not a metric input.
    assert_eq!(
        ap_sorted, ap_unsorted,
        "headline AP must not depend on order"
    );
    assert_eq!(
        per_class_sorted, per_class_unsorted,
        "per-class AP diverged"
    );
    assert_eq!(f1_sorted, f1_unsorted, "F1 diverged");
    assert_eq!(curve_sorted, curve_unsorted, "PR curve diverged");

    // And the per-class values must agree with the headline they sit beside,
    // which is what a reader compares them against.
    assert!(
        !per_class_unsorted.is_empty(),
        "no per-class AP was reported"
    );
    for ap in &per_class_unsorted {
        assert!(
            (ap - ap_unsorted).abs() < 1e-12,
            "per-class AP {ap} disagrees with headline AP {ap_unsorted}"
        );
    }
}

/// `metric_defs()` is the catalog `metric_keys()` and `stats()` are projections
/// of, so all three must stay index-parallel. Renderers read `defs[i]` to label
/// `stats[i]`; if the two lists could differ in length or order, every label
/// would be one row off with nothing to catch it.
#[test]
fn metric_defs_align_with_metric_keys_and_stats() {
    let gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "a")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0])],
    ));
    let dt = gt
        .load_res_anns(vec![det(1, [0.0, 0.0, 10.0, 10.0], 0.9)])
        .unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.run().expect("evaluable inputs");

    let defs = ev.metric_defs();
    let keys = ev.metric_keys();
    let stats = ev.stats().unwrap();

    assert_eq!(defs.len(), keys.len());
    assert_eq!(defs.len(), stats.len());
    for (d, &k) in defs.iter().zip(&keys) {
        assert_eq!(d.name, k);
    }

    // The fields a renderer needs are readable, and describe the row they label.
    let ap50 = defs.iter().find(|d| d.name == "AP50").unwrap();
    assert!(ap50.ap);
    assert_eq!(ap50.iou_thr, Some(0.5));
    assert_eq!(ap50.area_lbl, "all");
    assert_eq!(ap50.max_det, 100);
    assert!(ap50.freq_group.is_none());

    // LVIS is the mode that populates the frequency axis.
    let gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "a")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0])],
    ));
    let dt = gt.load_res_anns(vec![]).unwrap();
    let lvis = COCOeval::new_lvis(gt, dt, IouType::Bbox);
    let apr = lvis
        .metric_defs()
        .into_iter()
        .find(|d| d.name == "APr")
        .unwrap();
    assert_eq!(apr.freq_group, Some(hotcoco::FreqGroup::Rare));
}

/// Segm end-to-end over pixel-exact rectangle masks.
///
/// Geometry (640×640 image, uncompressed RLEs from [`rect_mask`]):
/// - GT1 mask `[0,0,20,20]` (400 px); DT1 mask identical, score 0.9 → IoU 1.0.
/// - GT2 mask `[50,50,20,20]` (400 px); DT2 mask `[50,50,10,20]` (200 px),
///   score 0.8 → inter = 10·20 = 200, union = 400 + 200 − 200 = 400,
///   IoU = exactly 0.5 → matches at t = 0.50 only.
///
/// DT2's *bbox* is identical to GT2's (IoU 1.0), so a regression that silently
/// scored segm with bbox IoU reports AP = 1.0 here and fails.
///
/// Expected stats follow [`AP_FULL_SWEEP`]'s derivation. All GT areas are
/// 400 px² < 32² → "small" equals "all"; medium/large have no ground truth →
/// the −1.0 sentinel. AR@1 keeps only DT1 (top score), a TP at every
/// threshold over 2 GTs → 0.5.
#[test]
fn test_segm_eval_end_to_end() {
    let (gt, dt) = segm_datasets();

    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Segm,
    );
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();

    let stats = ev.stats().expect("summarize sets stats");
    let expected = [
        AP_FULL_SWEEP, // AP
        1.0,           // AP50 — both DTs match at t=0.50
        AP_AT_075,     // AP75 — DT2 (IoU 0.5) misses
        AP_FULL_SWEEP, // APs — every GT is small, so small == all
        -1.0,          // APm — no medium GT
        -1.0,          // APl — no large GT
        0.5,           // AR1 — top-1 is DT1, a TP at every t, over 2 GTs
        AR_FULL_SWEEP, // AR10
        AR_FULL_SWEEP, // AR100
        AR_FULL_SWEEP, // ARs
        -1.0,          // ARm
        -1.0,          // ARl
    ];
    assert_stats(stats, &expected, &BBOX_SEGM_KEYS);
}

/// The segm crowd branch: a crowd GT's similarity column is IoA
/// (intersection ÷ *detection* area), and detections matching it are ignored
/// rather than FPs.
///
/// Geometry (640×640, pixel-exact RLEs; bbox-IoA preconditions asserted with
/// the test-local oracle):
/// - GT1 mask `[0,0,50,50]`, `iscrowd` (2500 px).
/// - GT2 mask `[60,60,20,20]` (400 px).
/// - DT1 mask `[0,0,10,10]` (100 px), score 0.9 — wholly inside the crowd:
///   IoA = 100/100 = 1.0, while plain IoU = 100/2500 = 0.04.
/// - DT2 mask `[60,60,20,20]`, score 0.8 → IoU 1.0 with GT2.
///
/// With the IoA branch working, DT1 matches the crowd at every threshold and
/// is ignored; DT2 is the only ranked detection over the single counted GT →
/// AP = 1.0 across the sweep. If the crowd column used plain IoU, DT1 would be
/// an FP ranked above the TP and every AP would drop to 51/101 ≈ 0.505.
///
/// AR@1 pins the other side: the top-1 detection is the *ignored* DT1, so no
/// TP survives the cut and recall is a real 0.0 — not the −1.0 sentinel.
#[test]
fn test_segm_eval_crowd_uses_ioa() {
    assert!((ioa_of([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 50.0, 50.0]) - 1.0).abs() < 1e-12);
    assert!(iou_of([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 50.0, 50.0]) < 0.05);

    let gt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [0.0, 0.0, 50.0, 50.0])
                .crowd()
                .mask(rect_mask(640, 640, 0, 0, 50, 50)),
            ann(2, [60.0, 60.0, 20.0, 20.0]).mask(rect_mask(640, 640, 60, 60, 20, 20)),
        ],
    );
    let dt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            det(101, [0.0, 0.0, 10.0, 10.0], 0.9).mask(rect_mask(640, 640, 0, 0, 10, 10)),
            det(102, [60.0, 60.0, 20.0, 20.0], 0.8).mask(rect_mask(640, 640, 60, 60, 20, 20)),
        ],
    );

    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Segm,
    );
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();

    let stats = ev.stats().expect("summarize sets stats");
    let expected = [
        1.0,  // AP — the crowd absorbs DT1; DT2 is a clean TP
        1.0,  // AP50
        1.0,  // AP75
        1.0,  // APs — GT2 (400 px) is the only counted GT
        -1.0, // APm — the 2500 px crowd is in range but ignored → nothing counted
        -1.0, // APl
        0.0,  // AR1 — top-1 (DT1) is ignored: zero TPs over one counted GT
        1.0,  // AR10
        1.0,  // AR100
        1.0,  // ARs
        -1.0, // ARm
        -1.0, // ARl
    ];
    assert_stats(stats, &expected, &BBOX_SEGM_KEYS);
}

/// Polygon segmentations run the `fr_poly` rasterization path end-to-end.
///
/// Identical GT and DT polygons give IoU exactly 1.0 whatever the rasterizer
/// does with boundary pixels, so AP pins to 1.0 without depending on fill
/// rules. The `area` field (2000 px², from the 50×40 bbox) is what drives area
/// slicing: medium is computed, small degrades to the −1.0 sentinel.
#[test]
fn test_segm_eval_polygon_end_to_end() {
    let poly = || Segmentation::Polygon(vec![vec![10.0, 10.0, 60.0, 10.0, 60.0, 50.0, 10.0, 50.0]]);
    let gt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, [10.0, 10.0, 50.0, 40.0]).mask(poly())],
    );
    let dt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![det(101, [10.0, 10.0, 50.0, 40.0], 0.9).mask(poly())],
    );

    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Segm,
    );
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();

    let stats = ev.stats().expect("summarize sets stats");
    assert!(
        (stats[0] - 1.0).abs() < 1e-9,
        "AP for identical polygons: {}",
        stats[0]
    );
    assert_eq!(stats[3], -1.0, "APs: no small GT → sentinel");
    assert!(
        (stats[4] - 1.0).abs() < 1e-9,
        "APm: the 2000 px² GT is medium"
    );
}

/// Keypoints (OKS) end-to-end: evaluate → accumulate → summarize.
///
/// Fixture (one image, the default 17 COCO sigmas; σ₀ = 0.026 is the nose):
/// - GT1: 17 visible keypoints at `(100+i, 100)`, area 5000 (bbox 100×50).
///   DT1 (score 0.9) repeats them exactly → every per-keypoint e = 0 →
///   OKS = 1.0.
/// - GT2: only keypoint 0 visible, at `(300, 300)`; area 5000;
///   `num_keypoints` = 1. DT2 (score 0.8) puts keypoint 0 at `(304.2, 300)`,
///   off by d = 4.2. Per the pycocotools definition
///   (`vars = (2σ)²`, `e = d²/vars/(area+ε)/2`, `OKS = mean(exp(−e))`):
///   vars = 0.052² = 0.002704;
///   e = 4.2² / (0.002704 · 5000 · 2) = 17.64 / 27.04 ≈ 0.652367;
///   OKS = exp(−0.652367) ≈ 0.5208 → matches at t = 0.50, misses ≥ 0.55.
/// - Cross terms: the two poses are ~200–280 px apart, so every cross-OKS is
///   at most e^(−40) ≈ 0 and greedy matching pairs DT1↔GT1, DT2↔GT2.
///
/// The P/R arithmetic is then [`AP_FULL_SWEEP`]'s. Both GT areas are 5000 px²
/// → "medium" (32²..96²): APm/ARm equal all, large is the −1.0 sentinel.
/// Keypoint summaries have 10 rows (no small range), all at maxDets = 20.
#[test]
fn test_keypoints_eval_end_to_end() {
    // The OKS the fixture depends on, recomputed independently of the kernel
    // (area + f64::EPSILON ≈ area at this scale).
    let e = (4.2_f64 * 4.2) / (0.052_f64 * 0.052) / 5000.0 / 2.0;
    let oks = (-e).exp();
    assert!(
        oks > 0.51 && oks < 0.54,
        "fixture OKS must sit between the 0.50 and 0.55 thresholds: {oks}"
    );

    let (gt, dt) = keypoint_datasets(1);

    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Keypoints,
    );
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();

    let stats = ev.stats().expect("summarize sets stats");
    let keys = [
        "AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl",
    ];
    let expected = [
        AP_FULL_SWEEP, // AP
        1.0,           // AP50 — OKS 0.52 clears 0.50
        AP_AT_075,     // AP75 — OKS 0.52 misses 0.75
        AP_FULL_SWEEP, // APm — both GTs are medium, so medium == all
        -1.0,          // APl — no large GT
        AR_FULL_SWEEP, // AR (maxDets=20)
        1.0,           // AR50
        0.5,           // AR75
        AR_FULL_SWEEP, // ARm
        -1.0,          // ARl
    ];
    assert_stats(stats, &expected, &keys);
}

// ---------------------------------------------------------------------------
// A.3 — IoU row/column alignment with geometry-less annotations
// ---------------------------------------------------------------------------

/// A bbox-less ground truth between two valid ones must occupy a zero *column*
/// in the pair's IoU matrix, not vanish from it. Before the fix, the matrix
/// builders dropped it while `gather_pair` still counted it, so every later
/// ground truth read its neighbor's IoU column and the detection sitting
/// exactly on GT 3 went unmatched.
#[test]
fn bboxless_gt_between_valid_gts_does_not_shift_iou_columns() {
    let gt = coco_from(vec![
        ann_maybe_box(1, Some([0.0, 0.0, 10.0, 10.0])),
        ann_maybe_box(2, None), // no geometry — the column that used to vanish
        ann_maybe_box(3, Some([50.0, 50.0, 10.0, 10.0])),
    ]);
    let dt = coco_from(vec![
        det_maybe_box(101, Some([0.0, 0.0, 10.0, 10.0]), 0.9), // IoU 1.0 with GT 1
        det_maybe_box(102, Some([50.0, 50.0, 10.0, 10.0]), 0.8), // IoU 1.0 with GT 3
    ]);

    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let diag = ev.image_diagnostics(0.5, 0.5).unwrap();
    assert_eq!(
        diag.annotations.dt_match.get(&101),
        Some(&1),
        "detection 101 sits exactly on GT 1"
    );
    assert_eq!(
        diag.annotations.dt_match.get(&102),
        Some(&3),
        "detection 102 sits exactly on GT 3 and must not read GT 2's missing column"
    );
    // The geometry-less GT scores as an unmatched ground truth, not as a shift.
    assert_eq!(
        diag.annotations.gt_status.len(),
        3,
        "all three ground truths are classified"
    );
}

/// The detection-side twin: a bbox-less detection between two valid ones must
/// occupy a zero *row*, so the lower-scoring valid detection still reads its
/// own IoU row rather than falling off the end of a shortened matrix.
#[test]
fn bboxless_dt_between_valid_dts_does_not_shift_iou_rows() {
    let gt = coco_from(vec![
        ann_maybe_box(1, Some([0.0, 0.0, 10.0, 10.0])),
        ann_maybe_box(3, Some([50.0, 50.0, 10.0, 10.0])),
    ]);
    let dt = coco_from(vec![
        det_maybe_box(101, Some([0.0, 0.0, 10.0, 10.0]), 0.9), // IoU 1.0 with GT 1
        det_maybe_box(102, None, 0.85),                        // no geometry — zero row
        det_maybe_box(103, Some([50.0, 50.0, 10.0, 10.0]), 0.8), // IoU 1.0 with GT 3
    ]);

    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let diag = ev.image_diagnostics(0.5, 0.5).unwrap();
    assert_eq!(diag.annotations.dt_match.get(&101), Some(&1));
    assert_eq!(
        diag.annotations.dt_match.get(&103),
        Some(&3),
        "detection 103's row must not shift onto detection 102's missing slot"
    );
    use hotcoco::detection::DtStatus;
    assert_eq!(
        diag.annotations.dt_status.get(&102),
        Some(&DtStatus::Fp),
        "a geometry-less detection is an unmatched detection, not a shift"
    );
}

/// Same alignment contract on the direct `eval_imgs` surface: with the
/// geometry-less GT present, both detections match at every IoU threshold and
/// the matched ids are the geometrically correct ones.
#[test]
fn eval_imgs_matches_are_aligned_with_geometry_gaps() {
    let gt = coco_from(vec![
        ann_maybe_box(1, Some([0.0, 0.0, 10.0, 10.0])),
        ann_maybe_box(2, None),
        ann_maybe_box(3, Some([50.0, 50.0, 10.0, 10.0])),
    ]);
    let dt = coco_from(vec![
        det_maybe_box(101, Some([0.0, 0.0, 10.0, 10.0]), 0.9),
        det_maybe_box(102, Some([50.0, 50.0, 10.0, 10.0]), 0.8),
    ]);

    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    // area = "all" cell at the default cap.
    let cell = ev
        .eval_imgs()
        .iter()
        .flatten()
        .find(|e| e.area_rng == [0.0, 1e10])
        .expect("the all-area cell exists");

    for t_idx in 0..10 {
        assert!(cell.dt_matched[(t_idx, 0)], "dt 101 matched at t={t_idx}");
        assert!(cell.dt_matched[(t_idx, 1)], "dt 102 matched at t={t_idx}");
        assert_eq!(cell.dt_matches[(t_idx, 0)], 1);
        assert_eq!(cell.dt_matches[(t_idx, 1)], 3);
    }
}

// ---------------------------------------------------------------------------
// B — summarize: missing area label / max_det degrade to the -1.0 sentinel
// ---------------------------------------------------------------------------

/// Renaming the "small" area range must make `APs`/`ARs` report the `-1.0`
/// "not computed" sentinel — not silently reuse index 0, which is the "all"
/// slice wearing a per-size metric's name.
#[test]
fn missing_area_label_reports_sentinel_not_all_slice() {
    let mut ev = fixture_eval();
    for ar in &mut ev.params.area_ranges {
        if ar.label == "small" {
            ar.label = "tiny".to_string();
        }
    }
    ev.run().expect("evaluable inputs");

    let results = ev.get_results(None, false);
    assert!(
        results["AP"] >= 0.0,
        "headline AP is computable on the fixture"
    );
    assert_eq!(
        results["APs"], -1.0,
        "no 'small' range exists, so APs is not computed — it must not report the 'all' slice"
    );
    assert_eq!(results["ARs"], -1.0);
    // Pre-fix, APs silently equaled AP (both read index 0).
    assert_ne!(results["APs"], results["AP"]);
}

/// Empty `max_dets` must degrade — no metric is computable, every stat is the
/// sentinel — rather than panic, matching how the missing-area-label and
/// missing-threshold branches behave. `evaluate()` runs under
/// `Params::max_det()`'s fallback cap (100); with no M slots to report, every
/// summary stat is `-1.0`.
#[test]
fn empty_max_dets_degrades_to_sentinels_without_panicking() {
    let mut ev = fixture_eval();
    ev.params.max_dets = Vec::new();
    ev.run().expect("evaluable inputs"); // pre-fix: assert! panic inside evaluate()

    let stats = ev.stats().expect("summarize ran");
    assert_ne!(stats, Vec::<f64>::new());
    assert!(
        stats.iter().all(|&v| v == -1.0),
        "with no max-det slots nothing is computable; got {stats:?}"
    );
}

// ---------------------------------------------------------------------------
// E — F-score key naming: integer betas undecorated
// ---------------------------------------------------------------------------

#[test]
fn f_score_keys_use_minimal_digits() {
    let mut ev = fixture_eval();
    ev.run().expect("evaluable inputs");

    let f2 = ev.f_scores(2.0);
    assert!(
        f2.contains_key("F2") && f2.contains_key("F2_50") && f2.contains_key("F2_75"),
        "integer beta must print undecorated; got keys {:?}",
        f2.keys().collect::<Vec<_>>()
    );
    let fh = ev.f_scores(0.5);
    assert!(fh.contains_key("F0.5") && fh.contains_key("F0.5_50"));
}

// ---------------------------------------------------------------------------
// G — an annotation without `area` is evaluated with a derived one
// ---------------------------------------------------------------------------

/// A ground truth with no `area` used to read as 0, so every one landed in
/// `small`, while `StreamingEval` derived it. Batch evaluation now derives it
/// too: the mask's pixel count, or the box's `w × h` without a mask. The
/// caller's dataset keeps its missing areas; the evaluator fills its own copy.
#[test]
fn missing_areas_are_derived_and_the_callers_dataset_is_untouched() {
    let polygon = vec![vec![10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0]];
    let gt_anns = |with_area: Option<(f64, f64)>| {
        let mut small = ann_maybe_box(1, Some([10.0, 10.0, 10.0, 10.0]));
        small.segmentation = Some(Segmentation::Polygon(polygon.clone()));
        let mut medium = ann_maybe_box(2, Some([100.0, 100.0, 50.0, 50.0]));
        small.area = with_area.map(|a| a.0);
        medium.area = with_area.map(|a| a.1);
        vec![small, medium]
    };
    let dets = vec![
        det_maybe_box(1, Some([10.0, 10.0, 10.0, 10.0]), 0.9),
        det_maybe_box(2, Some([101.0, 101.0, 50.0, 50.0]), 0.8),
    ];
    let run = |gt: Arc<COCO>| {
        let dt = gt.load_res_anns(dets.clone()).unwrap();
        let mut ev = COCOeval::new(Arc::clone(&gt), dt, IouType::Bbox);
        ev.run().expect("evaluable inputs");
        ev.stats().unwrap().to_vec()
    };

    let missing = Arc::new(coco_from(gt_anns(None)));
    let mask_area = missing
        .ann_to_rle(&missing.dataset.annotations[0])
        .map(|rle| hotcoco::mask::area(&rle) as f64)
        .unwrap();
    let derived = run(Arc::clone(&missing));
    let given = run(Arc::new(coco_from(gt_anns(Some((mask_area, 2500.0))))));

    assert_eq!(derived, given);
    assert!(derived[4] >= 0.0, "the 50 x 50 box is medium: {derived:?}");
    assert!(missing.dataset.annotations.iter().all(|a| a.area.is_none()));
}

/// A detection with no `area` takes its box's first, the order `load_res`
/// derives a result's area in, not the mask-first order a ground truth takes.
/// A ground truth's fallbacks: a mask of no pixels does not count, a rotated
/// box counts as itself, not its envelope, and keypoints count only where
/// labeled — an unlabeled one sits at `(0, 0)`.
#[test]
fn missing_areas_follow_each_side_of_the_rule() {
    let mut boxed = det_maybe_box(1, Some([0.0, 0.0, 20.0, 20.0]), 0.9);
    boxed.area = None;
    boxed.segmentation = Some(Segmentation::Polygon(vec![vec![
        0.0, 0.0, 5.0, 0.0, 5.0, 5.0, 0.0, 5.0,
    ]]));
    let mut keypoints_only = ann_maybe_box(2, None);
    keypoints_only.keypoints = Some(vec![10.0, 10.0, 2.0, 30.0, 50.0, 2.0, 0.0, 0.0, 0.0]);
    let mut empty_polygon = ann_maybe_box(3, Some([100.0, 100.0, 50.0, 50.0]));
    empty_polygon.area = None;
    empty_polygon.segmentation = Some(Segmentation::Polygon(vec![]));
    let mut rotated = ann_maybe_box(4, Some([0.0, 0.0, 42.0, 42.0]));
    rotated.area = None;
    rotated.obb = Some(Box::new([
        21.0,
        21.0,
        30.0,
        30.0,
        std::f64::consts::FRAC_PI_4,
    ]));

    let gt = coco_from(vec![
        ann_maybe_box(1, Some([0.0, 0.0, 20.0, 20.0])),
        keypoints_only,
        empty_polygon,
        rotated,
    ]);
    let ev = COCOeval::new(gt, coco_from(vec![boxed]), IouType::Bbox);

    assert_eq!(ev.coco_dt().dataset.annotations[0].area, Some(400.0));
    let area = |id| ev.coco_gt().get_ann(id).unwrap().area;
    assert_eq!(area(2), Some(20.0 * 40.0));
    assert_eq!(area(3), Some(2500.0));
    assert_eq!(area(4), Some(900.0));
}

#[test]
fn num_keypoints_is_derived_when_absent() {
    let ann = Annotation {
        keypoints: Some(vec![1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 3.0, 1.0]),
        ..Default::default()
    };
    assert_eq!(
        ann.num_visible_keypoints(),
        2,
        "derived from visibility flags"
    );
    let explicit = Annotation {
        num_keypoints: Some(7),
        ..ann.clone()
    };
    assert_eq!(
        explicit.num_visible_keypoints(),
        7,
        "the field wins when present"
    );
    assert_eq!(Annotation::default().num_visible_keypoints(), 0);

    let stats = |with_field: bool| {
        let (gt, dt) = keypoint_pair(with_field);
        let mut ev = COCOeval::new(gt, dt, IouType::Keypoints);
        ev.evaluate().expect("evaluable inputs");
        ev.accumulate();
        ev.summarize_lines();
        ev.stats().unwrap().to_vec()
    };
    let with = stats(true);
    let without = stats(false);
    // A lone true positive's AP is the mean of `coco_precision(1, 0)` over the
    // grid, to within an ulp of the mean's rounding.
    let lone_tp = hotcoco::metrics::counts::average_precision(
        &[1.0],
        &[true],
        None,
        1,
        &hotcoco::params::default_rec_thrs(),
    );
    assert!(
        (with[0] - lone_tp).abs() <= f64::EPSILON,
        "identical keypoints must score a lone TP's AP: {} vs {lone_tp}",
        with[0]
    );
    assert_eq!(
        with, without,
        "omitting num_keypoints must not change a single metric"
    );
}

// ── Missing-area convention ──────────────────────────────────────────────────

/// An annotation without an `area` never matches an explicit area range
/// (pycocotools raises KeyError there; it never fabricates area = 0.0).
#[test]
fn missing_area_excluded_from_area_range() {
    let mut ds = gt_dataset();
    ds.annotations.push(Annotation {
        id: 2,
        image_id: 1,
        category_id: 1,
        bbox: Some([0.0, 0.0, 3.0, 3.0]),
        area: None,
        ..Default::default()
    });
    let coco = COCO::from_dataset(ds);

    // Without a range: both annotations.
    assert_eq!(coco.get_ann_ids(&[], &[], None, None), vec![1, 2]);
    // With a range that would have matched a fabricated 0.0 area: only the
    // annotation that actually has an area.
    assert_eq!(coco.get_ann_ids(&[], &[], Some([0.0, 1e10]), None), vec![1]);
    let filtered = coco.filter(None, None, Some([0.0, 1e10]), false);
    assert_eq!(filtered.annotations.len(), 1);
    assert_eq!(filtered.annotations[0].id, 1);
}

// ---------------------------------------------------------------------------
// Missing image height/width: an error, not segm AP 0
// ---------------------------------------------------------------------------

/// A polygon on an image record without `height`/`width` used to rasterize
/// onto a 0×0 canvas: an empty mask, segm AP 0.000, and no warning.
/// pycocotools raises `KeyError` at the same point.
#[test]
fn check_mask_dims_rejects_polygons_on_dimensionless_images() {
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 50.0)]);
    let gt = COCO::from_dataset(Dataset {
        images: vec![
            image_with_dims(1, None),
            image_with_dims(2, Some((100, 100))),
        ],
        annotations: vec![
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0])
            },
            Annotation {
                segmentation: Some(poly),
                ..gt_box(2, 2, 1, [10.0, 10.0, 50.0, 50.0])
            },
        ],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });

    let err = gt.check_mask_dims(&[1, 2], None).unwrap_err().to_string();
    assert!(err.contains("ids 1)"), "names the offending image: {err}");
    assert!(!err.contains("ids 1, 2"), "image 2 has dims: {err}");
    gt.check_mask_dims(&[2], None).unwrap();

    // `check_inputs` reads the iou type as it stands at evaluate time, so a
    // bbox evaluator switched to segm after construction is still checked.
    let dt = gt.load_res_anns(vec![]).unwrap();
    let mut ev = COCOeval::new(gt.clone(), dt, IouType::Bbox);
    ev.check_inputs().unwrap();
    ev.params.iou_type = IouType::Segm;
    assert!(ev.check_inputs().is_err());

    // `evaluate()` and `run()` make the same check themselves, so a Rust
    // caller gets the error rather than a 0.000: nothing is evaluated.
    assert!(ev.evaluate().is_err());
    assert!(ev.run().is_err());
    assert!(!ev.evaluated());
    ev.params.iou_type = IouType::Bbox;
    ev.run().expect("box evaluation never reads the dims");

    // The annotation on the dimensionless image has no mask at all — never a
    // 0×0 one that compares as empty against everything.
    assert!(gt.ann_to_rle(&gt.dataset.annotations[0]).is_none());
    assert!(gt.ann_to_rle(&gt.dataset.annotations[1]).is_some());
}

/// RLE carries its own size and box evaluation never reads the image's, so
/// neither trips the check.
#[test]
fn check_mask_dims_accepts_rle_and_dimensionless_bbox_only_datasets_in_bbox_mode() {
    let rle = COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, None)],
        annotations: vec![Annotation {
            segmentation: Some(Segmentation::UncompressedRle {
                size: [10, 10],
                counts: vec![0, 100],
            }),
            ..gt_box(1, 1, 1, [0.0, 0.0, 10.0, 10.0])
        }],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    rle.check_mask_dims(&[1], None).unwrap();

    // Boxes do rasterize in segm mode, so a bbox-only dataset is rejected
    // there — but it is still a perfectly good bbox dataset.
    let boxes = COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, None)],
        annotations: vec![gt_box(1, 1, 1, [0.0, 0.0, 10.0, 10.0])],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    assert!(boxes.check_mask_dims(&[1], None).is_err());
    let dt = boxes
        .load_res_anns(vec![det_box_without_id(1, 1, [0.0, 0.0, 10.0, 10.0], 0.9)])
        .unwrap();
    let s = stats(&mut COCOeval::new(boxes, dt, IouType::Bbox));
    assert_close(s[0], 1.0);
}

/// Only images the evaluation covers are checked, as pycocotools only reads
/// `height`/`width` for those. An annotation whose `image_id` has no image
/// record is never evaluated (the default `img_ids` are the image records), so
/// it is not an error.
#[test]
fn check_inputs_ignores_orphan_annotations() {
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 50.0)]);
    let gt = COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, Some((100, 100)))],
        annotations: vec![
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0])
            },
            // No image 99 in the dataset.
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(2, 99, 1, [10.0, 10.0, 50.0, 50.0])
            },
        ],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    let dt = gt
        .load_res_anns(vec![Annotation {
            segmentation: Some(poly),
            ..det_box_without_id(1, 1, [10.0, 10.0, 50.0, 50.0], 0.9)
        }])
        .unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Segm);
    ev.check_inputs().unwrap();
    assert_close(stats(&mut ev)[0], 1.0);
}

/// A dimensionless image that `params.img_ids` leaves out is never rasterized,
/// so it does not block the images that are evaluated.
#[test]
fn check_inputs_ignores_dimensionless_images_outside_img_ids() {
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 50.0)]);
    let gt = COCO::from_dataset(Dataset {
        images: vec![
            image_with_dims(1, Some((100, 100))),
            image_with_dims(2, None),
        ],
        annotations: vec![
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0])
            },
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(2, 2, 1, [10.0, 10.0, 50.0, 50.0])
            },
        ],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    let dt = gt
        .load_res_anns(vec![Annotation {
            segmentation: Some(poly),
            ..det_box_without_id(1, 1, [10.0, 10.0, 50.0, 50.0], 0.9)
        }])
        .unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Segm);
    assert!(
        ev.check_inputs().is_err(),
        "image 2 is in the default scope"
    );
    ev.params.img_ids = vec![1];
    ev.check_inputs().unwrap();
    assert_close(stats(&mut ev)[0], 1.0);
}

/// With `use_cats = false` the single K slot is the pool of every category.
/// `per_class` used to zip that one value against `params.cat_ids` and report
/// it under the first category's name.
#[test]
fn pooled_run_has_no_per_class_entries() {
    let (gt, dt) = lvis_pair();
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.params.use_cats = false;
    ev.run().expect("evaluable inputs");

    let r = ev.get_results(None, true);
    let per_class: Vec<&String> = r.keys().filter(|k| k.starts_with("AP/")).collect();
    assert!(
        per_class.is_empty(),
        "pooled AP under a class name: {per_class:?}"
    );
    assert!(
        ev.results(true)
            .unwrap()
            .per_class
            .is_none_or(|m| m.is_empty())
    );

    // And with categories on, every one is named.
    let (gt, dt) = lvis_pair();
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.run().expect("evaluable inputs");
    let r = ev.get_results(None, true);
    assert_eq!(r.keys().filter(|k| k.starts_with("AP/")).count(), 3);
}

/// pycocotools rasterizes only the annotations `_prepare` loads — those in
/// `params.catIds` when `useCats` is on — so a polygon in a category the run
/// leaves out never needs a canvas. The check used to cover every category
/// and failed the whole segm run on it. With `use_cats` off every category is
/// loaded, so the same polygon is an error again.
#[test]
fn check_inputs_ignores_dimensionless_images_outside_cat_ids() {
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 50.0)]);
    let gt = COCO::from_dataset(Dataset {
        images: vec![
            image_with_dims(1, Some((100, 100))),
            image_with_dims(2, None),
        ],
        annotations: vec![
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0])
            },
            // Category 2, on the image without `height`/`width`.
            Annotation {
                segmentation: Some(poly.clone()),
                ..gt_box(2, 2, 2, [10.0, 10.0, 50.0, 50.0])
            },
        ],
        categories: vec![numbered_cat(1), numbered_cat(2)],
        ..Default::default()
    });
    let dt = gt
        .load_res_anns(vec![Annotation {
            segmentation: Some(poly),
            ..det_box_without_id(1, 1, [10.0, 10.0, 50.0, 50.0], 0.9)
        }])
        .unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Segm);
    assert!(
        ev.check_inputs().is_err(),
        "category 2 is in the default scope"
    );

    ev.params.cat_ids = vec![1];
    ev.check_inputs().unwrap();
    assert_close(stats(&mut ev)[0], 1.0);

    ev.params.use_cats = false;
    assert!(
        ev.check_inputs().is_err(),
        "use_cats = false pools every category, category 2 included"
    );
}

// --- 1. accumulate() reads the threshold rows evaluate() matched on ---------

/// Growing `iou_thrs` after `evaluate()` used to size the T axis from the new
/// grid and read rows the cells never had — a panic in debug builds, garbage in
/// release. The rows that were evaluated must be read under their own
/// threshold, and the ones that were not must stay "not computed".
#[test]
fn accumulate_after_growing_iou_thrs_reads_evaluated_rows() {
    let reference = summarized(two_category_eval(None, true));
    assert_ne!(
        reference[1], reference[2],
        "fixture: AP50 must differ from AP75"
    );

    let mut ev = two_category_eval(None, true);
    let evaluated = ev.params.iou_thrs.clone();
    let mut grown = vec![0.3];
    grown.extend(&evaluated);
    grown.push(0.97);
    assert_eq!(grown.len(), 12);
    ev.params.iou_thrs = grown;
    ev.accumulate();

    let acc = ev.accumulated().expect("accumulated");
    assert_eq!(acc.shape.t, 12, "the T axis follows params.iou_thrs");
    // The two thresholds evaluate() never matched at are "not computed".
    for t_idx in [0, 11] {
        for k in 0..acc.shape.k {
            let i = acc.recall_idx(t_idx, k, 0, acc.shape.m - 1);
            assert_eq!(
                acc.recall[i], -1.0,
                "threshold row {t_idx} was never evaluated and must read -1.0"
            );
        }
    }

    ev.summarize();
    let stats = ev.stats().expect("summarized");
    // AP, AP50, AP75 come from the evaluated rows, under their own labels.
    for (idx, name) in [(0, "AP"), (1, "AP50"), (2, "AP75")] {
        assert_eq!(
            stats[idx], reference[idx],
            "{name} after growing iou_thrs must equal the untouched run"
        );
    }
}

/// Reordering `iou_thrs` after `evaluate()` used to read the rows in their
/// evaluate-time order under the new labels: AP75 reported the 0.5 row.
#[test]
fn accumulate_after_reordering_iou_thrs_keeps_each_row_under_its_label() {
    let reference = summarized(two_category_eval(None, true));

    let mut ev = two_category_eval(None, true);
    ev.params.iou_thrs = vec![0.75, 0.5];
    let stats = summarized(ev);
    assert_eq!(stats[1], reference[1], "AP50 must read the 0.5 row");
    assert_eq!(stats[2], reference[2], "AP75 must read the 0.75 row");
}
