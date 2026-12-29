//! Analyses of an evaluated run: the confusion matrix, calibration,
//! `compare()` with its bootstrap, and `slice_by`.
//!
//! A grid, category set, or threshold the run cannot answer for is an error,
//! never a plausible wrong number.

#![allow(clippy::unwrap_used)]

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image};
use hotcoco::{AreaRange, COCO, COCOeval, CompareOpts, compare};

use crate::support::{
    AnnExt, ann, cat, dataset, det, det_box, fixture_eval, fixtures_dir, gt_box, img, numbered_cat,
    two_category_eval,
};

// ---------------------------------------------------------------------------
// Compare / bootstrap validation
// ---------------------------------------------------------------------------

/// Build a synthetic dataset with `n` images, 1 category, 1 GT bbox per image.
///
/// Returns (gt_dataset, dt_good_dataset, dt_weak_dataset) where:
/// - dt_good has perfect-overlap detections on all images (all TPs, AP≈1.0)
/// - dt_weak has detections on only the first half of images (misses half, adds FPs)
///
/// The AP difference between them is real and measurable.
fn make_compare_fixtures(n: usize) -> (Dataset, Dataset, Dataset) {
    let cat = Category {
        id: 1,
        name: "thing".into(),
        ..Default::default()
    };

    let images: Vec<Image> = (1..=n)
        .map(|i| Image {
            id: i as u64,
            file_name: format!("img{i}.jpg"),
            height: 200,
            width: 200,
            ..Default::default()
        })
        .collect();

    let gt_anns: Vec<Annotation> = (1..=n)
        .map(|i| Annotation {
            id: i as u64,
            image_id: i as u64,
            category_id: 1,
            bbox: Some([10.0, 10.0, 50.0, 50.0]),
            area: Some(2500.0),
            ..Default::default()
        })
        .collect();

    let make_ann = |id: u64, image_id: u64, bbox: [f64; 4], score: f64| Annotation {
        id,
        image_id,
        category_id: 1,
        bbox: Some(bbox),
        area: Some(bbox[2] * bbox[3]),
        score: Some(score),
        ..Default::default()
    };

    // Good model: perfect TP on every image
    let dt_good_anns: Vec<Annotation> = (1..=n)
        .map(|i| make_ann(i as u64, i as u64, [10.0, 10.0, 50.0, 50.0], 0.9))
        .collect();

    // Weak model: TPs on first half only, plus an FP on each detected image
    let half = n / 2;
    let mut dt_weak_anns: Vec<Annotation> = Vec::new();
    for i in 1..=half {
        // TP
        dt_weak_anns.push(make_ann(i as u64, i as u64, [10.0, 10.0, 50.0, 50.0], 0.8));
        // FP (wrong location)
        dt_weak_anns.push(make_ann(
            (n + i) as u64,
            i as u64,
            [120.0, 120.0, 30.0, 30.0],
            0.6,
        ));
    }

    let dt_good = Dataset {
        info: None,
        images: images.clone(),
        annotations: dt_good_anns,
        categories: vec![cat.clone()],
        licenses: vec![],
    };
    let dt_weak = Dataset {
        info: None,
        images: images.clone(),
        annotations: dt_weak_anns,
        categories: vec![cat.clone()],
        licenses: vec![],
    };

    let gt = Dataset {
        info: None,
        images,
        annotations: gt_anns,
        categories: vec![cat],
        licenses: vec![],
    };

    (gt, dt_good, dt_weak)
}

// ============================================================
// confusion_matrix tests
// ============================================================

/// All DTs match their correct category → pure diagonal matrix.
#[test]
fn test_confusion_matrix_perfect() {
    // 2 categories: cat(1)=idx 0, dog(2)=idx 1; background=idx 2
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![
            ann(1, [0.0, 0.0, 50.0, 50.0]),            // cat GT
            ann(2, [60.0, 0.0, 50.0, 50.0]).in_cat(2), // dog GT
        ],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![
            det(101, [0.0, 0.0, 50.0, 50.0], 0.9), // cat DT → matches cat GT
            det(102, [60.0, 0.0, 50.0, 50.0], 0.8).in_cat(2), // dog DT → matches dog GT
        ],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    let cm = ev.confusion_matrix(0.5, None, None).unwrap();

    assert_eq!(cm.num_cats, 2);
    assert_eq!(cm.cat_ids, vec![1, 2]);

    // Diagonal TPs
    assert_eq!(cm.get(0, 0), 1, "cat→cat TP should be 1");
    assert_eq!(cm.get(1, 1), 1, "dog→dog TP should be 1");

    // No cross-category confusion
    assert_eq!(cm.get(0, 1), 0, "cat should not be predicted as dog");
    assert_eq!(cm.get(1, 0), 0, "dog should not be predicted as cat");

    // No FPs or FNs
    assert_eq!(cm.get(0, 2), 0, "no missed cats");
    assert_eq!(cm.get(1, 2), 0, "no missed dogs");
    assert_eq!(cm.get(2, 0), 0, "no spurious cat predictions");
    assert_eq!(cm.get(2, 1), 0, "no spurious dog predictions");
}

/// DT of category dog overlaps GT of category cat → off-diagonal confusion cell.
#[test]
fn test_confusion_matrix_class_confusion() {
    // 1 GT: cat(1) at [0,0,50,50]
    // 1 DT: dog(2) at same location → IoU=1.0 with cat GT → recorded as gt=cat, pred=dog
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![ann(1, [0.0, 0.0, 50.0, 50.0])],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![det(101, [0.0, 0.0, 50.0, 50.0], 0.9).in_cat(2)],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    let cm = ev.confusion_matrix(0.5, None, None).unwrap();

    // GT cat (idx 0) was predicted as dog (idx 1) → off-diagonal confusion
    assert_eq!(cm.get(0, 1), 1, "GT cat predicted as dog should be 1");
    // No FN (GT was matched, just to wrong category)
    assert_eq!(cm.get(0, 2), 0, "GT cat should not be a missed FN");
    // No FP (DT matched a GT)
    assert_eq!(cm.get(2, 1), 0, "dog DT should not be a spurious FP");
    // No TP for cat
    assert_eq!(cm.get(0, 0), 0);
}

/// DT with no nearby GT → lands in the background (FP) row.
#[test]
fn test_confusion_matrix_fp_background() {
    // No GT annotations; one spurious DT
    let coco_gt = COCO::from_dataset(dataset(vec![img(1)], vec![cat(1, "cat")], vec![]));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![det(101, [0.0, 0.0, 50.0, 50.0], 0.9)],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    let cm = ev.confusion_matrix(0.5, None, None).unwrap();

    // num_cats=1, k=2: cat=0, background=1
    assert_eq!(cm.num_cats, 1);
    // FP: background row (1), cat col (0)
    assert_eq!(
        cm.get(1, 0),
        1,
        "spurious cat DT should count as FP (background row)"
    );
    // No FN
    assert_eq!(cm.get(0, 1), 0);
}

/// GT with no matching DT → lands in the background (FN) column.
#[test]
fn test_confusion_matrix_fn_missed() {
    // One GT, no DTs
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![ann(1, [0.0, 0.0, 50.0, 50.0])],
    ));
    let coco_dt = COCO::from_dataset(dataset(vec![img(1)], vec![cat(1, "cat")], vec![]));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    let cm = ev.confusion_matrix(0.5, None, None).unwrap();

    // num_cats=1, k=2: cat=0, background=1
    // FN: cat row (0), background col (1)
    assert_eq!(
        cm.get(0, 1),
        1,
        "missed cat GT should count as FN (background col)"
    );
    // No FP
    assert_eq!(cm.get(1, 0), 0);
}

/// Same data: matches at iou_thr=0.5, misses at iou_thr=0.9.
///
/// GT=[0,0,100,100], DT=[50,0,50,100] → IoU = 0.5 exactly.
#[test]
fn test_confusion_matrix_iou_threshold() {
    // IoU between GT [0,0,100,100] and DT [50,0,50,100]:
    //   intersection = 50×100 = 5000
    //   union = 10000 + 5000 - 5000 = 10000
    //   IoU = 0.5
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![ann(1, [0.0, 0.0, 100.0, 100.0])],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![det(101, [50.0, 0.0, 50.0, 100.0], 0.9)],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);

    // At threshold 0.5: IoU (0.5) >= 0.5 → TP
    let cm_50 = ev.confusion_matrix(0.5, None, None).unwrap();
    assert_eq!(cm_50.get(0, 0), 1, "should match at iou_thr=0.5");
    assert_eq!(cm_50.get(0, 1), 0);
    assert_eq!(cm_50.get(1, 0), 0);

    // At threshold 0.9: IoU (0.5) < 0.9 → FP + FN
    let cm_90 = ev.confusion_matrix(0.9, None, None).unwrap();
    assert_eq!(cm_90.get(0, 0), 0, "should not match at iou_thr=0.9");
    assert_eq!(cm_90.get(0, 1), 1, "GT should be FN");
    assert_eq!(cm_90.get(1, 0), 1, "DT should be FP");
}

/// Low-score DT dropped by min_score → GT becomes a missed detection (FN).
#[test]
fn test_confusion_matrix_min_score() {
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![ann(1, [0.0, 0.0, 50.0, 50.0])],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat")],
        vec![det(101, [0.0, 0.0, 50.0, 50.0], 0.3)],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);

    // Without min_score: DT matches GT → TP
    let cm_no_filter = ev.confusion_matrix(0.5, None, None).unwrap();
    assert_eq!(cm_no_filter.get(0, 0), 1, "should TP without score filter");
    assert_eq!(cm_no_filter.get(0, 1), 0, "no FN without score filter");

    // With min_score=0.5: DT (score=0.3) is dropped → GT missed → FN
    let cm_filtered = ev.confusion_matrix(0.5, None, Some(0.5)).unwrap();
    assert_eq!(
        cm_filtered.get(0, 0),
        0,
        "DT below min_score should be dropped"
    );
    assert_eq!(
        cm_filtered.get(0, 1),
        1,
        "GT should become FN when DT is filtered out"
    );
    assert_eq!(cm_filtered.get(1, 0), 0, "no FP when DT is filtered out");
}

/// Only the top-K detections by score are kept; lower-scoring DTs are excluded.
#[test]
fn test_confusion_matrix_max_det() {
    // 2 GTs: cat at [0,0,50,50], dog at [60,0,50,50]
    // 2 DTs: cat (score=0.9) and dog (score=0.5)
    // With max_det=1: only cat DT kept → cat GT matches, dog GT missed (FN)
    let coco_gt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![
            ann(1, [0.0, 0.0, 50.0, 50.0]),
            ann(2, [60.0, 0.0, 50.0, 50.0]).in_cat(2),
        ],
    ));
    let coco_dt = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "cat"), cat(2, "dog")],
        vec![
            det(101, [0.0, 0.0, 50.0, 50.0], 0.9),
            det(102, [60.0, 0.0, 50.0, 50.0], 0.5).in_cat(2),
        ],
    ));

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);

    // max_det=2 (default): both DTs included → both TPs
    let cm_full = ev.confusion_matrix(0.5, Some(2), None).unwrap();
    assert_eq!(cm_full.get(0, 0), 1, "cat TP with max_det=2");
    assert_eq!(cm_full.get(1, 1), 1, "dog TP with max_det=2");
    assert_eq!(cm_full.get(0, 2), 0, "no missed cat with max_det=2");
    assert_eq!(cm_full.get(1, 2), 0, "no missed dog with max_det=2");

    // max_det=1: only cat DT (score=0.9) kept; dog DT dropped
    let cm_1det = ev.confusion_matrix(0.5, Some(1), None).unwrap();
    // num_cats=2, k=3: cat=0, dog=1, background=2
    assert_eq!(cm_1det.get(0, 0), 1, "cat GT matches cat DT → TP");
    assert_eq!(
        cm_1det.get(1, 2),
        1,
        "dog GT has no DT → FN (background col)"
    );
    assert_eq!(
        cm_1det.get(2, 1),
        0,
        "no spurious dog FP (DT was truncated)"
    );
}

#[test]
fn test_slice_by_full_dataset_matches_normal_eval() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");

    // Load twice since COCO doesn't implement Clone.
    let coco_gt1 = COCO::new(&gt_path).unwrap();
    let coco_dt1 = coco_gt1.load_res(&dt_path).unwrap();
    let coco_gt2 = COCO::new(&gt_path).unwrap();
    let coco_dt2 = coco_gt2.load_res(&dt_path).unwrap();

    let all_img_ids: Vec<u64> = coco_gt1.dataset.images.iter().map(|i| i.id).collect();

    let mut ev = COCOeval::new(coco_gt1, coco_dt1, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    let normal_results = ev.get_results(None, false);

    let mut ev2 = COCOeval::new(coco_gt2, coco_dt2, IouType::Bbox);
    ev2.evaluate().expect("evaluable inputs");
    let sliced = ev2
        .slice_by(
            vec![("all_images".to_string(), all_img_ids)]
                .into_iter()
                .collect(),
        )
        .unwrap();

    for (key, &val) in &sliced.overall.metrics {
        let normal_val = normal_results.get(key).copied().unwrap();
        assert!(
            (val - normal_val).abs() < 1e-12,
            "overall {} mismatch: {} vs {}",
            key,
            val,
            normal_val
        );
    }

    let all_slice = sliced
        .slices
        .iter()
        .find(|s| s.name == "all_images")
        .unwrap();
    for (key, &val) in &all_slice.metrics {
        let normal_val = normal_results.get(key).copied().unwrap();
        assert!(
            (val - normal_val).abs() < 1e-12,
            "all_images slice {} mismatch: {} vs {}",
            key,
            val,
            normal_val
        );
    }

    for &d in all_slice.delta.values() {
        assert!(d.abs() < 1e-12, "delta should be zero for full dataset");
    }
}

#[test]
fn test_slice_by_disjoint_halves() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).unwrap();
    let coco_dt = coco_gt.load_res(&dt_path).unwrap();

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let sliced = ev
        .slice_by(
            vec![
                ("first_two".to_string(), vec![1, 2]),
                ("last_one".to_string(), vec![3]),
            ]
            .into_iter()
            .collect(),
        )
        .unwrap();

    assert_eq!(sliced.slices.len(), 2);
    let first = sliced
        .slices
        .iter()
        .find(|s| s.name == "first_two")
        .unwrap();
    let last = sliced.slices.iter().find(|s| s.name == "last_one").unwrap();
    assert_eq!(first.num_images, 2);
    assert_eq!(last.num_images, 1);

    // A slice's metrics are defined as "evaluate only these images" — so they
    // must equal a from-scratch evaluation restricted to the same ids, metric
    // by metric (sentinels included). The old assertion — `any(v >= 0.0)` —
    // passed for any slice with one computed number, wrong or not.
    let eval_subset = |img_ids: Vec<u64>| -> std::collections::BTreeMap<String, f64> {
        let gt = COCO::new(&gt_path).unwrap();
        let dt = gt.load_res(&dt_path).unwrap();
        let mut e = COCOeval::new(gt, dt, IouType::Bbox);
        e.params.img_ids = img_ids;
        e.run().expect("evaluable inputs");
        e.get_results(None, false)
    };

    for (slice, ids) in [(first, vec![1, 2]), (last, vec![3])] {
        let expected = eval_subset(ids);
        assert_eq!(
            slice.metrics.len(),
            expected.len(),
            "{}: metric key sets must match",
            slice.name
        );
        for (key, &val) in &slice.metrics {
            let exp = expected[key];
            assert!(
                (val - exp).abs() < 1e-12,
                "{} {key}: slice reported {val}, independent eval of the same \
                 images gives {exp}",
                slice.name
            );
        }
    }

    // And the two halves must actually disagree somewhere — disjoint image
    // sets with different detections should not produce identical metrics.
    assert!(
        first
            .metrics
            .iter()
            .any(|(k, v)| (v - last.metrics[k]).abs() > 1e-12),
        "disjoint halves reported identical metrics: {:?}",
        first.metrics
    );
}

#[test]
fn test_slice_by_reserved_name_rejected() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).unwrap();
    let coco_dt = coco_gt.load_res(&dt_path).unwrap();

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let result = ev.slice_by(
        vec![("_overall".to_string(), vec![1])]
            .into_iter()
            .collect(),
    );
    assert!(result.is_err(), "_overall should be a reserved name");
}

#[test]
fn test_slice_by_requires_evaluate() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).unwrap();
    let coco_dt = coco_gt.load_res(&dt_path).unwrap();

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);

    let result = ev.slice_by(vec![("slice".to_string(), vec![1])].into_iter().collect());
    assert!(result.is_err(), "should error when evaluate() not called");
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

#[test]
fn test_calibration_basic() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let cal = ev.calibration(10, 0.5).expect("calibration should succeed");

    assert_eq!(cal.n_bins, 10);
    assert_eq!(cal.bins.len(), 10);
    assert!((cal.iou_threshold - 0.5).abs() < 1e-9);
    assert!(cal.num_detections > 0, "should have some detections");
    assert!(cal.ece >= 0.0, "ECE must be non-negative");
    assert!(cal.mce >= 0.0, "MCE must be non-negative");
    assert!(cal.mce >= cal.ece, "MCE must be >= ECE");

    // Per-category should have entries for both categories
    assert!(!cal.per_category.is_empty());

    // Bin counts should sum to num_detections
    let total: usize = cal.bins.iter().map(|b| b.count).sum();
    assert_eq!(total, cal.num_detections);
}

#[test]
fn test_calibration_requires_evaluate() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    let result = ev.calibration(10, 0.5);
    assert!(result.is_err(), "should fail before evaluate()");
}

#[test]
fn test_calibration_invalid_iou_threshold() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let result = ev.calibration(10, 0.42);
    assert!(
        result.is_err(),
        "should fail with non-standard IoU threshold"
    );
}

/// Unnormalized scores are rejected rather than silently producing an ECE above 1.
///
/// Binning saturates an out-of-range score into an end bin while keeping its raw
/// magnitude in that bin's mean, so a model exporting logits would otherwise get a
/// plausible-looking number that means nothing. See
/// `metrics::calibration::tests::out_of_range_scores_escape_their_bin` for the
/// mechanism this guards.
#[test]
fn test_calibration_rejects_unnormalized_scores() {
    let cats = vec![cat(1, "person")];
    let gt = dataset(
        vec![img(1)],
        cats.clone(),
        vec![ann(1, [10.0, 10.0, 50.0, 50.0])],
    );
    // A logit, not a probability.
    let dt = dataset(
        vec![img(1)],
        cats,
        vec![det(1, [10.0, 10.0, 50.0, 50.0], 7.4)],
    );

    let mut ev = COCOeval::new(
        COCO::from_dataset(gt),
        COCO::from_dataset(dt),
        IouType::Bbox,
    );
    ev.evaluate().expect("evaluable inputs");

    let err = ev
        .calibration(10, 0.5)
        .expect_err("a score of 7.4 is not a confidence and must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("7.4") && msg.contains("[0, 1]"),
        "error should name the offending score and the required range, got: {msg}"
    );
}

#[test]
fn test_calibration_known_values() {
    // Construct a scenario with known calibration:
    // 2 high-confidence TPs (0.9) and 2 low-confidence FPs (0.2)
    // High bin: avg_conf=0.9, avg_acc=1.0, gap=0.1
    // Low bin:  avg_conf=0.2, avg_acc=0.0, gap=0.2
    let gt_dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "a.jpg".into(),
            height: 100,
            width: 100,
            ..Default::default()
        }],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some([10.0, 10.0, 30.0, 30.0]),
                area: Some(900.0),
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 1,
                bbox: Some([60.0, 60.0, 30.0, 30.0]),
                area: Some(900.0),
                ..Default::default()
            },
        ],
        categories: vec![Category {
            id: 1,
            name: "obj".into(),
            supercategory: Some(String::new()),
            ..Default::default()
        }],
        licenses: vec![],
    };

    let dt_dataset = Dataset {
        info: None,
        images: vec![],
        annotations: vec![
            // TP: matches GT 1
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some([10.0, 10.0, 30.0, 30.0]),
                area: Some(900.0),
                score: Some(0.9),
                ..Default::default()
            },
            // TP: matches GT 2
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 1,
                bbox: Some([60.0, 60.0, 30.0, 30.0]),
                area: Some(900.0),
                score: Some(0.9),
                ..Default::default()
            },
            // FP: no matching GT
            Annotation {
                id: 3,
                image_id: 1,
                category_id: 1,
                bbox: Some([0.0, 0.0, 5.0, 5.0]),
                area: Some(25.0),
                score: Some(0.2),
                ..Default::default()
            },
            // FP: no matching GT
            Annotation {
                id: 4,
                image_id: 1,
                category_id: 1,
                bbox: Some([90.0, 90.0, 5.0, 5.0]),
                area: Some(25.0),
                score: Some(0.2),
                ..Default::default()
            },
        ],
        categories: vec![],
        licenses: vec![],
    };

    let coco_gt = COCO::from_dataset(gt_dataset);
    let coco_dt = COCO::from_dataset(dt_dataset);

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let cal = ev.calibration(10, 0.5).expect("calibration should succeed");

    // 4 non-ignored detections total
    assert_eq!(cal.num_detections, 4);

    // Bin [0.1, 0.2): 0 detections (score 0.2 goes to bin index 2)
    // Bin [0.2, 0.3): 2 FPs → avg_conf=0.2, avg_acc=0.0
    // Bin [0.9, 1.0): 2 TPs → avg_conf=0.9, avg_acc=1.0
    let low_bin = &cal.bins[2]; // [0.2, 0.3)
    assert_eq!(low_bin.count, 2);
    assert!((low_bin.avg_accuracy - 0.0).abs() < 1e-9);

    let high_bin = &cal.bins[9]; // [0.9, 1.0)
    assert_eq!(high_bin.count, 2);
    assert!((high_bin.avg_accuracy - 1.0).abs() < 1e-9);

    // ECE = (2/4)*|0.0-0.2| + (2/4)*|1.0-0.9| = 0.5*0.2 + 0.5*0.1 = 0.15
    assert!(
        (cal.ece - 0.15).abs() < 1e-9,
        "Expected ECE=0.15, got {:.6}",
        cal.ece
    );
    // MCE = max(0.2, 0.1) = 0.2
    assert!(
        (cal.mce - 0.2).abs() < 1e-9,
        "Expected MCE=0.2, got {:.6}",
        cal.mce
    );
}

#[test]
fn test_compare_bootstrap_ci_contains_point_estimate() {
    // Two genuinely different models: high-score vs low-score detections.
    // The point estimate delta should lie within the bootstrap CI.
    let (gt_ds, dt_good_ds, dt_weak_ds) = make_compare_fixtures(30);

    let gt_a = COCO::from_dataset(gt_ds.clone());
    let dt_a = COCO::from_dataset(dt_good_ds);
    let mut ev_a = COCOeval::new(gt_a, dt_a, IouType::Bbox);
    ev_a.evaluate().expect("evaluable inputs");

    let gt_b = COCO::from_dataset(gt_ds);
    let dt_b = COCO::from_dataset(dt_weak_ds);
    let mut ev_b = COCOeval::new(gt_b, dt_b, IouType::Bbox);
    ev_b.evaluate().expect("evaluable inputs");

    let opts = hotcoco::CompareOpts {
        n_bootstrap: 200,
        seed: 42,
        confidence: 0.95,
    };
    let result = hotcoco::compare(&ev_a, &ev_b, &opts).unwrap();

    // There should be a real difference (weak model has lower AP)
    let ap_delta = result.deltas["AP"];
    assert!(
        ap_delta < -0.01,
        "Expected negative AP delta (weak vs good), got {ap_delta}"
    );

    let ci = result.ci.as_ref().unwrap();
    for (key, boot_ci) in ci {
        let delta = result.deltas[key];
        // Skip metrics with no data (delta = 0 for sentinel values)
        if delta.abs() < 1e-15 {
            continue;
        }
        // Point estimate should be within the CI
        assert!(
            boot_ci.lower <= delta && delta <= boot_ci.upper,
            "{key}: point estimate {delta:.6} outside CI [{:.6}, {:.6}]",
            boot_ci.lower,
            boot_ci.upper,
        );
        // CI should have positive width
        assert!(
            boot_ci.upper >= boot_ci.lower,
            "{key}: inverted CI [{:.6}, {:.6}]",
            boot_ci.lower,
            boot_ci.upper,
        );
        // std_err should be non-negative
        assert!(boot_ci.std_err >= 0.0, "{key}: negative std_err");
    }

    // AP CI should indicate the difference is significant (CI entirely below zero)
    let ap_ci = &ci["AP"];
    assert!(
        ap_ci.upper < 0.0,
        "Expected AP CI entirely below zero for weak-vs-good, got [{:.6}, {:.6}]",
        ap_ci.lower,
        ap_ci.upper,
    );
    assert!(
        ap_ci.prob_positive < 0.1,
        "Expected low prob_positive for negative delta, got {:.3}",
        ap_ci.prob_positive,
    );
}

#[test]
fn test_compare_bootstrap_coverage() {
    // Run bootstrap with many different seeds and check that the CI
    // covers the "true" delta (point estimate) at roughly the stated rate.
    // With 95% confidence and 50 trials, we expect ~47-48 to cover.
    let (gt_ds, dt_good_ds, dt_weak_ds) = make_compare_fixtures(30);

    // Compute the "true" delta (no bootstrap, full dataset)
    let gt_a = COCO::from_dataset(gt_ds.clone());
    let dt_a = COCO::from_dataset(dt_good_ds.clone());
    let mut ev_a = COCOeval::new(gt_a, dt_a, IouType::Bbox);
    ev_a.evaluate().expect("evaluable inputs");

    let gt_b = COCO::from_dataset(gt_ds.clone());
    let dt_b = COCO::from_dataset(dt_weak_ds.clone());
    let mut ev_b = COCOeval::new(gt_b, dt_b, IouType::Bbox);
    ev_b.evaluate().expect("evaluable inputs");

    let baseline = hotcoco::compare(&ev_a, &ev_b, &hotcoco::CompareOpts::default()).unwrap();
    let true_ap_delta = baseline.deltas["AP"];

    // Run 50 bootstrap trials with different seeds
    let n_trials = 50;
    let mut covers = 0;
    for seed in 0..n_trials {
        let gt_a = COCO::from_dataset(gt_ds.clone());
        let dt_a = COCO::from_dataset(dt_good_ds.clone());
        let mut ev_a = COCOeval::new(gt_a, dt_a, IouType::Bbox);
        ev_a.evaluate().expect("evaluable inputs");

        let gt_b = COCO::from_dataset(gt_ds.clone());
        let dt_b = COCO::from_dataset(dt_weak_ds.clone());
        let mut ev_b = COCOeval::new(gt_b, dt_b, IouType::Bbox);
        ev_b.evaluate().expect("evaluable inputs");

        let opts = hotcoco::CompareOpts {
            n_bootstrap: 200,
            seed,
            confidence: 0.95,
        };
        let result = hotcoco::compare(&ev_a, &ev_b, &opts).unwrap();
        let ci = result.ci.as_ref().unwrap();
        let ap_ci = &ci["AP"];
        if ap_ci.lower <= true_ap_delta && true_ap_delta <= ap_ci.upper {
            covers += 1;
        }

        // The interval must also be *informative*. Coverage bounded only from
        // below is satisfied by a degenerate [-1, 1] interval (an AP delta
        // cannot leave [-1, 1], so a whole-range CI covers 100% of the time and
        // measures nothing) — the exact failure mode of feeding `confidence`
        // in the wrong unit, which silently degrades to [min, max].
        let width = ap_ci.upper - ap_ci.lower;
        assert!(
            width.is_finite() && width >= 0.0,
            "seed {seed}: CI [{:.6}, {:.6}] is not a finite interval",
            ap_ci.lower,
            ap_ci.upper
        );
        assert!(
            width < 1.0,
            "seed {seed}: CI width {width:.4} spans most of the possible delta \
             range — an uninformative interval that coverage alone cannot catch"
        );
    }

    // With 95% nominal coverage and 50 trials, expect ~47.5 covers.
    // Allow a margin (80-100%) since 50 trials has noticeable binomial variance.
    let coverage = covers as f64 / n_trials as f64;
    assert!(
        coverage >= 0.80,
        "Bootstrap coverage {:.1}% ({covers}/{n_trials}) is too low — expected ≥80% for 95% CI",
        coverage * 100.0
    );
}

/// Under the null (Model A and Model B drawn i.i.d. from the same distribution,
/// true AP delta = 0.0), a 95% bootstrap CI must exclude zero ~5% of the time.
/// The old `HashSet`-deduplicated bootstrap shrunk SE by ~0.76x, producing ~15%
/// false positives.
#[test]
fn test_compare_bootstrap_null_false_positive_rate() {
    // Simple deterministic xorshift64 so the test needs no extra dependency.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    const N_PAIRS: usize = 400;
    const N_IMGS: usize = 40;
    const GTS_PER_IMG: usize = 3;

    let sample_model = |rng: &mut Rng| -> Dataset {
        let mut anns = Vec::new();
        let mut next_id = 1u64;
        for i in 1..=N_IMGS {
            for j in 0..GTS_PER_IMG {
                let x = 20.0 + (j as f64) * 60.0;
                // True-ish detection with probability 0.8, random IoU offset & score.
                if rng.f64() < 0.8 {
                    let shift = rng.f64() * 20.0;
                    let score = 0.2 + rng.f64() * 0.8;
                    anns.push(det_box(
                        next_id,
                        i as u64,
                        1,
                        [x + shift, 20.0, 40.0, 40.0],
                        score,
                    ));
                    next_id += 1;
                }
                // Spurious false positive with probability 0.4.
                if rng.f64() < 0.4 {
                    let score = 0.1 + rng.f64() * 0.85;
                    anns.push(det_box(next_id, i as u64, 1, [x, 120.0, 40.0, 40.0], score));
                    next_id += 1;
                }
            }
        }
        Dataset {
            annotations: anns,
            ..Default::default()
        }
    };

    let images: Vec<Image> = (1..=N_IMGS).map(|i| img(i as u64)).collect();
    let mut gt_anns = Vec::new();
    let mut next_gt = 1u64;
    for i in 1..=N_IMGS {
        for j in 0..GTS_PER_IMG {
            let x = 20.0 + (j as f64) * 60.0;
            gt_anns.push(gt_box(next_gt, i as u64, 1, [x, 20.0, 40.0, 40.0]));
            next_gt += 1;
        }
    }
    let gt_ds = Dataset {
        images,
        annotations: gt_anns,
        categories: vec![cat(1, "thing")],
        ..Default::default()
    };
    let gt = COCO::from_dataset(gt_ds);

    let mut ap_false_positives = 0usize;
    let mut ap50_false_positives = 0usize;
    let mut rng = Rng(0xC0C0_B007_574A_F001);
    for pair in 0..N_PAIRS {
        let dt_a = COCO::from_dataset(sample_model(&mut rng));
        let dt_b = COCO::from_dataset(sample_model(&mut rng));
        let mut ev_a = COCOeval::new(gt.clone(), dt_a, IouType::Bbox);
        let mut ev_b = COCOeval::new(gt.clone(), dt_b, IouType::Bbox);
        ev_a.evaluate().expect("evaluate A");
        ev_b.evaluate().expect("evaluate B");

        let opts = CompareOpts {
            n_bootstrap: 200,
            seed: 1000 + pair as u64,
            confidence: 0.95,
        };
        let res = compare(&ev_a, &ev_b, &opts).unwrap();
        let ci = res.ci.expect("bootstrap CI");
        let ap_ci = &ci["AP"];
        if ap_ci.lower > 0.0 || ap_ci.upper < 0.0 {
            ap_false_positives += 1;
        }
        let ap50_ci = &ci["AP50"];
        if ap50_ci.lower > 0.0 || ap50_ci.upper < 0.0 {
            ap50_false_positives += 1;
        }
    }

    for (metric, false_positives) in [("AP", ap_false_positives), ("AP50", ap50_false_positives)] {
        let false_positive_rate = false_positives as f64 / N_PAIRS as f64;
        assert!(
            (0.01..=0.10).contains(&false_positive_rate),
            "null 95% {metric} CI excluded zero in {:.1}% ({false_positives}/{N_PAIRS}) of equal-model pairs — expected ~5% (in [1%, 10%])",
            false_positive_rate * 100.0
        );
    }
}

/// The per-threshold analyses read the same evaluate-time rows `accumulate()`
/// does. Each used to index the cells by a threshold's position in
/// `params.iou_thrs` as it stands, so after a reorder `0.75` read the `0.5` row.
#[test]
fn analyses_after_reordering_iou_thrs_read_each_threshold_by_value() {
    let reference = two_category_eval(None, true);
    let mut ev = two_category_eval(None, true);
    ev.params.iou_thrs = vec![0.75, 0.5];

    let cal = |e: &COCOeval| {
        let c = e.calibration(10, 0.75).expect("calibration");
        (c.ece, c.mce, c.num_detections, c.per_category)
    };
    assert_eq!(cal(&ev), cal(&reference), "calibration at 0.75");

    let tide = |e: &COCOeval| {
        let t = e.tide_errors(0.75, 0.1).expect("tide");
        (t.delta_ap, t.counts, t.ap_base)
    };
    assert_eq!(tide(&ev), tide(&reference), "TIDE at 0.75");

    let diag = |e: &COCOeval| {
        let d = e.image_diagnostics(0.75, 0.5).expect("diagnostics");
        let mut per_image: Vec<_> = d
            .images
            .iter()
            .map(|(&id, s)| (id, s.tp, s.fp, s.fn_count))
            .collect();
        per_image.sort_unstable();
        (d.iou_thr, per_image)
    };
    let (thr, per_image) = diag(&ev);
    assert_eq!(thr, 0.75);
    assert_eq!(per_image, diag(&reference).1, "diagnostics at 0.75");
    assert!(
        per_image.iter().any(|&(_, _, fp, _)| fp > 0),
        "fixture: odd images are FPs at 0.75"
    );
}

/// A threshold added to `params.iou_thrs` after `evaluate()` has no row in the
/// cells. The analyses used to index past the end of the matrix; they must say
/// the threshold was never evaluated instead.
#[test]
fn analyses_reject_a_threshold_evaluate_never_matched_at() {
    let mut ev = two_category_eval(None, true);
    let mut grown = ev.params.iou_thrs.clone();
    grown.push(0.97);
    ev.params.iou_thrs = grown;

    let errors = [
        ev.calibration(10, 0.97)
            .map(|_| ())
            .expect_err("calibration"),
        ev.tide_errors(0.97, 0.1).map(|_| ()).expect_err("tide"),
        ev.image_diagnostics(0.97, 0.5)
            .map(|_| ())
            .expect_err("diagnostics"),
    ];
    for err in errors {
        assert!(
            err.to_string().contains("evaluate()"),
            "error must say the threshold was not evaluated, got: {err}"
        );
    }
    // A threshold that was evaluated still works on the grown grid.
    ev.calibration(10, 0.5).expect("0.5 was evaluated");
}

// --- 2. compare() refuses runs over different category sets -----------------

#[test]
fn compare_rejects_different_cat_ids() {
    let ev_a = two_category_eval(None, true);
    let ev_b = two_category_eval(Some(vec![1]), true);
    let err = compare(&ev_a, &ev_b, &CompareOpts::default())
        .expect_err("person-only AP minus all-class mAP is not a delta");
    assert!(
        err.to_string().contains("cat_ids"),
        "error must name the field, got: {err}"
    );
}

#[test]
fn compare_rejects_different_use_cats() {
    let ev_a = two_category_eval(None, true);
    let ev_b = two_category_eval(None, false);
    let err = compare(&ev_a, &ev_b, &CompareOpts::default())
        .expect_err("per-class and class-agnostic AP are different metrics");
    assert!(
        err.to_string().contains("use_cats"),
        "error must name the field, got: {err}"
    );
}

/// The K axis is averaged, never read by position across the two runs, so the
/// same categories in a different order compare cleanly.
#[test]
fn compare_accepts_reordered_cat_ids() {
    let ev_a = two_category_eval(None, true);
    let ev_b = two_category_eval(Some(vec![2, 1]), true);
    let result =
        compare(&ev_a, &ev_b, &CompareOpts::default()).expect("same category set in another order");
    for (key, delta) in &result.deltas {
        assert!(delta.abs() < 1e-12, "{key}: expected no delta, got {delta}");
    }
    for c in &result.per_category {
        assert_eq!(c.delta, 0.0, "category {} paired by id", c.cat_id);
    }
}

/// A pooled (`use_cats = false`) run has one K slot holding every category, so
/// it has no per-category AP. Reading that slot under `params.cat_ids[0]` used to
/// report the pooled AP as the first category's.
#[test]
fn compare_of_pooled_runs_has_no_per_category_rows() {
    let ev_a = two_category_eval(None, false);
    let ev_b = two_category_eval(None, false);
    let result = compare(&ev_a, &ev_b, &CompareOpts::default()).expect("same configuration");
    assert!(
        result.per_category.is_empty(),
        "pooled AP must not appear under a category id, got: {:?}",
        result
            .per_category
            .iter()
            .map(|c| c.cat_id)
            .collect::<Vec<_>>()
    );
}

// --- 3. calibration() does not report a category it has no detections for ---

#[test]
fn calibration_omits_category_without_detections() {
    let images = vec![img(1), img(2)];
    let gts = vec![
        gt_box(1, 1, 1, [10.0, 10.0, 50.0, 50.0]),
        gt_box(2, 2, 1, [10.0, 10.0, 50.0, 50.0]),
        // Category 2 has ground truth and no detections at all.
        gt_box(3, 1, 2, [200.0, 200.0, 50.0, 50.0]),
    ];
    let dts = vec![
        det_box(10, 1, 1, [10.0, 10.0, 50.0, 50.0], 0.9),
        det_box(11, 2, 1, [300.0, 300.0, 50.0, 50.0], 0.4),
    ];
    let cats = vec![numbered_cat(1), numbered_cat(2)];
    let gt = COCO::from_dataset(dataset(images.clone(), cats.clone(), gts));
    let dt = COCO::from_dataset(dataset(images, cats, dts));
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let cal = ev.calibration(10, 0.5).expect("calibration");
    assert!(
        cal.per_category.contains_key(&1),
        "category 1 has detections"
    );
    assert!(
        !cal.per_category.contains_key(&2),
        "category 2 has no detections, so it has no calibration error; got {:?}",
        cal.per_category.get(&2)
    );
}

// ---------------------------------------------------------------------------
// B — compare() validates the axes its shared catalog reads
// ---------------------------------------------------------------------------

#[test]
fn compare_rejects_mismatched_grids_and_ranges() {
    let mut ev_a = fixture_eval();
    ev_a.evaluate().expect("evaluable inputs");

    // iou_thrs
    let mut ev_b = fixture_eval();
    ev_b.params.iou_thrs = vec![0.5];
    ev_b.evaluate().expect("evaluable inputs");
    let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
    assert!(err.to_string().contains("iou_thrs"), "got: {err}");

    // rec_thrs
    let mut ev_b = fixture_eval();
    ev_b.params.rec_thrs = vec![0.0, 0.5, 1.0];
    ev_b.evaluate().expect("evaluable inputs");
    let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
    assert!(err.to_string().contains("rec_thrs"), "got: {err}");

    // max_dets
    let mut ev_b = fixture_eval();
    ev_b.params.max_dets = vec![50];
    ev_b.evaluate().expect("evaluable inputs");
    let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
    assert!(err.to_string().contains("max_dets"), "got: {err}");

    // area_ranges (bounds differ, labels identical — the label-only check
    // missed exactly this case elsewhere)
    let mut ev_b = fixture_eval();
    ev_b.params.area_ranges[1] = AreaRange {
        label: "small".to_string(),
        range: [0.0, 100.0],
    };
    ev_b.evaluate().expect("evaluable inputs");
    let err = compare(&ev_a, &ev_b, &CompareOpts::default()).unwrap_err();
    assert!(err.to_string().contains("area_ranges"), "got: {err}");

    // Identical params still compare fine.
    let mut ev_b = fixture_eval();
    ev_b.evaluate().expect("evaluable inputs");
    assert!(compare(&ev_a, &ev_b, &CompareOpts::default()).is_ok());
}
