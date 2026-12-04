//! Loading, indexing, and editing a dataset through `COCO`: JSON files and
//! records, `load_res` and `load_res_anns`, the id getters, `update_anns`, and
//! the fields derived on load.
//!
//! Untrusted JSON must produce a clean `Err` or a documented degradation —
//! never a debug panic, an integer overflow, or plausible-looking garbage.

#![allow(clippy::unwrap_used)]

use std::io::Write;

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{COCO, COCOeval, EvalMode, Params, StreamingEval, mask};

use crate::support::{
    AnnExt, MALFORMED_COUNTS, ann, assert_close, cat, dataset, det, det_box_without_id,
    fixtures_dir, gt_box, gt_dataset, image_with_dims, img, numbered_cat, square,
};

// ── Mask area straight from compressed counts ────────────────────────────────

/// Two disjoint boxes, 4×4 and 3×3, on the 20×20 image as compressed counts,
/// and their 25-pixel area.
fn two_box_counts() -> (String, f64) {
    let rle = mask::merge(
        &[
            mask::fr_bbox(&[2.0, 2.0, 4.0, 4.0], 20, 20).unwrap(),
            mask::fr_bbox(&[10.0, 12.0, 3.0, 3.0], 20, 20).unwrap(),
        ],
        false,
    )
    .unwrap();
    (mask::rle_to_string(&rle), 25.0)
}

fn compressed(counts: &str) -> Segmentation {
    Segmentation::CompressedRle {
        size: [20, 20],
        counts: counts.to_owned(),
    }
}

// ---------------------------------------------------------------------------
// Integral floats spell ints in a JSON written through pandas or numpy, and
// pycocotools accepts them because `1.0 == 1`. The loader applies the same
// rule as the Python dict path; fractional and negative values still fail.
// ---------------------------------------------------------------------------

fn load_json(json: &str) -> hotcoco::error::Result<COCO> {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(json.as_bytes()).unwrap();
    COCO::new(f.path())
}

// ── Corner-pair boxes in a results file ──────────────────────────────────────

/// Boxes that fit the 20×20 GT image as `[x1, y1, x2, y2]` and run past it as
/// `[x, y, w, h]`: one on both axes, one on y alone, one on x alone.
fn corner_pair_dets() -> Vec<Annotation> {
    [
        [12.0, 12.0, 18.0, 18.0],
        [4.0, 14.0, 10.0, 18.0],
        [14.0, 2.0, 18.0, 8.0],
    ]
    .into_iter()
    .map(|b| Annotation {
        image_id: 1,
        category_id: 1,
        bbox: Some(b),
        score: Some(0.5),
        ..Default::default()
    })
    .collect()
}

fn box_format_warning(res: &COCO) -> Option<&String> {
    res.load_warnings()
        .iter()
        .find(|w| w.contains("[x1, y1, x2, y2]"))
}

#[test]
fn test_load_gt() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");
    assert_eq!(coco.dataset.images.len(), 3);
    assert_eq!(coco.dataset.annotations.len(), 5);
    assert_eq!(coco.dataset.categories.len(), 2);
}

#[test]
fn test_load_res() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");
    assert_eq!(coco_dt.dataset.annotations.len(), 7);
    // All annotations should have scores
    for ann in &coco_dt.dataset.annotations {
        assert!(ann.score.is_some());
    }
}

#[test]
fn test_load_gt_tolerates_non_finite_floats() {
    // Python's json module emits bare NaN/Infinity/-Infinity (non-standard JSON)
    // and reads them back happily, so pycocotools accepts such files. serde_json
    // rejects them ("expected value" / "invalid number"). hotcoco should tolerate
    // them by normalizing non-finite values to null (-> None on Option<f64>),
    // matching pycocotools — WITHOUT corrupting strings that merely contain the
    // substring "Infinity"/"NaN".
    let json = r#"{
  "images": [
    {"id": 1, "width": 100, "height": 100, "file_name": "Infinity_scan.jpg"}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 20.0, 30.0, 40.0], "area": NaN, "score": Infinity},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1.0, 2.0, 3.0, 4.0], "area": 12.0, "score": -Infinity}
  ],
  "categories": [{"id": 1, "name": "thing"}]
}"#;
    let path = std::env::temp_dir().join("hotcoco_nan_gt_test.json");
    std::fs::write(&path, json).expect("write temp fixture");

    let coco = COCO::new(&path).expect("Failed to load GT with non-finite floats");

    assert_eq!(coco.dataset.images.len(), 1);
    assert_eq!(coco.dataset.annotations.len(), 2);
    assert_eq!(coco.dataset.categories.len(), 1);

    // Non-finite Option<f64> fields normalize to None.
    let a0 = &coco.dataset.annotations[0];
    assert_eq!(a0.area, None, "NaN area should become None");
    assert_eq!(a0.score, None, "Infinity score should become None");
    let a1 = &coco.dataset.annotations[1];
    assert_eq!(a1.area, Some(12.0), "finite area must be preserved");
    assert_eq!(a1.score, None, "-Infinity score should become None");

    // A string value that merely contains "Infinity" must be left untouched.
    assert_eq!(coco.dataset.images[0].file_name, "Infinity_scan.jpg");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_get_ann_ids_filtering() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Filter by image
    let ids = coco.get_ann_ids(&[1], &[], None, None);
    assert_eq!(ids.len(), 2);

    // Filter by category
    let ids = coco.get_ann_ids(&[], &[1], None, None);
    assert_eq!(ids.len(), 3); // 3 annotations with cat_id=1

    // Filter by both
    let ids = coco.get_ann_ids(&[2], &[1], None, None);
    assert_eq!(ids.len(), 2); // img 2 has 2 cat_id=1 annotations

    // Filter by area range
    let ids = coco.get_ann_ids(&[], &[], Some([500.0, 2000.0]), None);
    assert_eq!(ids.len(), 2); // area 900 and 1600
}

/// The `is_crowd` filter of `get_ann_ids`, in both polarities — previously the
/// one filter parameter with no test at all.
#[test]
fn test_get_ann_ids_iscrowd_filter() {
    let coco = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [0.0, 0.0, 10.0, 10.0]),
            ann(2, [20.0, 20.0, 10.0, 10.0]).crowd(),
            ann(3, [40.0, 40.0, 10.0, 10.0]),
        ],
    ));

    assert_eq!(coco.get_ann_ids(&[], &[], None, Some(true)), vec![2]);
    assert_eq!(coco.get_ann_ids(&[], &[], None, Some(false)), vec![1, 3]);
    assert_eq!(coco.get_ann_ids(&[], &[], None, None).len(), 3);
    // Composes with the image filter.
    assert_eq!(coco.get_ann_ids(&[1], &[], None, Some(true)), vec![2]);
}

/// `get_ann_ids` answers in pycocotools' order, not by id: dataset order, and
/// image by image in `img_ids` order when that is given.
#[test]
fn test_get_ann_ids_keeps_dataset_order() {
    let coco = COCO::from_dataset(dataset(
        vec![img(1), img(2)],
        vec![cat(1, "a"), cat(2, "b")],
        vec![
            ann(5, [0.0, 0.0, 10.0, 10.0]).in_img(2),
            ann(3, [0.0, 0.0, 10.0, 10.0]).in_cat(2),
            ann(4, [0.0, 0.0, 10.0, 10.0]).in_img(2).in_cat(2),
            ann(1, [0.0, 0.0, 10.0, 10.0]),
        ],
    ));

    assert_eq!(coco.get_ann_ids(&[], &[], None, None), vec![5, 3, 4, 1]);
    assert_eq!(coco.get_ann_ids(&[2, 1], &[], None, None), vec![5, 4, 3, 1]);
    assert_eq!(coco.get_ann_ids(&[1, 2], &[2], None, None), vec![3, 4]);
    assert_eq!(coco.get_ann_ids(&[], &[2], None, Some(false)), vec![3, 4]);
}

// ========== Open Images / Hierarchy tests ==========

#[test]
fn test_is_group_of_deserialization() {
    // With is_group_of present
    let json = r#"{
        "id": 1, "image_id": 1, "category_id": 1,
        "bbox": [0,0,10,10], "area": 100, "iscrowd": 0,
        "is_group_of": true
    }"#;
    let ann: Annotation = serde_json::from_str(json).unwrap();
    assert_eq!(ann.is_group_of, Some(true));

    // Without is_group_of (should default to None)
    let json2 = r#"{
        "id": 2, "image_id": 1, "category_id": 1,
        "bbox": [0,0,10,10], "area": 100, "iscrowd": 0
    }"#;
    let ann2: Annotation = serde_json::from_str(json2).unwrap();
    assert_eq!(ann2.is_group_of, None);

    // With is_group_of = false
    let json3 = r#"{
        "id": 3, "image_id": 1, "category_id": 1,
        "bbox": [0,0,10,10], "area": 100, "iscrowd": 0,
        "is_group_of": false
    }"#;
    let ann3: Annotation = serde_json::from_str(json3).unwrap();
    assert_eq!(ann3.is_group_of, Some(false));
}

/// A NaN detection score is rejected rather than silently corrupting the ranking.
///
/// Every ranking path sorts with `partial_cmp(..).unwrap_or(Equal)`, a comparator
/// that is not transitive once NaN is present: the sort does not panic, it
/// produces an arbitrary order, and AP becomes a function of the sort
/// implementation rather than of the detections.
///
/// Only reachable programmatically. Loading from a *file* never gets here —
/// `sanitize_non_finite` rewrites bare `NaN` to `null` first, which is the
/// pycocotools-compatible behavior and is covered by
/// `test_load_gt_tolerates_non_finite_floats`.
#[test]
fn nan_detection_score_is_rejected() {
    let cats = vec![cat(1, "person")];
    let gt = dataset(
        vec![img(1)],
        cats.clone(),
        vec![ann(1, [10.0, 10.0, 50.0, 50.0])],
    );
    let coco_gt = COCO::from_dataset(gt);

    let mut bad = det(1, [10.0, 10.0, 50.0, 50.0], 0.9);
    bad.score = Some(f64::NAN);

    // `COCO` is not Debug, so match on the Result rather than using expect_err.
    let msg = match coco_gt.load_res_anns(vec![bad]) {
        Ok(_) => panic!("a NaN score must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("NaN score"),
        "error should name the problem, got: {msg}"
    );

    // A finite score on the same path still works.
    assert!(
        coco_gt
            .load_res_anns(vec![det(1, [10.0, 10.0, 50.0, 50.0], 0.9)])
            .is_ok(),
        "finite scores must still load"
    );
}

/// A fractional id in a detection row is refused before any cast: `1.5 as u64`
/// is 1, a real id, so the row would score against the wrong image or category.
#[test]
fn fractional_detection_row_id_is_rejected() {
    let ok = [1.0, 10.0, 10.0, 50.0, 50.0, 0.9, 1.0];
    assert!(COCO::detections_from_rows(&ok, 7).is_ok());
    let err = |col: usize| {
        let mut row = ok;
        row[col] = 1.5;
        let Err(e) = COCO::detections_from_rows(&row, 7) else {
            panic!("a fractional id must be rejected");
        };
        e.to_string()
    };
    for (col, name) in [(0, "image_id"), (6, "category_id")] {
        let e = err(col);
        assert!(e.contains(name) && e.contains("integers"), "{e}");
    }
}

/// Rows of the wrong width, or a partial row, are an input error from both
/// readers of detection rows, not a panic: the Python binding raises this
/// error as the `ValueError` it shows.
#[test]
fn detection_rows_of_the_wrong_shape_are_an_error() {
    let ok = [1.0, 10.0, 10.0, 50.0, 50.0, 0.9];
    let cases: [(&[f64], usize, &str); 4] = [
        (&ok[..5], 5, "6 or 7 columns"),
        (&ok, 0, "6 or 7 columns"),
        (&[1.0; 8], 8, "6 or 7 columns"),
        (&ok[..5], 6, "whole number"),
    ];
    for (rows, ncols, says) in cases {
        for result in [
            COCO::detections_from_rows(rows, ncols).map(|_| ()),
            hotcoco::DetectionColumns::check_rows(rows, ncols),
        ] {
            match result {
                Err(hotcoco::Error::InvalidInput(m)) => assert!(m.contains(says), "{m}"),
                other => panic!("{ncols} columns over {} values: {other:?}", rows.len()),
            }
        }
    }
}

/// `load_res_anns` warns once per mismatch kind, not once per offending
/// annotation.
///
/// Regression for the single-pass rewrite that probes the GT's own `imgs`/
/// `cats` index maps directly instead of rebuilding a fresh `HashSet` of GT
/// ids on every call: a fused loop that forgets to gate each check on
/// "already warned" would push one warning per mismatched detection instead
/// of one per kind, and would report the last offender instead of the first.
#[test]
fn load_res_anns_warns_once_per_mismatch_kind() {
    let gt = dataset(
        vec![img(1), img(2)],
        vec![cat(1, "person"), cat(2, "car")],
        vec![],
    );
    let coco_gt = COCO::from_dataset(gt);

    let dets = vec![
        det(1, [0.0, 0.0, 10.0, 10.0], 0.9).in_img(99).in_cat(1),
        det(2, [0.0, 0.0, 10.0, 10.0], 0.8).in_img(98).in_cat(1),
        det(3, [0.0, 0.0, 10.0, 10.0], 0.7).in_img(1).in_cat(77),
        det(4, [0.0, 0.0, 10.0, 10.0], 0.6).in_img(1).in_cat(76),
    ];

    let coco_dt = coco_gt
        .load_res_anns(dets)
        .expect("mismatched ids should warn, not error");
    let warnings = coco_dt.load_warnings();

    let img_warnings: Vec<_> = warnings.iter().filter(|w| w.contains("image_id")).collect();
    let cat_warnings: Vec<_> = warnings
        .iter()
        .filter(|w| w.contains("category_id"))
        .collect();

    assert_eq!(
        img_warnings.len(),
        1,
        "expected exactly one image_id mismatch warning, got: {warnings:?}"
    );
    assert_eq!(
        cat_warnings.len(),
        1,
        "expected exactly one category_id mismatch warning, got: {warnings:?}"
    );
    assert!(
        img_warnings[0].contains("99"),
        "should name the first mismatched image_id (99), got: {}",
        img_warnings[0]
    );
    assert!(
        cat_warnings[0].contains("77"),
        "should name the first mismatched category_id (77), got: {}",
        cat_warnings[0]
    );
}

/// A GT with no categories at all must never emit a category_id mismatch
/// warning, whatever `category_id` the results carry.
///
/// Regression for the `has_cats` gate on the fused validation loop: without
/// it, an empty GT category list would warn on every detection, since every
/// `category_id` is "not in the GT dataset" when the GT declares none.
#[test]
fn load_res_anns_skips_category_check_when_gt_has_no_categories() {
    let gt = dataset(vec![img(1)], vec![], vec![]);
    let coco_gt = COCO::from_dataset(gt);

    let dets = vec![
        det(1, [0.0, 0.0, 10.0, 10.0], 0.9).in_cat(1),
        det(2, [0.0, 0.0, 10.0, 10.0], 0.8).in_cat(2),
    ];

    let coco_dt = coco_gt
        .load_res_anns(dets)
        .expect("no-category GT should still load results");
    let cat_warnings: Vec<_> = coco_dt
        .load_warnings()
        .iter()
        .filter(|w| w.contains("category_id"))
        .collect();
    assert!(
        cat_warnings.is_empty(),
        "GT with no categories must not warn about category_id, got: {cat_warnings:?}"
    );
}

/// GT annotations feed the matcher in JSON array order, exactly as pycocotools
/// builds `_gts` — the index must not re-sort them by id.
///
/// The order is observable: the greedy scan takes the *later* GT on an exact
/// IoU tie (`>=`, same as pycocotools), so two identical boxes whose ids are
/// reversed relative to array order pick opposite winners under the two
/// orderings. Official COCO files are id-ordered, which is why no parity run
/// can see this; converted or merged files are where it bites.
#[test]
fn test_gt_annotations_keep_json_array_order() {
    let gt_json = r#"{
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "thing"}],
        "annotations": [
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}
        ]
    }"#;
    let dt_json = r#"[
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}
    ]"#;

    let dir = tempfile::tempdir().expect("create temp dir");
    let gt_path = dir.path().join("gt.json");
    let dt_path = dir.path().join("dt.json");
    std::fs::write(&gt_path, gt_json).expect("write GT fixture");
    std::fs::write(&dt_path, dt_json).expect("write DT fixture");

    let coco_gt = COCO::new(&gt_path).expect("load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("load DT");
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");

    let all_idx = ev.params.all_area_idx();
    let all_rng = ev.params.area_ranges[all_idx].range;
    let cell = ev
        .eval_imgs()
        .iter()
        .flatten()
        .find(|e| e.area_rng == all_rng)
        .expect("one populated cell at area=all");

    // Array order [2, 1], not id order [1, 2].
    assert_eq!(
        cell.gt_ids,
        vec![2, 1],
        "GT ids must stay in JSON array order"
    );
    // On an exact IoU tie the later GT in array order wins — id 1 here.
    // Under id-sorted order the winner flips to id 2.
    assert!(cell.dt_matched[(0, 0)], "detection must match at IoU 0.5");
    assert_eq!(
        cell.dt_matches[(0, 0)],
        1,
        "tie must resolve to the later GT in array order, as pycocotools does"
    );
}

// --- update_anns: targeted annotation edits without a dataset rebuild -------

#[test]
fn update_anns_replaces_by_id_and_reindexes() {
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1), img(2)],
        vec![cat(1, "thing")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0]), ann(2, [0.0, 0.0, 4.0, 4.0])],
    ));

    // Move annotation 2 to image 2 and give it a new area — the move is what
    // forces the re-index, and a stale index would show up here.
    let moved = ann(2, [0.0, 0.0, 4.0, 4.0]).in_img(2).with_area(999.0);
    coco.update_anns(vec![moved]).unwrap();

    assert_eq!(coco.get_ann(2).unwrap().area, Some(999.0));
    assert_eq!(coco.get_ann_ids_for_img(1), &[1]);
    assert_eq!(coco.get_ann_ids_for_img(2), &[2]);
    assert_eq!(coco.get_ann_ids_for_img_cat(2, 1), &[2]);
    assert_eq!(coco.get_img_ids(&[], &[1]), vec![1, 2]);
    // The area filter answers from the replaced record, not the loaded one.
    assert_eq!(
        coco.get_ann_ids(&[], &[], Some([500.0, 2000.0]), None),
        vec![2]
    );
}

#[test]
fn update_anns_edit_in_place_keeps_the_indices_current() {
    // An edit that moves nothing skips the re-index — the lookups must still
    // answer from the replaced record.
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0])],
    ));

    coco.update_anns(vec![ann(1, [0.0, 0.0, 10.0, 10.0]).with_area(7.0)])
        .unwrap();

    assert_eq!(coco.get_ann(1).unwrap().area, Some(7.0));
    assert_eq!(coco.get_ann_ids_for_img(1), &[1]);
    assert_eq!(coco.get_ann_ids_for_img_cat(1, 1), &[1]);
}

#[test]
fn update_anns_unknown_id_errors_and_writes_nothing() {
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0])],
    ));

    let edit = ann(1, [0.0, 0.0, 10.0, 10.0]).with_area(1.0);
    let bogus = ann(7, [0.0, 0.0, 10.0, 10.0]).with_area(2.0);
    let err = coco.update_anns(vec![edit, bogus]).unwrap_err();

    assert!(matches!(err, hotcoco::Error::UnknownAnnIds(ref ids) if ids == &[7]));
    // The valid edit in the same call must not have landed either.
    assert_eq!(coco.get_ann(1).unwrap().area, Some(100.0));
    assert_eq!(coco.dataset.annotations.len(), 1);
}

/// The column form of an area edit writes in place, checks every id before
/// it writes, and leaves the rest of each annotation alone.
#[test]
fn update_ann_areas_writes_in_place_and_checks_every_id_first() {
    let mut masked = ann(2, [0.0, 0.0, 4.0, 4.0]);
    masked.segmentation = Some(Segmentation::CompressedRle {
        size: [4, 4],
        counts: "04".to_string(),
    });
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![ann(1, [0.0, 0.0, 10.0, 10.0]), masked],
    ));

    coco.update_ann_areas(&[2, 1], &[16.0, 7.0]).unwrap();
    assert_eq!(coco.get_ann(1).unwrap().area, Some(7.0));
    assert_eq!(coco.get_ann(2).unwrap().area, Some(16.0));
    assert!(matches!(
        &coco.get_ann(2).unwrap().segmentation,
        Some(Segmentation::CompressedRle { counts, .. }) if counts == "04"
    ));

    let err = coco.update_ann_areas(&[1, 9], &[1.0, 2.0]).unwrap_err();
    assert!(matches!(err, hotcoco::Error::UnknownAnnIds(ref ids) if ids == &[9]));
    assert_eq!(coco.get_ann(1).unwrap().area, Some(7.0), "nothing written");
    assert!(coco.update_ann_areas(&[1], &[1.0, 2.0]).is_err());
}

#[test]
fn update_anns_keeps_the_last_of_duplicate_ids() {
    // pycocotools parity: the id lookup holds the last occurrence, so that is
    // the record `update_anns` replaces.
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [0.0, 0.0, 1.0, 1.0]).with_area(1.0),
            ann(1, [0.0, 0.0, 2.0, 2.0]).with_area(2.0),
        ],
    ));

    coco.update_anns(vec![ann(1, [0.0, 0.0, 2.0, 2.0]).with_area(42.0)])
        .unwrap();

    assert_eq!(coco.dataset.annotations[0].area, Some(1.0));
    assert_eq!(coco.dataset.annotations[1].area, Some(42.0));
}

#[test]
fn update_anns_does_not_re_report_duplicate_ids() {
    // Reporting duplicate ids is a load-time event: `create_index` prints it
    // and appends it to `load_warnings`. A mutator re-indexes as often as a
    // caller edits, so it must not grow that list per edit.
    let mut coco = COCO::from_dataset(dataset(
        vec![img(1), img(2)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [0.0, 0.0, 1.0, 1.0]),
            ann(1, [0.0, 0.0, 2.0, 2.0]),
            ann(2, [0.0, 0.0, 3.0, 3.0]),
        ],
    ));
    assert_eq!(coco.load_warnings().len(), 1, "the load reports them once");

    for _ in 0..3 {
        // A move, so the re-index actually runs.
        coco.update_anns(vec![ann(2, [0.0, 0.0, 3.0, 3.0]).in_img(2)])
            .unwrap();
        coco.update_anns(vec![ann(2, [0.0, 0.0, 3.0, 3.0]).in_img(1)])
            .unwrap();
    }
    assert_eq!(coco.load_warnings().len(), 1, "and the edits stay quiet");

    // An explicit `create_index()` still reports, the pycocotools idiom intact.
    coco.create_index();
    assert_eq!(coco.load_warnings().len(), 2);
}

/// `COCO::from_arrays` builds what `from_dataset` builds over the same
/// annotations one by one, defaults included: ids `1..=n`, areas `w * h`, no
/// crowd. A column of the wrong length, or masks without areas, is an input
/// error, which the Python binding raises as `ValueError`.
#[test]
fn from_arrays_equals_from_dataset_and_checks_its_columns() {
    use hotcoco::AnnotationColumns;
    let images: Vec<Image> = (1..=2)
        .map(|id| Image {
            id,
            height: 100,
            width: 100,
            ..Default::default()
        })
        .collect();
    let categories = vec![Category {
        id: 7,
        name: "a".into(),
        ..Default::default()
    }];
    let boxes = vec![
        [1.0, 2.0, 10.0, 20.0],
        [5.0, 5.0, 3.0, 4.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    let columns = AnnotationColumns {
        image_ids: vec![1, 2, 2],
        category_ids: vec![7, 7, 7],
        boxes: boxes.clone(),
        ..Default::default()
    };
    let got = COCO::from_arrays(images.clone(), categories.clone(), columns.clone()).unwrap();
    let records: Vec<Annotation> = (0..3)
        .map(|i| Annotation {
            id: i as u64 + 1,
            image_id: [1, 2, 2][i],
            category_id: 7,
            bbox: Some(boxes[i]),
            area: Some(boxes[i][2] * boxes[i][3]),
            ..Default::default()
        })
        .collect();
    let want = COCO::from_dataset(Dataset {
        images: images.clone(),
        categories: categories.clone(),
        annotations: records,
        ..Default::default()
    });
    let json = |d: &Dataset| serde_json::to_value(d).unwrap();
    assert_eq!(json(&got.dataset), json(&want.dataset));

    let rle = Segmentation::UncompressedRle {
        size: [100, 100],
        counts: vec![10, 5, 9985],
    };
    let given = COCO::from_arrays(
        images.clone(),
        categories.clone(),
        AnnotationColumns {
            ids: Some(vec![30, 10, 20]),
            area: Some(vec![1.0, 2.0, 3.0]),
            iscrowd: Some(vec![false, true, false]),
            segmentation: Some(vec![rle.clone(), rle.clone(), rle.clone()]),
            ..columns.clone()
        },
    )
    .unwrap();
    let anns = &given.dataset.annotations;
    assert_eq!(anns.iter().map(|a| a.id).collect::<Vec<_>>(), [30, 10, 20]);
    assert_eq!(
        anns.iter().map(|a| a.area).collect::<Vec<_>>(),
        [Some(1.0), Some(2.0), Some(3.0)]
    );
    assert_eq!(
        anns.iter().map(|a| a.iscrowd).collect::<Vec<_>>(),
        [false, true, false]
    );
    let seg_json = serde_json::to_value(&rle).unwrap();
    assert!(anns.iter().all(|a| {
        a.segmentation
            .as_ref()
            .map(|s| serde_json::to_value(s).unwrap())
            == Some(seg_json.clone())
    }));

    let refused = |c: AnnotationColumns, says: &str| match COCO::from_arrays(
        images.clone(),
        categories.clone(),
        c,
    ) {
        Err(hotcoco::Error::InvalidInput(m)) => assert!(m.contains(says), "{m}"),
        other => panic!("{says}: {:?}", other.map(|c| c.dataset.annotations.len())),
    };
    let short = |c: &AnnotationColumns| AnnotationColumns { ..c.clone() };
    refused(
        AnnotationColumns {
            category_ids: vec![7],
            ..short(&columns)
        },
        "category_ids has 1 entries but image_ids has 3",
    );
    refused(
        AnnotationColumns {
            boxes: vec![],
            ..short(&columns)
        },
        "boxes has 0 entries",
    );
    refused(
        AnnotationColumns {
            ids: Some(vec![1]),
            ..short(&columns)
        },
        "ids has 1 entries",
    );
    refused(
        AnnotationColumns {
            area: Some(vec![1.0; 4]),
            ..short(&columns)
        },
        "area has 4 entries",
    );
    refused(
        AnnotationColumns {
            iscrowd: Some(vec![]),
            ..short(&columns)
        },
        "iscrowd has 0 entries",
    );
    refused(
        AnnotationColumns {
            area: Some(vec![1.0; 3]),
            segmentation: Some(vec![rle.clone()]),
            ..short(&columns)
        },
        "segmentation has 1 entries",
    );
    refused(
        AnnotationColumns {
            segmentation: Some(vec![rle.clone(), rle.clone(), rle]),
            ..short(&columns)
        },
        "area is required with segmentation",
    );
}

/// What `COCO.save` writes for an image, pinned: `file_name`, `height`,
/// `width`, and the two LVIS lists always, as 1.5.0 wrote them, whether or
/// not the source record had the key; an optional field only when it has a
/// value. `data::Dataset::save` is the writer that keeps a source's keys.
#[test]
fn a_saved_image_record_always_has_its_name_size_and_lvis_lists() {
    let bare: Image = serde_json::from_str(r#"{"id": 30}"#).unwrap();
    assert_eq!(
        serde_json::to_string(&bare).unwrap(),
        r#"{"id":30,"file_name":"","height":0,"width":0,"neg_category_ids":[],"not_exhaustive_category_ids":[]}"#
    );
    let full = Image {
        id: 1,
        file_name: "a.jpg".into(),
        height: 4,
        width: 5,
        license: Some(2),
        coco_url: Some("c".into()),
        flickr_url: Some("f".into()),
        date_captured: Some("d".into()),
        neg_category_ids: vec![3],
        not_exhaustive_category_ids: vec![4],
        extra: hotcoco::Extra::default(),
    };
    assert_eq!(
        serde_json::to_string(&full).unwrap(),
        r#"{"id":1,"file_name":"a.jpg","height":4,"width":5,"license":2,"coco_url":"c","flickr_url":"f","date_captured":"d","neg_category_ids":[3],"not_exhaustive_category_ids":[4]}"#
    );

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.json");
    let coco = COCO::from_dataset(Dataset {
        images: vec![bare],
        ..Default::default()
    });
    hotcoco::report::save_json(&coco.dataset, &path).unwrap();
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        saved["images"][0],
        serde_json::json!({"id": 30, "file_name": "", "height": 0, "width": 0,
            "neg_category_ids": [], "not_exhaustive_category_ids": []})
    );
}

// ── loadRes kind inference (pycocotools parity) ──────────────────────────────

/// pycocotools' loadRes checks `bbox`, then `segmentation`, then `keypoints`.
/// A results file whose annotations carry both a segmentation and keypoints
/// must be treated as segmentation results.
#[test]
fn load_res_segmentation_wins_over_keypoints() {
    let gt = COCO::from_dataset(gt_dataset());

    // A 4x4 box at (2,2) as a compressed RLE on the 20x20 image.
    let box_rle = mask::fr_bbox(&[2.0, 2.0, 4.0, 4.0], 20, 20).unwrap();
    let counts = mask::rle_to_string(&box_rle);

    let det = Annotation {
        image_id: 1,
        category_id: 1,
        segmentation: Some(Segmentation::CompressedRle {
            size: [20, 20],
            counts,
        }),
        // Keypoint extent is deliberately different from the mask bbox.
        keypoints: Some(vec![0.0, 0.0, 2.0, 10.0, 10.0, 2.0]),
        score: Some(0.9),
        ..Default::default()
    };
    let res = gt.load_res_anns(vec![det]).unwrap();
    let ann = &res.dataset.annotations[0];
    // Derived from the mask, not from the keypoint extent [0,0,10,10].
    assert_eq!(ann.bbox, Some([2.0, 2.0, 4.0, 4.0]));
    assert_eq!(ann.area, Some(16.0));
}

/// Empty keypoints used to fold to a [inf, inf, -inf, -inf] bbox with
/// infinite area, flowing into eval unflagged.
#[test]
fn load_res_empty_keypoints_derives_nothing() {
    let gt = COCO::from_dataset(gt_dataset());
    let det = Annotation {
        image_id: 1,
        category_id: 1,
        keypoints: Some(vec![]),
        score: Some(0.5),
        ..Default::default()
    };
    let res = gt.load_res_anns(vec![det]).unwrap();
    let ann = &res.dataset.annotations[0];
    assert_eq!(
        ann.bbox, None,
        "no bbox may be derived from empty keypoints"
    );
    assert_eq!(
        ann.area, None,
        "no area may be derived from empty keypoints"
    );
}

/// `fill_missing_areas` takes a compressed mask's pixel count from its string.
/// Where `ann_to_rle` has no mask — a malformed string, an image with no
/// record — it falls back to the box. An RLE carries its own size, so an
/// image record without `height`/`width` does not stop it.
#[test]
fn fill_missing_areas_from_compressed_counts() {
    let (counts, pixels) = two_box_counts();
    let mut ds = gt_dataset();
    ds.images.push(Image {
        id: 2,
        ..Default::default()
    });
    let ann = |id, image_id, counts: &str, bbox| Annotation {
        id,
        image_id,
        category_id: 1,
        segmentation: Some(compressed(counts)),
        bbox,
        ..Default::default()
    };
    ds.annotations = vec![
        ann(1, 1, &counts, Some([0.0, 0.0, 20.0, 20.0])),
        ann(2, 1, MALFORMED_COUNTS, Some([0.0, 0.0, 3.0, 7.0])),
        ann(3, 1, MALFORMED_COUNTS, None),
        ann(4, 99, &counts, Some([0.0, 0.0, 2.0, 3.0])),
        ann(5, 2, &counts, None),
    ];
    let mut coco = COCO::from_dataset(ds);
    coco.fill_missing_areas();
    let areas: Vec<_> = coco.dataset.annotations.iter().map(|a| a.area).collect();
    assert_eq!(
        areas,
        vec![Some(pixels), Some(21.0), None, Some(6.0), Some(pixels)]
    );
}

// ── Duplicate annotation ids ─────────────────────────────────────────────────

/// pycocotools' createIndex is last-write-wins in `anns` and appends every
/// occurrence to `imgToAnns`; both behaviors are kept, but the condition is
/// surfaced through `load_warnings()` instead of being silent.
#[test]
fn duplicate_ann_ids_warn_and_match_pycocotools() {
    let mut ds = gt_dataset();
    ds.annotations.push(Annotation {
        id: 1, // duplicate of the existing annotation id
        image_id: 1,
        category_id: 1,
        bbox: Some([5.0, 5.0, 2.0, 2.0]),
        area: Some(4.0),
        ..Default::default()
    });
    let coco = COCO::from_dataset(ds);

    // Warning surfaced.
    assert!(
        coco.load_warnings()
            .iter()
            .any(|w| w.contains("duplicate annotation id")),
        "expected a duplicate-id warning, got {:?}",
        coco.load_warnings()
    );
    // Last write wins in the id lookup.
    let ann = coco.get_ann(1).unwrap();
    assert_eq!(ann.bbox, Some([5.0, 5.0, 2.0, 2.0]));
    // Per-image list keeps both occurrences.
    assert_eq!(coco.get_ann_ids_for_img(1), &[1, 1]);
}

// ── Load warnings for results validation ─────────────────────────────────────

#[test]
fn load_res_unknown_image_id_recorded_in_warnings() {
    let gt = COCO::from_dataset(gt_dataset());
    let det = Annotation {
        image_id: 999, // not in GT
        category_id: 1,
        bbox: Some([0.0, 0.0, 1.0, 1.0]),
        score: Some(0.5),
        ..Default::default()
    };
    let res = gt.load_res_anns(vec![det]).unwrap();
    assert!(
        res.load_warnings()
            .iter()
            .any(|w| w.contains("image_id 999")),
        "expected an unknown-image_id warning, got {:?}",
        res.load_warnings()
    );

    // A clean load carries no warnings.
    let clean = COCO::from_dataset(gt_dataset());
    assert_eq!(clean.load_warnings(), Vec::<String>::new());
}

// ── Custom-key preservation ──────────────────────────────────────────────────

/// Unknown JSON keys on images, annotations, and categories survive
/// load → filter → save (pycocotools preserves them because it stores raw
/// dicts). Exercises the JSON loader end to end.
#[test]
fn extra_keys_survive_load_and_filter() {
    let json = r#"{
        "images": [{"id": 1, "file_name": "a.jpg", "height": 10, "width": 10,
                    "camera": "rig-3"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "bbox": [1.0, 1.0, 2.0, 2.0], "area": 4.0,
                         "confidence_source": "human", "track_id": 17}],
        "categories": [{"id": 1, "name": "thing", "taxonomy_code": "T-9"}]
    }"#;

    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(json.as_bytes()).unwrap();
    let coco = COCO::new(tmp.path()).unwrap();

    assert_eq!(
        coco.dataset.images[0].extra.get("camera"),
        Some(&serde_json::Value::from("rig-3"))
    );
    assert_eq!(
        coco.dataset.annotations[0].extra.get("track_id"),
        Some(&serde_json::Value::from(17))
    );
    assert_eq!(
        coco.dataset.categories[0].extra.get("taxonomy_code"),
        Some(&serde_json::Value::from("T-9"))
    );

    // Survives filter (clone-based) and merge.
    let filtered = coco.filter(Some(&[1]), None, None, false);
    assert_eq!(
        filtered.annotations[0].extra.get("confidence_source"),
        Some(&serde_json::Value::from("human"))
    );
    let merged = COCO::merge(&[&filtered]).unwrap();
    assert_eq!(
        merged.images[0].extra.get("camera"),
        Some(&serde_json::Value::from("rig-3"))
    );
}

// ── Manual load-timing guard ─────────────────────────────────────────────────

/// Not a pass/fail gate — prints load time for the flatten-field change.
/// Run with:
/// `cargo test -p hotcoco --release --test integration -- --ignored --nocapture load_timing`
#[test]
#[ignore = "needs data/annotations/instances_val2017.json; timing is machine-dependent"]
fn load_timing_val2017() {
    let path = std::path::Path::new("../../data/annotations/instances_val2017.json");
    if !path.exists() {
        eprintln!("val2017 annotations not present; skipping");
        return;
    }
    // Warm-up + 3 timed runs.
    let _ = COCO::new(path).unwrap();
    for i in 0..3 {
        let t = std::time::Instant::now();
        let coco = COCO::new(path).unwrap();
        eprintln!(
            "run {i}: loaded {} anns in {:?}",
            coco.dataset.annotations.len(),
            t.elapsed()
        );
    }
}

// ---------------------------------------------------------------------------
// Issue #5: a category record without `name` (pycocotools tolerates it,
// TorchMetrics emits it) loads with the `cat_<id>` placeholder, from both
// the JSON loader and `from_dataset`, and the load is flagged.
// ---------------------------------------------------------------------------

#[test]
fn category_without_name_loads_with_placeholder() {
    let json = r#"{"images":[{"id":1,"height":4,"width":4}],
                   "categories":[{"id":7},{"id":8,"name":"dog"}],
                   "annotations":[]}"#;
    let coco = load_json(json).unwrap();
    assert_eq!(coco.get_cat(7).unwrap().name, "cat_7");
    assert_eq!(coco.get_cat(8).unwrap().name, "dog");
    assert_eq!(coco.cat_name(7), "cat_7", "cat_name and the record agree");
    assert_eq!(
        coco.cat_name(99),
        "cat_99",
        "unknown id uses the same placeholder"
    );
    assert_eq!(coco.load_warnings().len(), 1);
    assert!(coco.load_warnings()[0].contains("without a name"));

    let mut ds = gt_dataset();
    ds.categories.push(Category {
        id: 3,
        ..Default::default()
    });
    let coco = COCO::from_dataset(ds);
    assert_eq!(coco.get_cat(3).unwrap().name, "cat_3");
}

#[test]
fn json_integral_floats_are_ints() {
    let coco = load_json(
        r#"{"images":[{"id":1.0,"height":4.0,"width":4.0,"license":2.0},{"id":2}],
            "categories":[{"id":1.0,"name":"a"}],
            "annotations":[{"id":1.0,"image_id":1.0,"category_id":1.0,"bbox":[0,0,1,1],
                            "area":1,"iscrowd":1.0,"is_group_of":1,"num_keypoints":3.0}]}"#,
    )
    .unwrap();
    let img = coco.get_img(1).unwrap();
    assert_eq!((img.height, img.width, img.license), (4, 4, Some(2)));
    let bare = coco.get_img(2).unwrap();
    assert_eq!(
        (bare.height, bare.width),
        (0, 0),
        "size is optional, as on the dict path"
    );
    let ann = coco.get_ann(1).unwrap();
    assert_eq!((ann.image_id, ann.category_id), (1, 1));
    assert!(ann.iscrowd, "iscrowd 1.0 is true");
    assert_eq!(
        ann.is_group_of,
        Some(true),
        "is_group_of 1 is true, as on the dict path"
    );
    assert_eq!(ann.num_keypoints, Some(3));
    assert_eq!(coco.get_cat(1).unwrap().name, "a");

    for bad in [r#"{"id":1.5}"#, r#"{"id":-1}"#, r#"{"id":"1"}"#] {
        let json = format!(r#"{{"images":[{bad}],"categories":[],"annotations":[]}}"#);
        assert!(load_json(&json).is_err(), "{bad} must not load");
    }
    let fractional_flag = r#"{"images":[{"id":1}],"categories":[],
        "annotations":[{"id":1,"image_id":1,"category_id":1,"iscrowd":0.5}]}"#;
    assert!(
        load_json(fractional_flag).is_err(),
        "iscrowd 0.5 is not a flag"
    );
}

#[test]
fn load_res_warns_when_most_boxes_look_like_corner_pairs() {
    let gt = COCO::from_dataset(gt_dataset());
    let res = gt.load_res_anns(corner_pair_dets()).unwrap();
    let w = box_format_warning(&res).expect("expected a box-format warning");
    assert!(w.contains("3 of 3"), "{w}");
}

#[test]
fn load_res_box_format_warning_needs_a_majority() {
    let gt = COCO::from_dataset(gt_dataset());
    // Three corner-pair-looking boxes against four that fit as [x, y, w, h].
    let mut dets = corner_pair_dets();
    for _ in 0..4 {
        dets.push(Annotation {
            image_id: 1,
            category_id: 1,
            bbox: Some([1.0, 1.0, 3.0, 3.0]),
            score: Some(0.5),
            ..Default::default()
        });
    }
    let res = gt.load_res_anns(dets).unwrap();
    assert!(
        box_format_warning(&res).is_none(),
        "{:?}",
        res.load_warnings()
    );
}

#[test]
fn load_res_box_format_warning_needs_image_sizes() {
    // No image size: nothing to measure against.
    let mut ds = gt_dataset();
    for img in &mut ds.images {
        img.width = 0;
        img.height = 0;
    }
    let gt = COCO::from_dataset(ds);
    let res = gt.load_res_anns(corner_pair_dets()).unwrap();
    assert!(
        box_format_warning(&res).is_none(),
        "{:?}",
        res.load_warnings()
    );
}

/// A detection with no score ranked as 0, so a results set without scores, or
/// with one left out, evaluated to a plausible number. pycocotools fails on
/// `d['score']`; the evaluator refuses it with an error naming the detection.
#[test]
fn a_detection_without_a_score_is_refused() {
    let gt = COCO::from_dataset(gt_dataset());
    let mut dataset = gt_dataset();
    dataset.annotations[0].score = None;
    let dt = COCO::from_dataset(dataset);
    let mut ev = hotcoco::COCOeval::new(gt, dt, hotcoco::IouType::Bbox);
    let err = ev.evaluate().unwrap_err();
    assert!(matches!(err, hotcoco::Error::InvalidInput(_)), "{err:?}");
    assert!(err.to_string().contains("has no score"), "{err}");
    assert!(ev.confusion_matrix(0.5, None, None).is_err());
}

/// An authored `area` wins over the derived one: COCO files carry mask areas
/// that differ from the box's.
#[test]
fn fill_missing_areas_keeps_authored_values() {
    let mut coco = COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, Some((100, 100)))],
        annotations: vec![
            Annotation {
                area: Some(7.0),
                ..gt_box(1, 1, 1, [0.0, 0.0, 10.0, 10.0])
            },
            Annotation {
                area: None,
                ..gt_box(2, 1, 1, [0.0, 0.0, 10.0, 10.0])
            },
            // Mask only: the pixel count.
            Annotation {
                id: 3,
                image_id: 1,
                category_id: 1,
                segmentation: Some(Segmentation::Polygon(vec![square(0.0, 0.0, 10.0)])),
                ..Default::default()
            },
        ],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    coco.fill_missing_areas();
    let areas: Vec<Option<f64>> = coco.dataset.annotations.iter().map(|a| a.area).collect();
    assert_eq!(areas, vec![Some(7.0), Some(100.0), Some(100.0)]);
}

/// COCO's instance `area` is the mask's pixel count, so a ground truth with a
/// mask takes its area from the mask even when it also has a box. A 40×40 box
/// (1600, medium) around a 30×30 polygon (900, small) is a small object, as
/// the detections' mask-derived areas say.
#[test]
fn fill_missing_areas_prefers_the_mask_over_the_box() {
    let poly = Segmentation::Polygon(vec![square(10.0, 10.0, 30.0)]);
    let gt_ann = Annotation {
        area: None,
        segmentation: Some(poly.clone()),
        ..gt_box(1, 1, 1, [10.0, 10.0, 40.0, 40.0])
    };
    let images = vec![image_with_dims(1, Some((200, 200)))];
    let mut coco = COCO::from_dataset(Dataset {
        images: images.clone(),
        annotations: vec![gt_ann.clone()],
        categories: vec![numbered_cat(1)],
        ..Default::default()
    });
    coco.fill_missing_areas();
    assert_eq!(coco.dataset.annotations[0].area, Some(900.0));

    let dt = Annotation {
        segmentation: Some(poly),
        ..det_box_without_id(1, 1, [10.0, 10.0, 30.0, 30.0], 0.9)
    };
    let mut se = StreamingEval::new(
        Params::new(IouType::Segm),
        EvalMode::Coco,
        vec![numbered_cat(1)],
    )
    .unwrap();
    se.update(images, vec![gt_ann], vec![dt]).unwrap();
    let mut ev = se.finalize();
    ev.accumulate();
    ev.summarize();
    let s = ev.stats().unwrap();
    // AP, APs, APm at indices 0, 3, 4.
    assert_close(s[0], 1.0);
    assert_close(s[3], 1.0);
    assert_eq!(s[4], -1.0, "no medium ground truth: APm is not computed");
}
