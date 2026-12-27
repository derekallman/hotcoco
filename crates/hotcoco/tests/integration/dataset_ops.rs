//! Operations on a whole dataset: stats, filter, merge, split, sample, and
//! the healthcheck.

#![allow(clippy::unwrap_used)]

use std::collections::HashSet;

use hotcoco::types::{Annotation, Category, Dataset, Image};
use hotcoco::{COCO, quality};

use crate::support::{AnnExt, ann, cat, dataset, fixtures_dir, gt_dataset, img};

/// A 10-image dataset with one annotation per image, for the split/sample
/// tests that need more images than the 3-image `gt.json` fixture offers.
fn ten_image_coco() -> COCO {
    let images: Vec<Image> = (1..=10).map(img).collect();
    let annotations: Vec<Annotation> = (1..=10)
        .map(|i| ann(i, [0.0, 0.0, 10.0, 10.0]).in_img(i))
        .collect();
    COCO::from_dataset(dataset(images, vec![cat(1, "thing")], annotations))
}

/// Test dataset statistics computed from the gt.json fixture.
///
/// gt.json has 3 images (all 100x100), 5 annotations (0 crowd), 2 categories.
/// Annotations: img1/cat(400), img1/dog(900), img2/cat(1600), img2/cat(400), img3/dog(2500).
#[test]
fn test_dataset_stats() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");
    let stats = coco.stats();

    assert_eq!(stats.image_count, 3);
    assert_eq!(stats.annotation_count, 5);
    assert_eq!(stats.category_count, 2);
    assert_eq!(stats.crowd_count, 0);

    // per_category sorted by ann_count desc: cat(3) then dog(2)
    assert_eq!(stats.per_category.len(), 2);
    assert_eq!(stats.per_category[0].name, "cat");
    assert_eq!(stats.per_category[0].ann_count, 3);
    assert_eq!(stats.per_category[0].img_count, 2); // imgs 1 and 2
    assert_eq!(stats.per_category[0].crowd_count, 0);
    assert_eq!(stats.per_category[1].name, "dog");
    assert_eq!(stats.per_category[1].ann_count, 2);
    assert_eq!(stats.per_category[1].img_count, 2); // imgs 1 and 3
    assert_eq!(stats.per_category[1].crowd_count, 0);

    // All images are 100x100
    assert_eq!(stats.image_width.min, 100.0);
    assert_eq!(stats.image_width.max, 100.0);
    assert_eq!(stats.image_width.mean, 100.0);
    assert_eq!(stats.image_width.median, 100.0);
    assert_eq!(stats.image_height.min, 100.0);
    assert_eq!(stats.image_height.max, 100.0);

    // areas: 400, 900, 1600, 400, 2500 → sorted: 400, 400, 900, 1600, 2500
    assert_eq!(stats.annotation_area.min, 400.0);
    assert_eq!(stats.annotation_area.max, 2500.0);
    let expected_mean = (400.0 + 900.0 + 1600.0 + 400.0 + 2500.0) / 5.0;
    assert!((stats.annotation_area.mean - expected_mean).abs() < 1e-9);
    assert_eq!(stats.annotation_area.median, 900.0); // middle of 5 values
}

// ---------------------------------------------------------------------------
// Dataset operation tests: filter, merge, split, sample
// ---------------------------------------------------------------------------

/// gt.json: 3 images, 5 annotations, 2 categories (cat=1, dog=2)
/// - img1: ann1(cat), ann2(dog)
/// - img2: ann3(cat,area=1600), ann4(cat,area=400)
/// - img3: ann5(dog,area=2500)

#[test]
fn test_filter_by_cat() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Filter to cat_id=1 ("cat") only
    let filtered = coco.filter(Some(&[1]), None, None, true);

    // Annotations: 1(cat,img1), 3(cat,img2), 4(cat,img2) — 3 anns
    assert_eq!(filtered.annotations.len(), 3);
    // Images: img1 and img2 (img3 has only dog anns)
    assert_eq!(filtered.images.len(), 2);
    let img_ids: HashSet<u64> = filtered.images.iter().map(|i| i.id).collect();
    assert!(img_ids.contains(&1));
    assert!(img_ids.contains(&2));
    // Categories: only "cat"
    assert_eq!(filtered.categories.len(), 1);
    assert_eq!(filtered.categories[0].name, "cat");
}

#[test]
fn test_filter_drop_vs_keep_empty() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Filter to cat_id=1 with drop_empty_images=false: all 3 images kept
    let kept = coco.filter(Some(&[1]), None, None, false);
    assert_eq!(kept.images.len(), 3);
    assert_eq!(kept.annotations.len(), 3);

    // Same filter with drop_empty_images=true: only images with cat anns
    let dropped = coco.filter(Some(&[1]), None, None, true);
    assert_eq!(dropped.images.len(), 2);
    assert_eq!(dropped.annotations.len(), 3);
}

#[test]
fn test_filter_area_rng() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Keep only annotations with area in [500, 2000]
    // gt.json areas: 400, 900, 1600, 400, 2500
    // In range: 900(img1,dog), 1600(img2,cat)
    let filtered = coco.filter(None, None, Some([500.0, 2000.0]), true);
    assert_eq!(filtered.annotations.len(), 2);
    for ann in &filtered.annotations {
        let area = ann.area.unwrap_or(0.0);
        assert!((500.0..=2000.0).contains(&area), "area {area} out of range");
    }
}

#[test]
fn test_merge_same_cats() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Merge gt with a copy: should double images and annotations
    let ds1 = &coco.dataset;
    let ds2 = &coco.dataset;
    let merged = COCO::merge(&[ds1, ds2]).expect("Merge should succeed");

    // Image and annotation counts doubled
    assert_eq!(merged.images.len(), ds1.images.len() * 2);
    assert_eq!(merged.annotations.len(), ds1.annotations.len() * 2);

    // All image IDs must be globally unique
    let img_ids: HashSet<u64> = merged.images.iter().map(|i| i.id).collect();
    assert_eq!(
        img_ids.len(),
        merged.images.len(),
        "Image IDs must be unique"
    );

    // All annotation IDs must be globally unique
    let ann_ids: HashSet<u64> = merged.annotations.iter().map(|a| a.id).collect();
    assert_eq!(
        ann_ids.len(),
        merged.annotations.len(),
        "Ann IDs must be unique"
    );

    // Categories unchanged
    assert_eq!(merged.categories.len(), ds1.categories.len());
}

#[test]
fn test_merge_different_cats_error() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // Build a dataset with a different category taxonomy
    let mut ds2 = coco.dataset.clone();
    ds2.categories[0].name = "horse".into();

    let result = COCO::merge(&[&coco.dataset, &ds2]);
    assert!(result.is_err(), "Merging different taxonomies should fail");
}

#[test]
fn test_split_coverage() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    // 3 images, val_frac=0.33 → 1 val, 2 train (round(3*0.33)=1)
    let (train, val, test) = coco.split(0.33, None, 42).unwrap();
    assert!(test.is_none());

    let all_ids: HashSet<u64> = coco.dataset.images.iter().map(|i| i.id).collect();
    let train_ids: HashSet<u64> = train.images.iter().map(|i| i.id).collect();
    let val_ids: HashSet<u64> = val.images.iter().map(|i| i.id).collect();

    // No overlap
    assert!(
        train_ids.is_disjoint(&val_ids),
        "train and val must not overlap"
    );
    // Union covers all
    let union: HashSet<u64> = train_ids.union(&val_ids).copied().collect();
    assert_eq!(union, all_ids, "train+val must cover all images");

    // Annotation image_ids all reference valid images in their split
    for ann in &train.annotations {
        assert!(train_ids.contains(&ann.image_id));
    }
    for ann in &val.annotations {
        assert!(val_ids.contains(&ann.image_id));
    }
}

#[test]
fn test_split_determinism() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    let (train1, val1, _) = coco.split(0.33, None, 42).unwrap();
    let (train2, val2, _) = coco.split(0.33, None, 42).unwrap();

    let train1_ids: Vec<u64> = {
        let mut v: Vec<u64> = train1.images.iter().map(|i| i.id).collect();
        v.sort_unstable();
        v
    };
    let train2_ids: Vec<u64> = {
        let mut v: Vec<u64> = train2.images.iter().map(|i| i.id).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(train1_ids, train2_ids, "Same seed must produce same split");

    let val1_ids: Vec<u64> = {
        let mut v: Vec<u64> = val1.images.iter().map(|i| i.id).collect();
        v.sort_unstable();
        v
    };
    let val2_ids: Vec<u64> = {
        let mut v: Vec<u64> = val2.images.iter().map(|i| i.id).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(val1_ids, val2_ids, "Same seed must produce same split");

    // Different seeds must actually change the partition. The 3-image fixture
    // is too small to guarantee that for any given seed pair, so use a bigger
    // synthetic dataset; the shuffle is deterministic, so if *some* seed pair
    // in this range coincided we could simply pick another — finding none at
    // all would mean the seed is ignored, which is what this half asserts.
    // (The previous version computed a split for seed 99 and asserted nothing.)
    let images: Vec<Image> = (1..=12).map(img).collect();
    let big = COCO::from_dataset(dataset(images, vec![cat(1, "thing")], vec![]));
    let val_ids = |seed: u64| -> HashSet<u64> {
        let (_, val, _) = big.split(0.5, None, seed).unwrap();
        val.images.iter().map(|i| i.id).collect()
    };
    let baseline = val_ids(0);
    assert!(
        (1..8).any(|seed| val_ids(seed) != baseline),
        "seeds 1..8 all reproduced seed 0's split — the seed is being ignored"
    );
}

#[test]
fn test_sample_n() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    let sampled = coco.sample(Some(2), None, 42).unwrap();
    assert_eq!(sampled.images.len(), 2);

    // All annotations belong to sampled images
    let img_ids: HashSet<u64> = sampled.images.iter().map(|i| i.id).collect();
    for ann in &sampled.annotations {
        assert!(img_ids.contains(&ann.image_id));
    }

    // Categories preserved in full
    assert_eq!(sampled.categories.len(), coco.dataset.categories.len());
}

#[test]
fn test_sample_determinism() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");

    let s1 = coco.sample(Some(2), None, 42).unwrap();
    let s2 = coco.sample(Some(2), None, 42).unwrap();

    let ids1: HashSet<u64> = s1.images.iter().map(|i| i.id).collect();
    let ids2: HashSet<u64> = s2.images.iter().map(|i| i.id).collect();
    assert_eq!(ids1, ids2, "Same seed must produce same sample");
}

/// Three-way `split(val_frac, test_frac = Some(..))` — previously untested.
#[test]
fn test_split_three_way() {
    let coco = ten_image_coco();
    let (train, val, test) = coco.split(0.2, Some(0.3), 7).unwrap();
    let test = test.expect("test_frac requested a third split");

    // 10 images: round(10·0.2) = 2 val, round(10·0.3) = 3 test, 5 train.
    assert_eq!(val.images.len(), 2);
    assert_eq!(test.images.len(), 3);
    assert_eq!(train.images.len(), 5);

    let ids = |d: &Dataset| -> HashSet<u64> { d.images.iter().map(|i| i.id).collect() };
    let (tr, va, te) = (ids(&train), ids(&val), ids(&test));
    assert!(tr.is_disjoint(&va) && tr.is_disjoint(&te) && va.is_disjoint(&te));
    let mut all = tr.clone();
    all.extend(&va);
    all.extend(&te);
    assert_eq!(all.len(), 10, "the three splits must cover every image");

    // Annotations follow their images, and categories survive in every split.
    for (split, split_ids) in [(&train, &tr), (&val, &va), (&test, &te)] {
        for a in &split.annotations {
            assert!(split_ids.contains(&a.image_id));
        }
        assert_eq!(split.categories.len(), 1);
    }
}

/// Fraction-based `sample(frac = Some(..))` — previously only the `n` form was
/// tested.
#[test]
fn test_sample_frac() {
    let coco = ten_image_coco();

    let half = coco.sample(None, Some(0.5), 42).unwrap();
    assert_eq!(half.images.len(), 5);
    let img_ids: HashSet<u64> = half.images.iter().map(|i| i.id).collect();
    for a in &half.annotations {
        assert!(img_ids.contains(&a.image_id));
    }
    assert_eq!(half.categories.len(), coco.dataset.categories.len());

    // The count truncates: 10 · 0.35 = 3.5 → 3 images.
    assert_eq!(coco.sample(None, Some(0.35), 42).unwrap().images.len(), 3);
    // ...a whole product a float falls just short of is not truncated away:
    // 10 · 0.7 is 7, though the product is 7.000000000000001 or 6.999….
    for (frac, n) in [(0.7, 7), (0.3, 3), (0.6, 6), (0.29, 2)] {
        assert_eq!(
            coco.sample(None, Some(frac), 42).unwrap().images.len(),
            n,
            "{frac}"
        );
    }
    assert_eq!(coco.sample(None, Some(1.0), 42).unwrap().images.len(), 10);
}

/// A fraction outside `[0, 1]` is an error from core, never clamped: clamping
/// makes `val_frac = -1` an empty validation set and `0.9 + 0.9` a test set of
/// a tenth. The Python binding raises these errors as they are.
#[test]
fn split_and_sample_refuse_fractions_outside_zero_to_one() {
    let coco = ten_image_coco();
    let says = |r: hotcoco::error::Result<()>, what: &str| match r {
        Err(hotcoco::Error::InvalidInput(m)) => assert!(m.contains(what), "{m}"),
        other => panic!("{what}: {other:?}"),
    };
    for bad in [-0.1, 1.5, f64::NAN] {
        says(
            coco.sample(None, Some(bad), 0).map(|_| ()),
            "frac must be between 0 and 1",
        );
        says(
            coco.split(bad, None, 0).map(|_| ()),
            "val_frac must be between 0 and 1",
        );
        says(
            coco.split(0.1, Some(bad), 0).map(|_| ()),
            "test_frac must be between 0 and 1",
        );
    }
    says(
        coco.split(0.9, Some(0.9), 0).map(|_| ()),
        "val_frac + test_frac must be at most 1",
    );
    assert!(coco.split(0.5, Some(0.5), 0).is_ok());
    assert!(coco.split(0.0, Some(0.0), 0).is_ok());
}

#[test]
fn test_healthcheck_structural_errors() {
    let path = fixtures_dir().join("healthcheck_bad.json");
    let dataset: hotcoco::Dataset =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let report = quality::healthcheck(&dataset);

    let codes: Vec<&str> = report.errors.iter().map(|f| f.code).collect();
    assert!(
        codes.contains(&"duplicate_image_id"),
        "should detect duplicate image IDs"
    );
    assert!(
        codes.contains(&"duplicate_ann_id"),
        "should detect duplicate annotation IDs"
    );
    assert!(
        codes.contains(&"orphan_image_id"),
        "should detect orphan image_id in annotations"
    );
    assert!(
        codes.contains(&"orphan_category_id"),
        "should detect orphan category_id in annotations"
    );
    assert!(
        codes.contains(&"zero_dimensions"),
        "should detect zero height/width on images"
    );
}

#[test]
fn test_healthcheck_clean_dataset() {
    let path = fixtures_dir().join("gt.json");
    let dataset: hotcoco::Dataset =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let report = quality::healthcheck(&dataset);

    assert!(
        report.errors.is_empty(),
        "clean dataset should have no errors: {:?}",
        report.errors
    );
}

#[test]
fn test_healthcheck_quality_warnings() {
    let path = fixtures_dir().join("healthcheck_quality.json");
    let dataset: hotcoco::Dataset =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let report = quality::healthcheck(&dataset);

    let codes: Vec<&str> = report.warnings.iter().map(|f| f.code).collect();
    assert!(
        codes.contains(&"degenerate_bbox"),
        "should detect zero-width bbox"
    );
    assert!(
        codes.contains(&"bbox_out_of_bounds"),
        "should detect bbox extending outside image"
    );
    assert!(
        codes.contains(&"extreme_aspect_ratio"),
        "should detect extreme aspect ratio"
    );
    assert!(
        codes.contains(&"near_duplicate"),
        "should detect near-duplicate overlapping annotations"
    );
}

#[test]
fn test_healthcheck_summary() {
    let path = fixtures_dir().join("gt.json");
    let dataset: hotcoco::Dataset =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let report = quality::healthcheck(&dataset);

    assert_eq!(report.summary.num_images, 3);
    assert_eq!(report.summary.num_annotations, 5);
    assert_eq!(report.summary.num_categories, 2);
    assert_eq!(report.summary.images_without_annotations, 0);
    // cat: 3 annotations, dog: 2 annotations
    assert_eq!(report.summary.category_counts[0].0, "cat");
    assert_eq!(report.summary.category_counts[0].1, 3);
    assert_eq!(report.summary.category_counts[1].0, "dog");
    assert_eq!(report.summary.category_counts[1].1, 2);
    // imbalance: 3/2 = 1.5
    assert!((report.summary.imbalance_ratio - 1.5).abs() < 1e-9);
}

#[test]
fn test_healthcheck_compatibility() {
    let gt: hotcoco::Dataset = serde_json::from_str(
        r#"{
        "images": [
            {"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0}
        ],
        "categories": [{"id": 1, "name": "cat"}]
    }"#,
    )
    .unwrap();

    let dt: hotcoco::Dataset = serde_json::from_str(
        r#"{
        "images": [
            {"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}
        ],
        "annotations": [
            {"id": 1, "image_id": 999, "category_id": 1, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0, "score": 0.9},
            {"id": 2, "image_id": 1, "category_id": 999, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0, "score": 0.8},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0},
            {"id": 4, "image_id": 1, "category_id": 1, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0, "score": 1.5}
        ],
        "categories": [{"id": 1, "name": "cat"}]
    }"#,
    )
    .unwrap();

    let report = quality::healthcheck_compatibility(&gt, &dt);

    let codes: Vec<&str> = report
        .errors
        .iter()
        .map(|f| f.code)
        .chain(report.warnings.iter().map(|f| f.code))
        .collect();
    assert!(
        codes.contains(&"dt_orphan_image_id"),
        "should detect DT referencing unknown image ID"
    );
    assert!(
        codes.contains(&"dt_orphan_category_id"),
        "should detect DT referencing unknown category ID"
    );
    assert!(
        codes.contains(&"dt_missing_score"),
        "should detect DT missing score"
    );
    assert!(
        codes.contains(&"dt_score_out_of_range"),
        "should detect DT with score > 1.0"
    );
}

// ── COCO::merge id-offset overflow ───────────────────────────────────────────

#[test]
fn coco_merge_id_offset_overflow_errors() {
    let mut ds1 = gt_dataset();
    ds1.images[0].id = u64::MAX;
    ds1.annotations[0].image_id = u64::MAX;
    let ds2 = gt_dataset();
    // Second dataset's ids get offset by u64::MAX → must error, not wrap into
    // silent id collisions.
    assert!(COCO::merge(&[&ds1, &ds2]).is_err());

    // Sane inputs still merge.
    let a = gt_dataset();
    let b = gt_dataset();
    let merged = COCO::merge(&[&a, &b]).unwrap();
    assert_eq!(merged.images.len(), 2);
    let mut ids: Vec<u64> = merged.images.iter().map(|i| i.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 2, "image ids must stay unique after merge");
}

// ── Healthcheck ──────────────────────────────────────────────────────────────

/// A box past the top/left edge is out of bounds just like one past the
/// bottom/right edge.
#[test]
fn healthcheck_flags_bbox_past_top_left_edge() {
    let bboxes = [
        (1, [-50.0, -20.0, 30.0, 30.0]), // past top-left
        (2, [-5.0, 10.0, 30.0, 30.0]),   // past left only
        (3, [10.0, -5.0, 30.0, 30.0]),   // past top only
        (4, [10.0, 10.0, 30.0, 30.0]),   // inside
        (5, [0.0, 0.0, 640.0, 480.0]),   // exactly the image
        (6, [620.0, 10.0, 30.0, 30.0]),  // past right
    ];
    let dataset = Dataset {
        images: vec![Image {
            id: 1,
            file_name: "a.jpg".into(),
            width: 640,
            height: 480,
            ..Default::default()
        }],
        annotations: bboxes
            .iter()
            .map(|&(id, bbox)| Annotation {
                id,
                image_id: 1,
                category_id: 1,
                bbox: Some(bbox),
                area: Some(bbox[2] * bbox[3]),
                ..Default::default()
            })
            .collect(),
        categories: vec![Category {
            id: 1,
            name: "car".into(),
            ..Default::default()
        }],
        ..Default::default()
    };

    let report = quality::healthcheck(&dataset);
    let oob = report
        .warnings
        .iter()
        .find(|f| f.code == "bbox_out_of_bounds")
        .expect("bbox_out_of_bounds warning");
    let mut ids = oob.affected_ids.clone();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 2, 3, 6]);
}

#[test]
fn merge_remaps_lvis_category_lists() {
    let cats_a = vec![cat(1, "cat"), cat(2, "dog"), cat(3, "bird")];
    let cats_b = vec![cat(30, "bird"), cat(10, "cat"), cat(20, "dog")];

    let mut img_a = img(1);
    img_a.neg_category_ids = vec![2];
    img_a.not_exhaustive_category_ids = vec![3];

    let mut img_b = img(2);
    img_b.neg_category_ids = vec![10, 30];
    img_b.not_exhaustive_category_ids = vec![20];

    let ds_a = dataset(
        vec![img_a],
        cats_a,
        vec![ann(1, [0.0, 0.0, 10.0, 10.0]).in_img(1)],
    );
    let mut ann_b = ann(1, [0.0, 0.0, 10.0, 10.0]).in_img(2);
    ann_b.category_id = 20;
    let ds_b = dataset(vec![img_b], cats_b, vec![ann_b]);

    let coco_merged = COCO::merge(&[&ds_a, &ds_b]).unwrap();
    assert_eq!(coco_merged.images.len(), 2);
    assert_eq!(coco_merged.images[0].neg_category_ids, vec![2]);
    assert_eq!(coco_merged.images[0].not_exhaustive_category_ids, vec![3]);
    assert_eq!(coco_merged.images[1].neg_category_ids, vec![1, 3]);
    assert_eq!(coco_merged.images[1].not_exhaustive_category_ids, vec![2]);

    let native_a = hotcoco::data::Dataset::from_records(ds_a).unwrap();
    let native_b = hotcoco::data::Dataset::from_records(ds_b).unwrap();
    let native_merged = hotcoco::data::Dataset::merge(&[&native_a, &native_b]).unwrap();
    assert_eq!(native_merged.images()[0].absent_labels(), &[2]);
    assert_eq!(native_merged.images()[0].partial_labels(), &[3]);
    assert_eq!(native_merged.images()[1].absent_labels(), &[1, 3]);
    assert_eq!(native_merged.images()[1].partial_labels(), &[2]);
}

#[test]
fn healthcheck_distribution_affected_ids_are_sorted_by_category_id() {
    // Categories listed out of ID order: 50, 10, 30, 20, 40.
    let cats = vec![
        cat(50, "c50"),
        cat(10, "c10"),
        cat(30, "c30"),
        cat(20, "c20"),
        cat(40, "c40"),
    ];
    // 50 and 20 have 0 annotations; 30 and 10 have 1 annotation (< 10);
    // 40 has 10 annotations (not low).
    let mut anns = vec![
        Annotation {
            id: 1,
            image_id: 1,
            category_id: 30,
            bbox: Some([0.0, 0.0, 10.0, 10.0]),
            area: Some(100.0),
            ..Default::default()
        },
        Annotation {
            id: 2,
            image_id: 1,
            category_id: 10,
            bbox: Some([20.0, 20.0, 10.0, 10.0]),
            area: Some(100.0),
            ..Default::default()
        },
    ];
    for i in 0..10u64 {
        anns.push(Annotation {
            id: 100 + i,
            image_id: 1,
            category_id: 40,
            bbox: Some([0.0, 0.0, 10.0, 10.0]),
            area: Some(100.0),
            ..Default::default()
        });
    }
    let ds = dataset(vec![img(1)], cats, anns);
    for _ in 0..8 {
        let report = quality::healthcheck(&ds);
        let zero = report
            .warnings
            .iter()
            .find(|f| f.code == "zero_instance_category")
            .expect("zero_instance_category warning");
        assert_eq!(zero.affected_ids, vec![20, 50]);

        let low = report
            .warnings
            .iter()
            .find(|f| f.code == "low_instance_category")
            .expect("low_instance_category warning");
        assert_eq!(low.affected_ids, vec![10, 30]);
    }
}
