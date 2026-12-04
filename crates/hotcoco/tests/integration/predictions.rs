//! The gate for [`Predictions`]: loaded without a ground truth and then
//! paired with one, a set of detections is the results set `COCO::load_res`
//! builds from the same input, record for record and warning for warning.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use hotcoco::error::Error;
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{BoxDetections, BoxFormat, COCO, Predictions};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Every field of every record, and the warnings, of two results sets.
fn assert_same_results(got: &COCO, want: &COCO) {
    assert_eq!(
        serde_json::to_value(&got.dataset).unwrap(),
        serde_json::to_value(&want.dataset).unwrap()
    );
    assert_eq!(got.load_warnings(), want.load_warnings());
}

fn write(dir: &tempfile::TempDir, name: &str, text: &str) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, text).unwrap();
    path
}

fn invalid_input(e: Error) -> String {
    match e {
        Error::InvalidInput(msg) => msg,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn a_results_file_pairs_into_what_load_res_builds() {
    for (gt, dt) in [("gt.json", "dt.json"), ("edge_gt.json", "edge_dt.json")] {
        let gt = COCO::new(&fixture(gt)).unwrap();
        let pred = Predictions::load(&fixture(dt)).unwrap();
        assert_same_results(
            &pred.to_results(&gt).unwrap(),
            &gt.load_res(&fixture(dt)).unwrap(),
        );
    }
}

/// The ground truth of the record tests: two images with dimensions, and
/// keypoint categories, so every result kind derives what it can.
fn small_gt() -> COCO {
    COCO::from_dataset(Dataset {
        images: (1..=2)
            .map(|id| Image {
                id,
                height: 40,
                width: 50,
                ..Default::default()
            })
            .collect(),
        categories: vec![Category {
            id: 1,
            name: "person".into(),
            ..Default::default()
        }],
        ..Default::default()
    })
}

/// One results set per kind `load_res` tells apart, with a detection on an
/// image and in a category the ground truth lacks, so its warnings fire too.
fn result_sets() -> Vec<Vec<Annotation>> {
    let base = |image_id, score| Annotation {
        image_id,
        category_id: 1,
        score: Some(score),
        iscrowd: true,
        ..Default::default()
    };
    let rle = hotcoco::mask::encode(&[1u8; 6], 2, 3).unwrap();
    vec![
        vec![
            Annotation {
                bbox: Some([1.0, 2.0, 3.0, 4.0]),
                ..base(1, 0.9)
            },
            Annotation {
                bbox: Some([0.0, 0.0, 5.0, 5.0]),
                category_id: 9,
                ..base(7, 0.4)
            },
        ],
        vec![Annotation {
            segmentation: Some(Segmentation::CompressedRle {
                size: [rle.h, rle.w],
                counts: hotcoco::mask::rle_to_string(&rle),
            }),
            ..base(2, 0.8)
        }],
        vec![Annotation {
            keypoints: Some(vec![1.0, 1.0, 2.0, 5.0, 9.0, 1.0]),
            ..base(1, 0.7)
        }],
        vec![Annotation {
            obb: Some(Box::new([10.0, 10.0, 4.0, 2.0, 0.5])),
            ..base(2, 0.6)
        }],
    ]
}

#[test]
fn records_pair_into_what_load_res_anns_builds() {
    let gt = small_gt();
    for anns in result_sets() {
        let pred = Predictions::from_records(anns.clone()).unwrap();
        assert_eq!(pred.len(), anns.len());
        assert_same_results(
            &pred.to_results(&gt).unwrap(),
            &gt.load_res_anns(anns.clone()).unwrap(),
        );
        // Giving the records up builds the same results set.
        assert_same_results(
            &pred.into_results(&gt).unwrap(),
            &gt.load_res_anns(anns).unwrap(),
        );
    }
}

#[test]
fn every_box_format_pairs_into_the_xywh_records() {
    let gt = small_gt();
    let xywh = [[1.0, 2.0, 3.0, 4.0], [10.0, 0.0, 0.5, 8.0]];
    let as_format = |format: BoxFormat, [x, y, w, h]: [f64; 4]| match format {
        BoxFormat::Xywh => [x, y, w, h],
        BoxFormat::Xyxy => [x, y, x + w, y + h],
        BoxFormat::Cxcywh => [x + w / 2.0, y + h / 2.0, w, h],
    };
    let records: Vec<Annotation> = xywh
        .iter()
        .zip([0.9, 0.2])
        .map(|(b, score)| Annotation {
            image_id: 1,
            category_id: 1,
            bbox: Some(*b),
            score: Some(score),
            ..Default::default()
        })
        .collect();
    let want = gt.load_res_anns(records.clone()).unwrap();
    for format in [BoxFormat::Xywh, BoxFormat::Xyxy, BoxFormat::Cxcywh] {
        assert_eq!(format.name().parse::<BoxFormat>().unwrap(), format);
        let pred = Predictions::from_boxes(
            BoxDetections {
                image_ids: vec![1, 1],
                category_ids: vec![1, 1],
                boxes: xywh.iter().map(|b| as_format(format, *b)).collect(),
                scores: vec![0.9, 0.2],
            },
            format,
        )
        .unwrap();
        assert_eq!(pred.records().as_ref().len(), 2);
        assert_same_results(&pred.to_results(&gt).unwrap(), &want);
    }
}

#[test]
fn a_box_format_is_one_of_three_names() {
    let msg = invalid_input("XYXY".parse::<BoxFormat>().unwrap_err());
    assert!(msg.contains("\"xywh\", \"xyxy\", or \"cxcywh\""), "{msg}");
}

#[test]
fn box_columns_must_be_the_same_length_and_scores_rankable() {
    let dets = || BoxDetections {
        image_ids: vec![1, 2],
        category_ids: vec![1, 1],
        boxes: vec![[0.0, 0.0, 1.0, 1.0]; 2],
        scores: vec![0.5, 0.4],
    };
    let mut short = dets();
    short.scores.pop();
    let msg = invalid_input(Predictions::from_boxes(short, BoxFormat::Xywh).unwrap_err());
    assert!(
        msg.contains("scores has 1 entries and image_ids has 2"),
        "{msg}"
    );

    let mut nan = dets();
    nan.scores[1] = f64::NAN;
    let msg = invalid_input(Predictions::from_boxes(nan, BoxFormat::Xywh).unwrap_err());
    assert!(
        msg.contains("detection 1 (image_id 2) has a NaN score"),
        "{msg}"
    );
}

/// `load_res` takes a detection without a score, as pycocotools' `loadRes`
/// does; `Predictions` refuses it at load, before anything is ranked.
#[test]
fn a_prediction_needs_a_score_where_load_res_does_not() {
    let unscored = vec![Annotation {
        image_id: 1,
        category_id: 1,
        bbox: Some([0.0, 0.0, 1.0, 1.0]),
        ..Default::default()
    }];
    assert!(small_gt().load_res_anns(unscored.clone()).is_ok());
    let msg = invalid_input(Predictions::from_records(unscored).unwrap_err());
    assert!(
        msg.contains("annotation 0 (id 0, image_id 1) has no score"),
        "{msg}"
    );

    let dir = tempfile::tempdir().unwrap();
    let bbox = r#""image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]"#;
    for (name, score, want) in [
        ("missing.json", "", "has no score"),
        ("infinity.json", r#", "score": Infinity"#, "has no score"),
        ("nan.json", r#", "score": NaN"#, "has a NaN score at line"),
    ] {
        let path = write(&dir, name, &format!("[{{{bbox}{score}}}]"));
        let msg = invalid_input(Predictions::load(&path).unwrap_err());
        assert!(msg.contains(want), "{name}: {msg}");
    }
}

#[test]
fn a_non_finite_token_elsewhere_is_a_load_warning_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(
        &dir,
        "dt.json",
        r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.5, "extra": NaN}]"#,
    );
    let gt = small_gt();
    let pred = Predictions::load(&path).unwrap();
    assert_eq!(pred.load_warnings().len(), 1);
    assert!(pred.load_warnings()[0].contains("non-finite"));
    assert_same_results(&pred.to_results(&gt).unwrap(), &gt.load_res(&path).unwrap());
}
