//! The gate for `data::Dataset`: a COCO file's records go in and come back
//! unchanged, and `DetectionEval` reports the same numbers whether it is fed
//! the records or the new types.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hotcoco::data::{self, ObjectFilter};
use hotcoco::error::Error;
use hotcoco::params::IouType;
use hotcoco::types::{
    Annotation, Category, Dataset, Extra, Image, Info, License, Rle, Segmentation,
};
use hotcoco::{COCO, DetectionEval, EvalMode, EvalReport, Predictions};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

fn invalid(result: Result<impl Sized, Error>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        Err(other) => panic!("expected InvalidInput, got {other:?}"),
        Ok(_) => panic!("expected InvalidInput, got Ok"),
    }
}

fn extra(pairs: &[(&str, Value)]) -> Extra {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect()
}

fn compressed(h: u32, w: u32, counts: Vec<u32>) -> Segmentation {
    Segmentation::CompressedRle {
        size: [h, w],
        counts: hotcoco::mask::rle_to_string(&Rle { h, w, counts }),
    }
}

/// A dataset whose records differ in what they carry: LVIS lists and unknown
/// keys on images and categories, a category with no name, and annotations
/// with and without each optional field, in every mask form a file holds.
fn mixed_dataset() -> Dataset {
    let images = vec![
        Image {
            id: 10,
            file_name: "a.jpg".into(),
            height: 4,
            width: 5,
            license: Some(2),
            coco_url: Some("http://coco/a".into()),
            flickr_url: Some("http://flickr/a".into()),
            date_captured: Some("2013-11-14".into()),
            neg_category_ids: vec![3],
            not_exhaustive_category_ids: vec![1, 2],
            extra: extra(&[("camera", json!("left")), ("pose", json!([0.5, 1]))]),
        },
        Image {
            id: 20,
            file_name: "b.jpg".into(),
            height: 40,
            width: 50,
            ..Default::default()
        },
        // No size, and no annotations.
        Image {
            id: 30,
            ..Default::default()
        },
    ];
    let categories = vec![
        Category {
            id: 1,
            name: "person".into(),
            supercategory: Some("living".into()),
            keypoints: Some(vec!["nose".into(), "tail".into()]),
            skeleton: Some(vec![[1, 2]]),
            extra: extra(&[
                ("color", json!([220, 20, 60])),
                ("synset", json!("person.n.01")),
            ]),
            ..Default::default()
        },
        Category {
            id: 3,
            name: "kite".into(),
            frequency: Some("r".into()),
            isthing: Some(true),
            ..Default::default()
        },
        // No name: `Classes` shows `cat_2`, the file keeps "".
        Category {
            id: 2,
            ..Default::default()
        },
    ];
    let annotations = vec![
        Annotation {
            id: 101,
            image_id: 20,
            category_id: 1,
            bbox: Some([1.0, 2.0, 30.0, 20.0]),
            area: Some(450.5),
            segmentation: Some(Segmentation::Polygon(vec![
                vec![1.0, 2.0, 31.0, 2.0, 31.0, 22.0],
                vec![5.5, 5.5, 9.0, 5.5, 9.0, 9.25],
            ])),
            keypoints: Some(vec![3.0, 4.0, 2.0, 0.0, 0.0, 0.0]),
            num_keypoints: Some(1),
            ..Default::default()
        },
        Annotation {
            id: 102,
            image_id: 10,
            category_id: 3,
            iscrowd: true,
            segmentation: Some(compressed(4, 5, vec![3, 6, 11])),
            bbox: Some([0.0, 0.0, 3.0, 4.0]),
            area: Some(6.0),
            extra: extra(&[("attributes", json!({"occluded": true}))]),
            ..Default::default()
        },
        Annotation {
            id: 103,
            image_id: 10,
            category_id: 1,
            segmentation: Some(Segmentation::UncompressedRle {
                size: [4, 5],
                counts: vec![2, 5, 13],
            }),
            ..Default::default()
        },
        Annotation {
            id: 104,
            image_id: 10,
            category_id: 2,
            // Runs that stop short of the canvas, in both spellings.
            segmentation: Some(Segmentation::UncompressedRle {
                size: [4, 5],
                counts: vec![3, 2],
            }),
            area: Some(2.0),
            ..Default::default()
        },
        Annotation {
            id: 105,
            image_id: 10,
            category_id: 2,
            segmentation: Some(compressed(4, 5, vec![1, 4])),
            is_group_of: Some(false),
            ..Default::default()
        },
        // A box and nothing else, on the same image as a polygon.
        Annotation {
            id: 106,
            image_id: 20,
            category_id: 3,
            bbox: Some([0.5, 0.5, 2.0, 2.0]),
            obb: Some(Box::new([10.0, 10.0, 4.0, 2.0, 0.5])),
            ..Default::default()
        },
        // On an image the dataset lacks, with a polygon and a score.
        Annotation {
            id: 107,
            image_id: 999,
            category_id: 1,
            segmentation: Some(Segmentation::Polygon(vec![vec![
                0.0, 0.0, 2.0, 0.0, 2.0, 2.0,
            ]])),
            score: Some(0.5),
            ..Default::default()
        },
        // Nothing but its ids.
        Annotation {
            id: 108,
            image_id: 20,
            category_id: 1,
            ..Default::default()
        },
    ];
    Dataset {
        info: Some(Info {
            year: Some(2017),
            version: Some("1.0".into()),
            description: Some("mixed".into()),
            contributor: None,
            url: None,
            date_created: Some("2017/09/01".into()),
        }),
        images,
        annotations,
        categories,
        licenses: vec![License {
            id: 2,
            name: Some("CC".into()),
            url: None,
        }],
    }
}

fn as_json<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

#[test]
fn a_dataset_round_trips_record_for_record() {
    let records = mixed_dataset();
    let dataset = data::Dataset::from_records(records.clone()).unwrap();
    let back = dataset.to_records();
    assert_eq!(as_json(&back), as_json(&records));

    // The forms survive, not just the JSON.
    let seg = |i: usize| back.annotations[i].segmentation.as_ref();
    assert!(matches!(seg(0), Some(Segmentation::Polygon(p)) if p.len() == 2));
    assert!(matches!(seg(1), Some(Segmentation::CompressedRle { .. })));
    assert!(
        matches!(seg(2), Some(Segmentation::UncompressedRle { counts, .. }) if counts == &[2, 5, 13])
    );
    assert!(
        matches!(seg(3), Some(Segmentation::UncompressedRle { counts, .. }) if counts == &[3, 2])
    );
    assert!(seg(5).is_none());
    assert_eq!(back.categories[2].name, "", "the file's empty name");
    assert_eq!(dataset.classes().get(2).unwrap().name(), "cat_2");

    // A polygon is drawn on its image; one on an unknown image keeps (0, 0).
    let masks = dataset.annotations().masks().unwrap();
    assert_eq!(masks.size(0), Some((40, 50)));
    assert_eq!(masks.size(6), Some((0, 0)));
    assert_eq!(masks.areas().unwrap()[2], 5);

    // An empty dataset, and one with no annotations.
    let empty = data::Dataset::from_records(Dataset::default()).unwrap();
    assert!(empty.is_empty());
    assert_eq!(as_json(&empty.to_records()), as_json(&Dataset::default()));
    let mut bare = mixed_dataset();
    bare.annotations.clear();
    let dataset = data::Dataset::from_records(bare.clone()).unwrap();
    assert_eq!(as_json(&dataset.to_records()), as_json(&bare));
}

/// What a JSON value holds that this model reads.
enum Found {
    Dataset(Dataset),
    Results(Vec<Annotation>),
}

/// Every dataset and results list inside `value`, at any depth: fixtures
/// nest them under keys such as `gt` and `dt`.
fn find(value: &Value, out: &mut Vec<Found>) {
    match value {
        Value::Object(map) => {
            let shaped = map.get("annotations").is_some_and(Value::is_array)
                && (map.contains_key("images") || map.contains_key("categories"));
            if shaped {
                if let Ok(dataset) = serde_json::from_value::<Dataset>(value.clone()) {
                    out.push(Found::Dataset(dataset));
                    // A fixture may keep its detections beside the three lists.
                    let known = ["images", "annotations", "categories", "info", "licenses"];
                    let others = map.iter().filter(|(k, _)| !known.contains(&k.as_str()));
                    others.for_each(|(_, v)| find(v, out));
                    return;
                }
            }
            map.values().for_each(|v| find(v, out));
        }
        Value::Array(items) => {
            let result = |v: &Value| v.get("image_id").is_some() && v.get("category_id").is_some();
            if !items.is_empty() && items.iter().all(result) {
                if let Ok(records) = serde_json::from_value::<Vec<Annotation>>(value.clone()) {
                    out.push(Found::Results(records));
                    return;
                }
            }
            for item in items {
                find(item, out);
            }
        }
        _ => {}
    }
}

fn json_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            json_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "json") {
            out.push(path);
        }
    }
}

/// Every COCO-shaped JSON under the repository's test trees round-trips.
#[test]
fn every_fixture_round_trips() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    json_files(&manifest.join("tests/fixtures"), &mut files);
    json_files(&manifest.join("../../tests"), &mut files);
    files.sort();

    let (mut datasets, mut results, mut objects) = (0, 0, 0);
    let mut refused = Vec::new();
    for file in &files {
        let Ok(text) = std::fs::read_to_string(file) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let mut found = Vec::new();
        find(&value, &mut found);
        for item in found {
            match item {
                Found::Dataset(records) => match data::Dataset::from_records(records.clone()) {
                    Ok(dataset) => {
                        assert_eq!(
                            as_json(&dataset.to_records()),
                            as_json(&records),
                            "{}",
                            file.display()
                        );
                        // And the indexed form an evaluator reads is the one
                        // the records give.
                        assert_eq!(
                            as_json(&dataset.to_coco().dataset),
                            as_json(&COCO::from_dataset(records.clone()).dataset),
                            "{}",
                            file.display()
                        );
                        datasets += 1;
                        objects += records.annotations.len();
                    }
                    Err(e) => refused.push(format!("{}: {e}", file.display())),
                },
                Found::Results(records) => {
                    let scored = records.iter().all(|r| r.score.is_some_and(|s| !s.is_nan()));
                    let back = if scored {
                        data::Predictions::from_records(records.clone(), |_| None)
                            .map(|p| p.to_records())
                    } else {
                        data::Annotations::from_records(records.clone(), |_| None)
                            .map(|a| a.to_records())
                    };
                    match back {
                        Ok(back) => {
                            assert_eq!(as_json(&back), as_json(&records), "{}", file.display());
                            results += 1;
                            objects += records.len();
                        }
                        Err(e) => refused.push(format!("{}: {e}", file.display())),
                    }
                }
            }
        }
    }
    println!("{datasets} datasets and {results} results lists, {objects} objects");
    for line in &refused {
        println!("refused: {line}");
    }
    // The model refuses one thing a record list can hold, and nothing else.
    for line in &refused {
        assert!(line.contains("appears more than once"), "{line}");
    }
    assert!(
        datasets >= 50 && results >= 15,
        "{datasets} datasets, {results} results"
    );
    assert!(objects > 100);
}

#[test]
fn images_and_their_rows_are_read_by_position_and_by_id() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();
    assert_eq!(dataset.len(), 3);
    assert!(!dataset.is_empty());
    let ids: Vec<u64> = dataset.images().iter().map(data::Image::id).collect();
    assert_eq!(ids, [10, 20, 30], "file order");

    let image = dataset.get(10).unwrap();
    assert_eq!(image.id(), 10);
    assert_eq!(image.file_name(), Some("a.jpg"));
    assert_eq!((image.width(), image.height()), (Some(5), Some(4)));
    assert_eq!(image.license(), Some(2));
    assert_eq!(image.coco_url(), Some("http://coco/a"));
    assert_eq!(image.flickr_url(), Some("http://flickr/a"));
    assert_eq!(image.date_captured(), Some("2013-11-14"));
    assert_eq!(image.absent_labels(), [3]);
    assert_eq!(image.partial_labels(), [1, 2]);
    assert_eq!(image.extra().get("camera"), Some(&json!("left")));
    let bare = dataset.get(30).unwrap();
    assert_eq!(
        (bare.width(), bare.height()),
        (None, None),
        "0 reads as none"
    );
    assert_eq!(bare.file_name(), None);
    assert!(bare.license().is_none() && bare.coco_url().is_none());
    assert!(bare.absent_labels().is_empty() && bare.extra().is_empty());

    assert_eq!(dataset.position(20), Some(1));
    assert_eq!(dataset.position(999), None);
    assert!(dataset.get(999).is_none());

    assert_eq!(dataset.rows_of(0), [1, 2, 3, 4]);
    assert_eq!(dataset.rows_of(1), [0, 5, 7]);
    assert_eq!(dataset.rows_of(2), [0u32; 0]);
    assert!(dataset.rows_of(3).is_empty(), "out of range");
    assert_eq!(
        dataset.annotations().len(),
        8,
        "the orphan row is still an object"
    );
    let on_20 = dataset.annotations_of(1);
    assert_eq!(on_20.ids().unwrap(), [101, 106, 108]);
    assert_eq!(on_20.image_ids().unwrap(), [20, 20, 20]);
    assert!(dataset.annotations_of(2).is_empty());
    assert!(dataset.annotations_of(9).is_empty());

    assert_eq!(dataset.classes().ids(), [1, 3, 2]);
    assert_eq!(dataset.classes().get(3).unwrap().frequency(), Some("r"));
}

#[test]
fn select_images_takes_images_with_their_rows() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();
    let picked = dataset.select_images(&[2, 0]).unwrap();
    let ids: Vec<u64> = picked.images().iter().map(data::Image::id).collect();
    assert_eq!(ids, [30, 10]);
    assert_eq!(picked.annotations().ids().unwrap(), [102, 103, 104, 105]);
    assert_eq!(picked.rows_of(1), [0, 1, 2, 3]);
    assert_eq!(picked.rows_of(0), [0u32; 0]);
    assert_eq!(picked.classes().ids(), [1, 3, 2], "the class list is kept");
    assert_eq!(picked.position(10), Some(1));
    assert_eq!(picked.position(20), None);

    // What is left is the records a file of those images would hold.
    let mut want = mixed_dataset();
    want.images = vec![want.images[2].clone(), want.images[0].clone()];
    want.annotations.retain(|a| a.image_id == 10);
    assert_eq!(as_json(&picked.to_records()), as_json(&want));

    assert!(dataset.select_images(&[]).unwrap().is_empty());
    assert!(invalid(dataset.select_images(&[0, 3])).contains("position 3 is out of range"));
    assert!(invalid(dataset.select_images(&[1, 1])).contains("more than once"));
}

fn class(id: u64, name: &str) -> Category {
    Category {
        id,
        name: name.into(),
        ..Default::default()
    }
}

fn boxed(id: u64, image_id: u64, category_id: u64, bbox: [f64; 4]) -> Annotation {
    Annotation {
        id,
        image_id,
        category_id,
        bbox: Some(bbox),
        area: Some(bbox[2] * bbox[3]),
        ..Default::default()
    }
}

fn evaluate(
    gt: &data::Dataset,
    pred: &data::Predictions,
    iou_type: IouType,
    mode: EvalMode,
) -> EvalReport {
    let mut ev = DetectionEval::new(mode.default_params(iou_type), mode, None).unwrap();
    ev.update(&Arc::new(gt.to_coco()), &pred.to_engine().unwrap())
        .unwrap();
    ev.compute().unwrap()
}

/// An image with no person on which a model predicts a person is a false
/// positive; dropping the image would raise the score wrongly.
#[test]
fn a_label_filter_keeps_the_image_a_false_positive_is_on() {
    let dataset = data::Dataset::from_records(Dataset {
        images: (1..=2)
            .map(|id| Image {
                id,
                width: 100,
                height: 100,
                ..Default::default()
            })
            .collect(),
        categories: vec![class(1, "person"), class(2, "dog")],
        annotations: vec![
            boxed(1, 1, 1, [10.0, 10.0, 40.0, 40.0]),
            // Image 2 has a dog and no person.
            boxed(2, 2, 2, [10.0, 10.0, 40.0, 40.0]),
        ],
        ..Default::default()
    })
    .unwrap();
    let pred = data::Predictions::from_columns(
        data::ObjectColumns::new(vec![1, 1])
            .image_ids(vec![1, 2])
            .boxes(vec![[10.0, 10.0, 40.0, 40.0]; 2], hotcoco::BoxFormat::Xywh)
            // The wrong one outranks the right one.
            .scores(vec![0.5, 0.9]),
    )
    .unwrap();

    let people = dataset.filter(&ObjectFilter::new().labels([1]));
    assert_eq!(people.len(), 2, "image 2 is kept with no objects");
    assert_eq!(people.rows_of(1), [0u32; 0]);
    assert_eq!(people.annotations().ids().unwrap(), [1]);
    assert_eq!(people.classes().ids(), [1, 2], "the class list is kept");
    let ap = evaluate(&people, &pred, IouType::Bbox, EvalMode::Coco).metrics["AP"].unwrap();
    assert!(
        ap < 0.6,
        "the person predicted on image 2 counts against AP: {ap}"
    );

    // Had the image gone with its objects, the false positive would vanish.
    let dropped = people.select_images(&[0]).unwrap();
    let inflated = evaluate(&dropped, &pred, IouType::Bbox, EvalMode::Coco).metrics["AP"].unwrap();
    assert!((inflated - 1.0).abs() < 1e-9, "{inflated}");
}

#[test]
fn an_image_ids_filter_selects_images() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();

    let on_20 = dataset.filter(&ObjectFilter::new().image_ids([20, 999]));
    assert_eq!(on_20.len(), 1, "the other images are dropped");
    assert_eq!(on_20.images()[0].id(), 20);
    assert_eq!(on_20.annotations().ids().unwrap(), [101, 106, 108]);
    assert_eq!(on_20.rows_of(0), [0, 1, 2]);
    assert_eq!(on_20.classes().len(), 3);
    let empty_image = dataset.filter(&ObjectFilter::new().image_ids([30]));
    assert_eq!((empty_image.len(), empty_image.annotations().len()), (1, 0));

    // A label condition drops objects and keeps every image and class.
    let kites = dataset.filter(&ObjectFilter::new().labels([3]));
    assert_eq!(kites.len(), 3);
    assert_eq!(kites.annotations().ids().unwrap(), [102, 106]);
    assert_eq!(kites.rows_of(0), [0]);
    assert_eq!(kites.rows_of(1), [1]);
    assert_eq!(kites.classes().ids(), [1, 3, 2]);

    // Both: the images named, and on them the objects that match.
    let both = dataset.filter(&ObjectFilter::new().image_ids([10, 30]).labels([2]));
    assert_eq!(both.len(), 2);
    assert_eq!(both.annotations().ids().unwrap(), [104, 105]);

    // No condition keeps everything, the orphan row included.
    let all = dataset.filter(&ObjectFilter::new());
    assert_eq!(as_json(&all.to_records()), as_json(&mixed_dataset()));
}

#[test]
fn filter_rows_keeps_every_image_and_class() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();
    let crowd = dataset.annotations().crowd().to_vec();
    let crowds = dataset.filter_rows(&crowd).unwrap();
    assert_eq!(crowds.annotations().ids().unwrap(), [102]);
    assert_eq!(crowds.len(), 3);
    assert_eq!(crowds.classes().len(), 3);
    assert_eq!(crowds.rows_of(0), [0]);
    assert_eq!(crowds.rows_of(1), [0u32; 0]);
    let message = invalid(dataset.filter_rows(&[true, false]));
    assert!(message.contains('2') && message.contains('8'), "{message}");
}

#[test]
fn with_classes_swaps_the_class_list_for_one_with_the_same_labels() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();
    let grouped = dataset.classes().with_parents([("living", "thing")]);
    let with = dataset.with_classes(grouped).unwrap();
    assert_eq!(with.classes().ancestors(1).unwrap(), ["living", "thing"]);
    assert_eq!(dataset.classes().ancestors(1).unwrap(), ["living"]);
    assert_eq!(as_json(&with.to_records()), as_json(&mixed_dataset()));

    let fewer = data::Classes::from_categories(vec![class(1, "person")]).unwrap();
    assert!(invalid(dataset.with_classes(fewer)).contains("must be the same"));
    let other =
        data::Classes::from_categories(vec![class(1, "person"), class(3, "kite"), class(4, "dog")])
            .unwrap();
    assert!(invalid(dataset.with_classes(other)).contains("must be the same"));
}

#[test]
fn duplicate_category_ids_are_refused() {
    let mut records = mixed_dataset();
    records.categories.push(class(1, "again"));
    assert!(invalid(data::Dataset::from_records(records)).contains("appears more than once"));
}

/// What a run list looks like is the file's business: a compressed RLE with
/// zero-length runs is one mask to `Masks` and its own string to the file.
#[test]
fn a_compressed_rle_that_is_not_canonical_round_trips() {
    let spelled = compressed(4, 5, vec![3, 0, 0, 6, 0, 0, 11, 0]);
    let canonical = compressed(4, 5, vec![3, 6, 11]);
    assert_ne!(as_json(&spelled), as_json(&canonical));
    let mut records = mixed_dataset();
    records.annotations[1].segmentation = Some(spelled.clone());
    records.annotations[4].segmentation = Some(canonical.clone());

    let dataset = data::Dataset::from_records(records.clone()).unwrap();
    assert_eq!(as_json(&dataset.to_records()), as_json(&records));
    // One mask, however it was written.
    let masks = dataset.annotations().masks().unwrap();
    assert_eq!(masks.rle(1).unwrap().counts, [3, 6, 11]);
    assert_eq!(masks.select(&[1]).unwrap(), masks.select(&[4]).unwrap());
    // Through an operation, a file, and the serialized form.
    let kept = dataset.filter(&ObjectFilter::new().image_ids([10]));
    assert_eq!(
        as_json(&kept.to_records().annotations[0].segmentation),
        as_json(&spelled)
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gt.json");
    dataset.save(&path).unwrap();
    let again = data::Dataset::load(&path).unwrap();
    assert_eq!(as_json(&again.to_records()), as_json(&records));
    let text = serde_json::to_string(&dataset).unwrap();
    let back: data::Dataset = serde_json::from_str(&text).unwrap();
    assert_eq!(as_json(&back.to_records()), as_json(&records));
}

/// What an evaluation of `gt` and `dets` gives: the report as JSON and the
/// update's warnings, or the error's text.
fn outcome(
    gt: hotcoco::error::Result<(Arc<COCO>, Predictions)>,
    iou_type: IouType,
) -> Result<(Value, Vec<String>), String> {
    let run = || {
        let (gt, pred) = gt?;
        let mode = EvalMode::Coco;
        let mut ev = DetectionEval::new(mode.default_params(iou_type), mode, None)?;
        let warnings = ev.update(&gt, &pred)?;
        Ok::<_, Error>((as_json(&ev.compute()?), warnings))
    };
    run().map_err(|e| format!("{e:?}"))
}

/// A mask the door check refuses does not stop a file from loading: the row
/// is kept as its record holds it, flagged, and warned about once, and an
/// evaluation does with it what it does with the records.
#[test]
fn a_mask_that_cannot_be_read_loads_with_a_warning() {
    let garbage = Segmentation::CompressedRle {
        size: [4, 5],
        counts: "\u{1}\u{2}!!".into(),
    };
    let overrun = Segmentation::UncompressedRle {
        size: [4, 5],
        counts: vec![30, 2],
    };
    let not_finite = Segmentation::Polygon(vec![vec![1.0, 2.0, f64::NAN, 2.0, 31.0, 22.0]]);
    for (what, at, bad, reason) in [
        (
            "garbage counts",
            1,
            garbage,
            "annotation 1 (id 102, image_id 10): ",
        ),
        (
            "runs past the canvas",
            2,
            overrun,
            "annotation 2 (id 103, image_id 10): invalid RLE: total counts 32 exceed h*w=20",
        ),
        (
            "a NaN in a polygon",
            0,
            not_finite,
            "annotation 0 (id 101, image_id 20): polygon 0 holds NaN",
        ),
    ] {
        let mut records = mixed_dataset();
        records.annotations[at].segmentation = Some(bad.clone());
        let dataset = data::Dataset::from_records(records.clone()).unwrap();

        // One more warning than the records give `COCO`, and `to_coco` is
        // the `COCO` of the records.
        let coco = COCO::from_dataset(records.clone());
        let warnings = dataset.load_warnings();
        assert_eq!(warnings.len(), coco.load_warnings().len() + 1, "{what}");
        let ours: Vec<&String> = warnings
            .iter()
            .filter(|w| !coco.load_warnings().contains(w))
            .collect();
        assert_eq!(ours.len(), 1, "{what}: {warnings:?}");
        assert!(
            ours[0].starts_with("1 segmentation(s) could not be read as a mask (first: "),
            "{what}: {ours:?}"
        );
        assert!(ours[0].contains(reason), "{what}: {ours:?}");
        assert_eq!(dataset.to_coco().load_warnings(), coco.load_warnings());
        assert_eq!(as_json(&dataset.to_coco().dataset), as_json(&coco.dataset));

        // The record is unchanged; the batch holds an empty mask in its row.
        let back = dataset.to_records();
        assert_eq!(
            format!("{:?}", back.annotations[at].segmentation),
            format!("{:?}", Some(&bad)),
            "{what}"
        );
        assert_eq!(as_json(&back), as_json(&records), "{what}");
        let annotations = dataset.annotations();
        assert_eq!(annotations.masks().unwrap().size(at), Some((0, 0)));
        let flagged: Vec<usize> = (0..annotations.len())
            .filter(|&row| annotations.mask_unreadable().unwrap()[row])
            .collect();
        assert_eq!(flagged, [at], "{what}");
        // Rows 5 and 7 have no segmentation: missing, and not unreadable.
        let missing: Vec<usize> = (0..annotations.len())
            .filter(|&row| annotations.mask_missing().unwrap()[row])
            .collect();
        let mut want = vec![at, 5, 7];
        want.sort_unstable();
        assert_eq!(missing, want, "{what}");

        // Narrowed past the row, the warning goes with it.
        let image = records.annotations[at].image_id;
        let other = if image == 10 { 20 } else { 10 };
        let rest = dataset.filter(&ObjectFilter::new().image_ids([other]));
        assert!(
            !rest
                .load_warnings()
                .iter()
                .any(|w| w.contains("could not be read")),
            "{what}"
        );
        // On its own image the row is still there, at another position.
        let same = dataset.filter(&ObjectFilter::new().image_ids([image]));
        let kept: Vec<&String> = same
            .load_warnings()
            .iter()
            .filter(|w| w.contains("could not be read"))
            .collect();
        assert_eq!(kept.len(), 1, "{what}");
        assert!(
            kept[0].starts_with("1 segmentation(s) ")
                && kept[0].contains(&reason[reason.find(" (id").unwrap()..]),
            "{what}: {kept:?}"
        );
        // The serialized form warns once, not twice.
        if what != "a NaN in a polygon" {
            let text = serde_json::to_string(&dataset).unwrap();
            let restored: data::Dataset = serde_json::from_str(&text).unwrap();
            assert_eq!(restored.load_warnings(), warnings, "{what}");
        }

        // As ground truth and as predictions, a box run and a mask run each
        // end as they do on the records.
        let dets: Vec<Annotation> = records
            .annotations
            .iter()
            .filter(|a| a.image_id != 999)
            .map(|a| Annotation {
                id: 0,
                score: Some(0.5),
                bbox: a.bbox.or(Some([0.0, 0.0, 2.0, 2.0])),
                iscrowd: false,
                ..a.clone()
            })
            .collect();
        let good = mixed_dataset();
        for iou_type in [IouType::Bbox, IouType::Segm] {
            let good_dets: Vec<Annotation> = dets
                .iter()
                .filter(|d| format!("{:?}", d.segmentation) != format!("{:?}", Some(&bad)))
                .cloned()
                .collect();
            // Bad ground truth.
            let old = outcome(
                Predictions::from_records(good_dets.clone())
                    .map(|p| (Arc::new(COCO::from_dataset(records.clone())), p)),
                iou_type,
            );
            let new = outcome(
                data::Predictions::from_records(good_dets.clone(), |_| None)
                    .and_then(|p| p.to_engine())
                    .map(|p| (Arc::new(dataset.to_coco()), p)),
                iou_type,
            );
            assert_eq!(new, old, "{what}, ground truth, {iou_type:?}");
            // Bad predictions.
            let old_dt = outcome(
                Predictions::from_records(dets.clone())
                    .map(|p| (Arc::new(COCO::from_dataset(good.clone())), p)),
                iou_type,
            );
            let pred = data::Predictions::from_records(dets.clone(), |_| None).unwrap();
            assert_eq!(pred.load_warnings().len(), 1, "{what}");
            let new_dt = outcome(
                pred.to_engine()
                    .map(|p| (Arc::new(COCO::from_dataset(good.clone())), p)),
                iou_type,
            );
            // The load warning rides with the predictions into the update.
            let new_dt = new_dt.map(|(report, warnings)| {
                let warnings: Vec<String> = warnings
                    .into_iter()
                    .filter(|w| !pred.load_warnings().contains(w))
                    .collect();
                (report, warnings)
            });
            assert_eq!(new_dt, old_dt, "{what}, predictions, {iou_type:?}");
            // Pinned: the records path evaluates every one of these, in a
            // box run and in a mask run, so the new types do too.
            assert!(old.is_ok(), "{what}, {iou_type:?}: {old:?}");
            assert!(old_dt.is_ok(), "{what}, {iou_type:?}: {old_dt:?}");
        }
    }

    // Through a file, where the warning is one of the load's.
    let mut records = mixed_dataset();
    records.annotations[2].segmentation = Some(Segmentation::UncompressedRle {
        size: [4, 5],
        counts: vec![30, 2],
    });
    records.annotations[3].segmentation = Some(Segmentation::UncompressedRle {
        size: [4, 5],
        counts: vec![21],
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gt.json");
    std::fs::write(&path, serde_json::to_string(&records).unwrap()).unwrap();
    let loaded = data::Dataset::load(&path).unwrap();
    let ours: Vec<&String> = loaded
        .load_warnings()
        .iter()
        .filter(|w| w.contains("could not be read"))
        .collect();
    assert_eq!(ours.len(), 1, "one warning for both masks");
    assert!(ours[0].starts_with("2 segmentation(s) "), "{ours:?}");
    assert!(ours[0].contains("first: annotation 2 (id 103"), "{ours:?}");
    // The warning counts the rows the dataset holds: a filter that drops one
    // of the two is told about the other, and about none once both are gone.
    let said = |dataset: &data::Dataset| -> Vec<String> {
        let ours = dataset.load_warnings().iter();
        ours.filter(|w| w.contains("could not be read"))
            .cloned()
            .collect()
    };
    let keep: Vec<bool> = (0..loaded.annotations().len())
        .map(|row| row != 2)
        .collect();
    let one = said(&loaded.filter_rows(&keep).unwrap());
    assert_eq!(one.len(), 1);
    assert!(one[0].starts_with("1 segmentation(s) "), "{one:?}");
    assert!(one[0].contains("first: annotation 2 (id 104"), "{one:?}");
    let keep: Vec<bool> = (0..loaded.annotations().len())
        .map(|row| row != 3)
        .collect();
    let other = said(&loaded.filter_rows(&keep).unwrap());
    assert!(
        other[0].starts_with("1 segmentation(s) ") && other[0].contains("(id 103"),
        "{other:?}"
    );
    assert_ne!(
        one[0].split("): ").nth(1),
        other[0].split("): ").nth(1),
        "each row's own reason"
    );
    let keep: Vec<bool> = (0..loaded.annotations().len())
        .map(|row| row != 2 && row != 3)
        .collect();
    assert_eq!(
        said(&loaded.filter_rows(&keep).unwrap()),
        Vec::<String>::new()
    );
    assert_eq!(
        said(&loaded),
        ours.iter().map(|w| (*w).clone()).collect::<Vec<_>>()
    );

    // Each record keeps the segmentation the file gave it.
    let saved = dir.path().join("saved.json");
    loaded.save(&saved).unwrap();
    let written = read_json(&saved);
    let source = read_json(&path);
    for row in [2, 3] {
        assert_eq!(
            written["annotations"][row]["segmentation"],
            source["annotations"][row]["segmentation"]
        );
    }

    // A polygon on an image too large to address is still an error, and so
    // are two categories with one id.
    let mut huge = mixed_dataset();
    huge.images[1].height = 100_000;
    huge.images[1].width = 100_000;
    assert!(invalid(data::Dataset::from_records(huge)).contains("exceed u32::MAX"));
}

/// Ids identify a class and a name only refers to one, but parents go by
/// name, so two classes with one name are worth a word at load.
#[test]
fn classes_that_share_a_name_warn_once_at_load() {
    let mut records = mixed_dataset();
    records.categories.push(class(7, "kite"));
    records.categories.push(class(8, "person"));
    records.categories.push(class(9, "kite"));
    let coco = COCO::from_dataset(records.clone());
    let dataset = data::Dataset::from_records(records.clone()).unwrap();
    let warnings = dataset.load_warnings();
    assert_eq!(
        warnings.len(),
        coco.load_warnings().len() + 1,
        "{warnings:?}"
    );
    let ours: Vec<&String> = warnings
        .iter()
        .filter(|w| !coco.load_warnings().contains(w))
        .collect();
    assert_eq!(
        ours[0].as_str(),
        "2 class name(s) are shared by more than one class: 'person' (ids 1, 8), \
         'kite' (ids 3, 7, 9). Ids identify a class, so labels and filters by id are \
         unaffected; a parent or a filter given by name means every class with that name."
    );
    // The evaluator's dataset is the one the records give, warnings included.
    assert_eq!(dataset.to_coco().load_warnings(), coco.load_warnings());
    assert_eq!(as_json(&dataset.to_coco().dataset), as_json(&coco.dataset));
    assert_eq!(as_json(&dataset.to_records()), as_json(&records));
    // It follows the class list through an operation and the serialized form.
    let rest = dataset.filter(&ObjectFilter::new().image_ids([10]));
    assert!(rest.load_warnings().contains(ours[0]));
    let text = serde_json::to_string(&dataset).unwrap();
    let back: data::Dataset = serde_json::from_str(&text).unwrap();
    assert_eq!(back.load_warnings(), warnings);

    // Unnamed categories are not namesakes: each shows its own `cat_<id>`.
    let mut unnamed = mixed_dataset();
    unnamed.categories.push(class(5, ""));
    let dataset = data::Dataset::from_records(unnamed.clone()).unwrap();
    assert_eq!(
        dataset.load_warnings(),
        COCO::from_dataset(unnamed).load_warnings()
    );

    // A pathological file gets a short message that says how much it left out.
    let mut many = mixed_dataset();
    many.categories = (0..40)
        .map(|id| class(id, &format!("n{}", id % 10)))
        .collect();
    many.categories
        .extend((100..120).map(|id| class(id, "crowded")));
    let dataset = data::Dataset::from_records(many).unwrap();
    let ours: Vec<&String> = dataset
        .load_warnings()
        .iter()
        .filter(|w| w.contains("shared by more than one class"))
        .collect();
    assert_eq!(ours.len(), 1);
    assert!(ours[0].starts_with("11 class name(s) "), "{ours:?}");
    assert!(ours[0].contains("'n0' (ids 0, 10, 20, 30)"), "{ours:?}");
    assert!(ours[0].contains("and 6 more name(s)"), "{ours:?}");
    assert!(!ours[0].contains("'n5'"), "{ours:?}");
    assert!(ours[0].len() < 600, "{ours:?}");

    // Through a file.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gt.json");
    std::fs::write(&path, serde_json::to_string(&records).unwrap()).unwrap();
    let loaded = data::Dataset::load(&path).unwrap();
    assert_eq!(loaded.load_warnings(), warnings);
}

/// `load` reads what `COCO::new` reads and warns of what it warns of, and
/// `to_coco` hands an evaluator the same indexed dataset.
#[test]
fn load_and_save_are_the_coco_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gt.json");
    let mut records = mixed_dataset();
    // A repeated annotation id, beside the unnamed category.
    records.annotations[7].id = 101;
    let text = serde_json::to_string(&records).unwrap();
    // And a non-finite token for the reader to rewrite.
    let text = text.replacen("450.5", "NaN", 1);
    assert!(text.contains("NaN"));
    std::fs::write(&path, text).unwrap();

    let coco = COCO::new(&path).unwrap();
    let dataset = data::Dataset::load(&path).unwrap();
    assert_eq!(coco.load_warnings().len(), 3, "{:?}", coco.load_warnings());
    assert_eq!(dataset.load_warnings(), coco.load_warnings());
    assert_eq!(dataset.to_coco().load_warnings(), coco.load_warnings());
    assert_eq!(as_json(&dataset.to_coco().dataset), as_json(&coco.dataset));

    // Narrowed past the repeated id, the warning about it goes.
    let rest = dataset.filter(&ObjectFilter::new().image_ids([10]));
    assert_eq!(rest.load_warnings().len(), 2, "{:?}", rest.load_warnings());
    assert_eq!(rest.to_coco().load_warnings(), rest.load_warnings());

    let saved = dir.path().join("saved.json");
    dataset.save(&saved).unwrap();
    let again = data::Dataset::load(&saved).unwrap();
    assert_eq!(as_json(&again.to_records()), as_json(&dataset.to_records()));
    assert_eq!(
        again.load_warnings().len(),
        2,
        "the NaN was written as null"
    );

    let clean = data::Dataset::from_records(mixed_dataset()).unwrap();
    assert_eq!(
        clean.load_warnings(),
        COCO::from_dataset(mixed_dataset()).load_warnings()
    );

    let missing = dir.path().join("absent.json");
    let error = data::Dataset::load(&missing).unwrap_err();
    assert!(matches!(error, Error::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound));
    assert_eq!(
        error.to_string(),
        COCO::new(&missing).map(|_| ()).unwrap_err().to_string()
    );
    let unwritable = dir.path().join("no/such/dir/out.json");
    assert!(matches!(dataset.save(&unwritable), Err(Error::Io(_))));
}

#[test]
fn a_dataset_serializes_through_its_records() {
    let dataset = data::Dataset::from_records(mixed_dataset()).unwrap();
    let dataset = dataset
        .with_classes(dataset.classes().with_parents([("living", "thing")]))
        .unwrap();
    let text = serde_json::to_string(&dataset).unwrap();
    let back: data::Dataset = serde_json::from_str(&text).unwrap();
    assert_eq!(as_json(&back.to_records()), as_json(&mixed_dataset()));
    assert_eq!(back.classes(), dataset.classes(), "parents included");
    assert_eq!(back.load_warnings(), dataset.load_warnings());
    assert_eq!(back.rows_of(1), dataset.rows_of(1));
    assert_eq!(
        back.annotations().masks().unwrap().size(0),
        Some((40, 50)),
        "a polygon's canvas"
    );
}

// Parity: the datasets `tests/integration/detection_eval.rs` evaluates, fed as records
// and through the new types.

/// Ground truth with what changes matching: crowd regions, objects in every
/// area range, an image with no annotations, two categories with none, and
/// LVIS frequencies and image lists, so the same data serves both protocols.
fn ground_truth(seed: u64) -> Dataset {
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
    Dataset {
        images,
        annotations,
        categories,
        ..Default::default()
    }
}

/// Box detections: mostly jittered ground-truth boxes, some noise, scores
/// from a few values so ties are common, and a few on an image the ground
/// truth lacks.
fn detections(gt: &Dataset, seed: u64, n: usize) -> Vec<Annotation> {
    let mut rng = StdRng::seed_from_u64(seed);
    let anns = &gt.annotations;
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

/// The report and the update's warnings, fed as records: a `COCO` and a
/// `Predictions` read from the same records.
fn old_way(
    gt: &Dataset,
    dets: &[Annotation],
    iou_type: IouType,
    mode: EvalMode,
) -> (EvalReport, Vec<String>) {
    let mut ev = DetectionEval::new(mode.default_params(iou_type), mode, None).unwrap();
    let warnings = ev
        .update(
            &Arc::new(COCO::from_dataset(gt.clone())),
            &Predictions::from_records(dets.to_vec()).unwrap(),
        )
        .unwrap();
    (ev.compute().unwrap(), warnings)
}

/// The same, through `data::Dataset` and `data::Predictions`.
fn new_way(
    gt: &Dataset,
    dets: &[Annotation],
    iou_type: IouType,
    mode: EvalMode,
) -> (EvalReport, Vec<String>) {
    let dataset = data::Dataset::from_records(gt.clone()).unwrap();
    let pred = data::Predictions::from_records(dets.to_vec(), |id| {
        let image = dataset.get(id)?;
        Some((image.height()?, image.width()?))
    })
    .unwrap();
    let mut ev = DetectionEval::new(mode.default_params(iou_type), mode, None).unwrap();
    let warnings = ev
        .update(&Arc::new(dataset.to_coco()), &pred.to_engine().unwrap())
        .unwrap();
    (ev.compute().unwrap(), warnings)
}

fn assert_same(got: &(EvalReport, Vec<String>), want: &(EvalReport, Vec<String>), what: &str) {
    assert_eq!(as_json(&got.0), as_json(&want.0), "{what}");
    assert_eq!(got.1, want.1, "{what}");
}

#[test]
fn box_reports_are_bit_identical_through_the_new_types() {
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        for seed in 0..3 {
            let gt = ground_truth(seed);
            let dets = detections(&gt, seed + 100, 900);
            let want = old_way(&gt, &dets, IouType::Bbox, mode);
            assert!(want.0.metrics["AP"].unwrap() > 0.05);
            assert!(!want.1.is_empty(), "image 999 warns");
            let what = format!("{mode:?}, seed {seed}");
            // Boxes and scores alone: the column path.
            assert_same(&new_way(&gt, &dets, IouType::Bbox, mode), &want, &what);

            // With one more field on a row, the records path.
            let mut tagged = dets.clone();
            tagged[0].extra = extra(&[("tag", json!(1))]);
            let want = old_way(&gt, &tagged, IouType::Bbox, mode);
            assert_same(&new_way(&gt, &tagged, IouType::Bbox, mode), &want, &what);
        }
    }
}

/// Polygon ground truth and RLE detections, the segm kinds `load_res` and
/// the area fill each treat their own way.
#[test]
fn mask_reports_are_bit_identical_through_the_new_types() {
    let mut rng = StdRng::seed_from_u64(11);
    let (h, w) = (48u32, 64u32);
    let rect = |rng: &mut StdRng| {
        let (x, y) = (rng.random_range(0..40u32), rng.random_range(0..30u32));
        let (bw, bh) = (rng.random_range(3..24u32), rng.random_range(3..18u32));
        (x, y, bw, bh)
    };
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
    let mut annotations = Vec::new();
    let mut dets = Vec::new();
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
                iscrowd: rng.random_bool(0.1),
                ..Default::default()
            });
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
    let gt = Dataset {
        images: (1..=6)
            .map(|id| Image {
                id,
                height: h,
                width: w,
                ..Default::default()
            })
            .collect(),
        annotations,
        categories: vec![
            Category {
                id: 1,
                name: "c1".into(),
                frequency: Some("f".into()),
                ..Default::default()
            },
            Category {
                id: 2,
                name: "c2".into(),
                frequency: Some("c".into()),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        let want = old_way(&gt, &dets, IouType::Segm, mode);
        assert!(want.0.metrics["AP"].unwrap() > 0.2, "{:?}", want.0.metrics);
        assert_same(
            &new_way(&gt, &dets, IouType::Segm, mode),
            &want,
            &format!("{mode:?}"),
        );
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A dataset file written by hand: of each record kind, one with every
/// optional field and one with none, and the keys whose value is also what a
/// missing key means (an empty list, an empty name, a zero size). What `save`
/// must write back, key for key. Compared with this text, never with what
/// the crate's own serializer writes.
const DATASET_SOURCE: &str = r#"{
  "info": {"description": "by hand", "year": 2024},
  "licenses": [{"id": 3, "name": "CC"}, {"id": 4, "name": "MIT", "url": "http://mit"}],
  "images": [
    {"id": 10, "file_name": "a.jpg", "height": 4, "width": 5, "license": 3,
     "coco_url": "http://coco/a", "flickr_url": "http://flickr/a", "date_captured": "2013-11-14",
     "neg_category_ids": [3], "not_exhaustive_category_ids": [], "camera": "left"},
    {"id": 20, "file_name": "", "height": 0, "width": 7, "neg_category_ids": []},
    {"id": 30}
  ],
  "categories": [
    {"id": 1, "name": "person", "supercategory": "person", "keypoints": ["nose", "tail"],
     "skeleton": [[1, 2]], "frequency": "f", "isthing": true, "color": [220, 20, 60]},
    {"id": 2, "name": "cat"},
    {"id": 3}
  ],
  "annotations": [
    {"id": 101, "image_id": 10, "category_id": 1, "bbox": [1.0, 1.0, 2.0, 2.0], "area": 4.0,
     "iscrowd": 0, "segmentation": [[1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0]],
     "keypoints": [1.0, 1.0, 2.0, 0.0, 0.0, 0.0], "num_keypoints": 1,
     "obb": [2.0, 2.0, 2.0, 2.0, 0.5], "is_group_of": true, "score": 0.75, "track": {"id": 7}},
    {"id": 102, "image_id": 10, "category_id": 2, "iscrowd": 1,
     "segmentation": {"size": [4, 5], "counts": [3, 6, 11]}},
    {"id": 103, "image_id": 20, "category_id": 2, "iscrowd": 0}
  ]
}"#;

#[test]
fn a_saved_dataset_is_its_source() {
    let dir = tempfile::tempdir().unwrap();
    let (path, saved) = (
        dir.path().join("source.json"),
        dir.path().join("saved.json"),
    );
    let source: Value = serde_json::from_str(DATASET_SOURCE).unwrap();
    std::fs::write(&path, DATASET_SOURCE).unwrap();
    let loaded = data::Dataset::load(&path).unwrap();
    loaded.save(&saved).unwrap();
    assert_eq!(read_json(&saved), source);
    let text = std::fs::read_to_string(&saved).unwrap();
    assert!(!text.contains("null"), "{text}");
    assert!(!text.contains("\"iscrowd\":false"), "{text}");
    // Saved again from what was saved, and through the serialized form.
    data::Dataset::load(&saved).unwrap().save(&path).unwrap();
    assert_eq!(read_json(&path), source);
    let restored: data::Dataset =
        serde_json::from_str(&serde_json::to_string(&loaded).unwrap()).unwrap();
    restored.save(&saved).unwrap();
    assert_eq!(read_json(&saved), source);
    // A part of it is written the same way.
    loaded.select_images(&[1, 2]).unwrap().save(&saved).unwrap();
    let part = read_json(&saved);
    assert_eq!(
        part["images"],
        json!([source["images"][1], source["images"][2]])
    );
    assert_eq!(part["annotations"], json!([source["annotations"][2]]));
    assert_eq!(part["categories"], source["categories"]);

    // Built in code, with no record of which keys were given: a field that
    // holds something is written, and one that holds nothing is not.
    let built = data::Dataset::from_records(Dataset {
        images: vec![
            Image {
                id: 1,
                height: 4,
                ..Default::default()
            },
            Image {
                id: 2,
                file_name: "b.jpg".into(),
                neg_category_ids: vec![1],
                ..Default::default()
            },
        ],
        categories: vec![class(1, "one")],
        annotations: vec![boxed(5, 1, 1, [0.0, 0.0, 1.0, 1.0])],
        ..Default::default()
    })
    .unwrap();
    built.save(&saved).unwrap();
    let written = read_json(&saved);
    assert_eq!(
        written["images"],
        json!([{"id": 1, "height": 4}, {"id": 2, "file_name": "b.jpg", "neg_category_ids": [1]}])
    );
    assert_eq!(written["categories"], json!([{"id": 1, "name": "one"}]));
    let keys: Vec<&String> = written.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        ["annotations", "categories", "images"],
        "no info, no licenses"
    );
    let record = written["annotations"][0].as_object().unwrap();
    assert_eq!(record["iscrowd"], json!(0));
    assert!(record.values().all(|v| !v.is_null()), "{record:?}");
}

#[test]
fn save_refuses_a_number_json_cannot_hold() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("saved.json");
    for bad in [f64::NAN, f64::INFINITY] {
        let mut records = mixed_dataset();
        records.annotations[1].area = Some(bad);
        let dataset = data::Dataset::from_records(records).unwrap();
        let message = invalid(dataset.save(&path));
        assert!(
            message.starts_with("row 1 holds ")
                && message.contains("in areas, which JSON cannot write"),
            "{message}"
        );
        assert_eq!(
            serde_json::to_string(&dataset).unwrap_err().to_string(),
            message
        );
        assert!(!path.exists(), "nothing is written");
    }
}

/// Python's `==` between two parsed JSON values: numbers by value, so `100`
/// is `100.0` and `1` is `true`, and objects by their keys.
fn same_json(a: &Value, b: &Value) -> bool {
    let number = |v: &Value| match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        _ => None,
    };
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| same_json(v, w)))
        }
        _ => match (number(a), number(b)) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        },
    }
}

/// The first place two JSON values differ, for the failure message.
fn first_difference(a: &Value, b: &Value, at: String) -> Option<String> {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => (x.iter().zip(y).enumerate())
            .find_map(|(i, (x, y))| first_difference(x, y, format!("{at}[{i}]"))),
        (Value::Object(x), Value::Object(y)) => {
            let keys = |m: &serde_json::Map<String, Value>| m.keys().cloned().collect::<Vec<_>>();
            if keys(x) != keys(y) {
                return Some(format!("{at}: keys {:?} and {:?}", keys(x), keys(y)));
            }
            x.iter()
                .find_map(|(k, v)| first_difference(v, &y[k], format!("{at}.{k}")))
        }
        _ => (!same_json(a, b)).then(|| format!("{at}: {a} and {b}")),
    }
}

/// What of a source dataset object the model holds, and so writes back.
/// Each line is a thing the saved file may differ in, and there are no
/// others: a key outside the five of a COCO file is not kept (the
/// adversarial fixtures keep their `detections` there), and `licenses` that
/// is an empty list is the same as no `licenses`.
fn held(source: &Value) -> Value {
    let mut held = source.clone();
    let map = held.as_object_mut().unwrap();
    map.retain(|key, _| {
        ["info", "licenses", "images", "annotations", "categories"].contains(&key.as_str())
    });
    if map
        .get("licenses")
        .is_some_and(|l| l.as_array().is_some_and(Vec::is_empty))
    {
        map.remove("licenses");
    }
    held
}

/// Every COCO-shaped JSON file in the repository's test trees is saved as
/// the JSON it was loaded from: the same keys on every record, no `null`, no
/// invented `id` or list, `iscrowd` as the file spelt it.
#[test]
fn every_fixture_file_is_saved_as_its_source() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    json_files(&manifest.join("tests/fixtures"), &mut files);
    json_files(&manifest.join("../../tests"), &mut files);
    files.sort();
    let dir = tempfile::tempdir().unwrap();
    let (given, saved) = (dir.path().join("given.json"), dir.path().join("saved.json"));
    let (mut datasets, mut results) = (0, 0);
    let mut check_results = |source: &Value, file: &Path| {
        std::fs::write(&given, source.to_string()).unwrap();
        data::Predictions::load(&given)
            .unwrap()
            .save(&saved)
            .unwrap();
        let diff = first_difference(&read_json(&saved), source, String::new());
        assert_eq!(diff, None, "{}", file.display());
        results += 1;
    };
    for file in &files {
        let Ok(source) = serde_json::from_str::<Value>(&std::fs::read_to_string(file).unwrap())
        else {
            continue;
        };
        let is_result = |v: &Value| v.get("image_id").is_some() && v.get("category_id").is_some();
        let listed = |v: &Value| {
            v.as_array()
                .is_some_and(|a| !a.is_empty() && a.iter().all(is_result))
        };
        if listed(&source) {
            check_results(&source, file);
            continue;
        }
        let shaped = source.get("annotations").is_some_and(Value::is_array)
            && source.get("images").is_some_and(Value::is_array)
            && !source["annotations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a.get("segments_info").is_some());
        if !shaped {
            continue;
        }
        let dataset = match data::Dataset::load(file) {
            Ok(dataset) => dataset,
            Err(e) => {
                assert!(
                    e.to_string().contains("appears more than once"),
                    "{}: {e}",
                    file.display()
                );
                continue;
            }
        };
        dataset.save(&saved).unwrap();
        let diff = first_difference(&read_json(&saved), &held(&source), String::new());
        assert_eq!(diff, None, "{}", file.display());
        datasets += 1;
        if let Some(detections) = source.get("detections").filter(|d| listed(d)) {
            check_results(detections, file);
        }
    }
    assert!(
        datasets >= 20 && results >= 15,
        "{datasets} datasets, {results} results lists"
    );
}

// The verbs `COCO` has, held to `COCO`'s results on the same records, and
// `map_labels`.

/// `ground_truth`, with images that lack a size and say so differently:
/// every third image has no `height`, and every sixth of those was read
/// with the key.
fn keyed_ground_truth(seed: u64) -> (Dataset, Vec<data::ImageKeys>) {
    let mut records = ground_truth(seed);
    let mut given = Vec::new();
    for (at, image) in records.images.iter_mut().enumerate() {
        if at % 3 == 0 {
            image.height = 0;
        }
        given.push(data::ImageKeys::default().with(data::ImageKeys::HEIGHT, at % 6 == 0));
    }
    (records, given)
}

/// The dataset as `COCO` holds its records, which is what a released verb
/// returns.
fn held_by_coco(dataset: &data::Dataset) -> Value {
    as_json(&dataset.to_coco().dataset)
}

fn of_coco(records: Dataset) -> Value {
    as_json(&COCO::from_dataset(records).dataset)
}

/// A dataset a verb returned still writes, loads, and serializes as itself,
/// and each image has the keys it had in `source`.
fn assert_whole(dataset: &data::Dataset, source: &[&data::Dataset], what: &str) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.json");
    dataset.save(&path).unwrap();
    let loaded = data::Dataset::load(&path).unwrap();
    assert_eq!(
        as_json(&loaded.to_records()),
        as_json(&dataset.to_records()),
        "{what}: save and load"
    );
    let back: data::Dataset =
        serde_json::from_str(&serde_json::to_string(dataset).unwrap()).unwrap();
    assert_eq!(
        as_json(&back.to_records()),
        as_json(&dataset.to_records()),
        "{what}: serde"
    );
    assert_eq!(back.classes(), dataset.classes(), "{what}: serde classes");
    assert_eq!(
        back.given_keys(),
        dataset.given_keys(),
        "{what}: serde keys"
    );
    if let [source] = source {
        for image in dataset.images() {
            let was = source.get(image.id()).unwrap();
            assert_eq!(
                image.written(),
                was.written(),
                "{what}: image {}",
                image.id()
            );
        }
        assert_eq!(dataset.classes(), source.classes(), "{what}: class list");
    }
}

const SEEDS: [u64; 5] = [0, 1, 7, 42, u64::MAX];

#[test]
fn split_deals_the_images_as_coco_does() {
    let fractions = [
        (0.2, None),
        (0.0, None),
        (1.0, None),
        (0.29, None),
        (0.33, Some(0.33)),
        (0.5, Some(0.5)),
        (0.125, Some(0.0)),
        (0.0, Some(1.0)),
    ];
    let (keyed, given) = keyed_ground_truth(4);
    let mut some_part_has_images = false;
    for (records, given) in [
        (
            mixed_dataset(),
            vec![data::ImageKeys::default(); mixed_dataset().images.len()],
        ),
        (keyed, given),
        (Dataset::default(), Vec::new()),
    ] {
        let coco = COCO::from_dataset(records.clone());
        let dataset = data::Dataset::from_keyed_records(records, &given).unwrap();
        for seed in SEEDS {
            for (val, test) in fractions {
                let what = format!("seed {seed}, val {val}, test {test:?}");
                let want = coco.split(val, test, seed).unwrap();
                let got = dataset.split(val, test, seed).unwrap();
                assert_eq!(held_by_coco(&got.0), of_coco(want.0), "train, {what}");
                assert_eq!(held_by_coco(&got.1), of_coco(want.1), "val, {what}");
                assert_eq!(got.2.is_some(), test.is_some(), "{what}");
                assert_eq!(
                    got.2.as_ref().map(held_by_coco),
                    want.2.map(of_coco),
                    "test, {what}"
                );
                let total =
                    got.0.len() + got.1.len() + got.2.as_ref().map_or(0, data::Dataset::len);
                assert_eq!(total, dataset.len(), "{what}");
                some_part_has_images |= !got.1.is_empty() && !got.0.is_empty();
                if seed == 7 {
                    for part in [Some(&got.0), Some(&got.1), got.2.as_ref()]
                        .into_iter()
                        .flatten()
                    {
                        assert_whole(part, &[&dataset], &what);
                    }
                }
            }
        }
        for (val, test) in [
            (-0.1, None),
            (1.5, None),
            (f64::NAN, None),
            (0.5, Some(-0.5)),
            (0.5, Some(f64::NAN)),
            (0.9, Some(0.9)),
        ] {
            assert_eq!(
                invalid(dataset.split(val, test, 1)),
                invalid(coco.split(val, test, 1)),
                "val {val}, test {test:?}"
            );
        }
    }
    assert!(some_part_has_images);
}

#[test]
fn sample_picks_the_images_coco_does() {
    let picks = [
        (Some(0), None),
        (Some(3), None),
        (Some(1000), None),
        (None, Some(0.0)),
        (None, Some(0.29)),
        (None, Some(0.5)),
        (None, Some(1.0)),
    ];
    let (keyed, given) = keyed_ground_truth(5);
    for (records, given) in [
        (
            mixed_dataset(),
            vec![data::ImageKeys::default(); mixed_dataset().images.len()],
        ),
        (keyed, given),
    ] {
        let coco = COCO::from_dataset(records.clone());
        let dataset = data::Dataset::from_keyed_records(records, &given).unwrap();
        // One of the two, where `COCO::sample` takes both or neither.
        for (n, frac) in [(None, None), (Some(3), Some(0.9))] {
            let refused = dataset.sample(n, frac, 7).unwrap_err();
            assert!(matches!(refused, Error::InvalidInput(_)), "{refused}");
        }
        for seed in SEEDS {
            for (n, frac) in picks {
                let what = format!("seed {seed}, n {n:?}, frac {frac:?}");
                let got = dataset.sample(n, frac, seed).unwrap();
                let want = coco.sample(n, frac, seed).unwrap();
                assert_eq!(held_by_coco(&got), of_coco(want), "{what}");
                if seed == 7 {
                    assert_whole(&got, &[&dataset], &what);
                }
            }
        }
        assert_eq!(
            dataset.sample(Some(3), None, 1).unwrap().len(),
            3.min(dataset.len())
        );
        for frac in [-0.1, 1.5, f64::NAN] {
            assert_eq!(
                invalid(dataset.sample(None, Some(frac), 1)),
                invalid(coco.sample(None, Some(frac), 1)),
                "frac {frac}"
            );
        }
    }
}

/// The records with every image id, and the image id of every annotation,
/// raised by `by`.
fn with_images_from(mut records: Dataset, by: u64) -> Dataset {
    for image in &mut records.images {
        image.id += by;
    }
    for ann in &mut records.annotations {
        ann.image_id += by;
    }
    records
}

#[test]
fn merge_joins_datasets_by_the_rules_of_coco() {
    let (first, first_keys) = keyed_ground_truth(1);
    let (mut second, second_keys) = keyed_ground_truth(2);
    // The same classes under other ids and in another order, which a merge
    // matches by name.
    second.categories.reverse();
    for category in &mut second.categories {
        category.id += 10;
    }
    for ann in &mut second.annotations {
        ann.category_id += 10;
    }
    // `COCO::merge` offsets the ids of images 1 to 40 the same way.
    let apart = with_images_from(second.clone(), 40);
    let third = ground_truth(3);
    let third_apart = with_images_from(third.clone(), 80);
    let a = data::Dataset::from_keyed_records(first.clone(), &first_keys).unwrap();
    let a = a
        .with_classes(a.classes().with_parents([("c1", "thing")]))
        .unwrap();
    let b = data::Dataset::from_keyed_records(apart, &second_keys).unwrap();
    let c = data::Dataset::from_records(third_apart).unwrap();

    let merged = data::Dataset::merge(&[&a, &b, &c]).unwrap();
    let want = COCO::merge(&[&first, &second, &third]).unwrap();
    assert_eq!(merged.len(), 120);
    assert_eq!(held_by_coco(&merged), of_coco(want));
    assert_eq!(
        merged.classes(),
        a.classes(),
        "the first class list, parents included"
    );
    let keys: Vec<_> = [&a, &b, &c].iter().flat_map(|d| d.given_keys()).collect();
    assert_eq!(merged.given_keys(), keys);
    assert_whole(&merged, &[], "merged");

    let one = data::Dataset::merge(&[&a]).unwrap();
    assert_eq!(held_by_coco(&one), of_coco(COCO::merge(&[&first]).unwrap()));
    let none = data::Dataset::merge(&[]).unwrap();
    assert_eq!(held_by_coco(&none), of_coco(COCO::merge(&[]).unwrap()));
    assert!(none.is_empty() && none.classes().is_empty());

    let mixed = mixed_dataset();
    let d = data::Dataset::from_records(mixed.clone()).unwrap();
    // Image 30 has the largest id.
    let e = data::Dataset::from_records(with_images_from(mixed.clone(), 30)).unwrap();
    assert_eq!(
        held_by_coco(&data::Dataset::merge(&[&d, &e]).unwrap()),
        of_coco(COCO::merge(&[&mixed, &mixed]).unwrap()),
        "an unnamed category matches itself"
    );

    // Another number of classes, and the same number with another name.
    let mut fewer = third.clone();
    fewer.categories.pop();
    let mut renamed = third.clone();
    renamed.categories[0].name = "other".into();
    let mut regrouped = third.clone();
    regrouped.categories[0].supercategory = Some("group".into());
    for other in [fewer, renamed, regrouped] {
        let o = data::Dataset::from_records(other.clone()).unwrap();
        assert_eq!(
            invalid(data::Dataset::merge(&[&a, &o])),
            invalid(COCO::merge(&[&first, &other]))
        );
    }
}

/// A prediction names its image by id, so a merge that changed one would
/// leave the predictions of that dataset on another image, or on none.
#[test]
fn merge_keeps_image_ids_and_refuses_shared_ones() {
    let records = ground_truth(4);
    let whole = data::Dataset::from_records(records.clone()).unwrap();
    let ids = |d: &data::Dataset| -> Vec<u64> { d.images().iter().map(data::Image::id).collect() };
    let ann_ids = |d: &data::Dataset| -> Vec<u64> {
        d.to_records().annotations.iter().map(|a| a.id).collect()
    };

    // The parts of a split share no id, so all of them are kept.
    let (train, val, _) = whole.split(0.3, None, 1).unwrap();
    let joined = data::Dataset::merge(&[&val, &train]).unwrap();
    assert_eq!(ids(&joined), [ids(&val), ids(&train)].concat());
    assert_eq!(ann_ids(&joined), [ann_ids(&val), ann_ids(&train)].concat());

    // Files number their annotations from 1 each. Those ids are offset, and
    // the annotations stay on their images, up to the largest id there is.
    let far = with_images_from(records.clone(), u64::MAX - 40);
    let other = data::Dataset::from_records(far.clone()).unwrap();
    for (pair, want) in [
        ([&other, &whole], [&far, &records]),
        ([&whole, &other], [&records, &far]),
    ] {
        let joined = data::Dataset::merge(&pair).unwrap().to_records();
        let n = want[0].annotations.len() as u64;
        assert!(joined.annotations.iter().map(|a| a.id).eq(1..=2 * n));
        let images = want.iter().flat_map(|d| &d.annotations);
        assert!(
            joined
                .annotations
                .iter()
                .map(|a| a.image_id)
                .eq(images.map(|a| a.image_id))
        );
    }

    let two_shared = whole.filter(&data::ObjectFilter::new().image_ids([7, 9]));
    let message = invalid(data::Dataset::merge(&[&other, &two_shared, &whole]));
    assert!(
        message.contains("datasets 1 and 2 both have an image with id 7 ")
            && message.contains("in more than one dataset: 2)"),
        "{message}"
    );
    assert!(invalid(data::Dataset::merge(&[&whole, &whole])).contains("dataset: 40)"));

    let mut last = records;
    last.annotations[0].id = u64::MAX;
    let last = data::Dataset::from_records(with_images_from(last, 40)).unwrap();
    assert!(invalid(data::Dataset::merge(&[&last, &whole])).contains("overflows u64"));
}

/// A health report as JSON, with each finding's ids in ascending order:
/// `COCO::healthcheck` lists some of them in a hash map's order, which
/// differs from one call to the next.
fn health(report: &hotcoco::quality::HealthReport) -> Value {
    let mut value = as_json(report);
    for list in ["errors", "warnings"] {
        for finding in value[list].as_array_mut().unwrap() {
            let ids = finding["affected_ids"].as_array_mut().unwrap();
            ids.sort_by_key(Value::as_u64);
        }
    }
    value
}

#[test]
fn stats_and_healthcheck_are_cocos() {
    let mut broken = ground_truth(6);
    broken.annotations[0].image_id = 999;
    broken.annotations[1].bbox = Some([0.0, 0.0, -4.0, 2.0]);
    broken.annotations[2].id = broken.annotations[3].id;
    broken.images[4].width = 0;
    for records in [mixed_dataset(), ground_truth(6), broken, Dataset::default()] {
        let coco = COCO::from_dataset(records.clone());
        let dataset = data::Dataset::from_records(records).unwrap();
        assert_eq!(
            format!("{:?}", dataset.stats()),
            format!("{:?}", coco.stats())
        );
        assert_eq!(health(&dataset.healthcheck()), health(&coco.healthcheck()));
    }
    let report = data::Dataset::from_records(mixed_dataset())
        .unwrap()
        .healthcheck();
    assert!(as_json(&report)["summary"]["num_images"].as_u64().unwrap() > 0);
}

/// Three named classes and one with no name, each with an object, and an
/// object whose label is no class.
fn labeled() -> Dataset {
    let mut categories = vec![class(1, "person"), class(2, "cat"), class(3, "dog")];
    categories[1].supercategory = Some("animal".into());
    categories[2].supercategory = Some("animal".into());
    categories.push(class(4, ""));
    Dataset {
        images: vec![
            Image {
                id: 1,
                height: 100,
                width: 100,
                neg_category_ids: vec![1, 2],
                not_exhaustive_category_ids: vec![3],
                ..Default::default()
            },
            Image {
                id: 2,
                height: 100,
                width: 100,
                neg_category_ids: vec![2, 3],
                ..Default::default()
            },
        ],
        annotations: vec![
            boxed(1, 1, 1, [0.0, 0.0, 10.0, 10.0]),
            boxed(2, 1, 2, [10.0, 0.0, 10.0, 10.0]),
            boxed(3, 2, 3, [20.0, 0.0, 10.0, 10.0]),
            boxed(4, 2, 4, [30.0, 0.0, 10.0, 10.0]),
            boxed(5, 2, 1, [40.0, 0.0, 10.0, 10.0]),
            boxed(6, 2, 77, [50.0, 0.0, 10.0, 10.0]),
        ],
        categories,
        ..Default::default()
    }
}

/// `(label, name)` of each class, in order.
fn class_list(dataset: &data::Dataset) -> Vec<(u64, String)> {
    dataset
        .classes()
        .iter()
        .map(|c| (c.id(), c.name().to_string()))
        .collect()
}

fn named(list: &[(u64, &str)]) -> Vec<(u64, String)> {
    list.iter()
        .map(|(id, name)| (*id, (*name).to_string()))
        .collect()
}

#[test]
fn map_labels_moves_objects_and_their_classes() {
    let dataset = data::Dataset::from_records(labeled()).unwrap();
    let before = as_json(&dataset.to_records());
    let all = named(&[(1, "person"), (2, "cat"), (3, "dog"), (4, "cat_4")]);
    assert_eq!(class_list(&dataset), all);
    let labels = |d: &data::Dataset| d.annotations().labels().to_vec();
    let ids = |d: &data::Dataset| d.annotations().ids().unwrap().to_vec();

    // Nothing listed, and a label mapped to itself: nothing moves.
    for map in [vec![], vec![(2, Some(2))]] {
        let same = dataset.map_labels(&map).unwrap();
        assert_eq!(as_json(&same.to_records()), before);
    }

    // Onto a class that stays: the objects join it and the class is gone.
    let joined = dataset.map_labels(&[(3, Some(2))]).unwrap();
    assert_eq!(labels(&joined), [1, 2, 2, 4, 1, 77]);
    assert_eq!(
        class_list(&joined),
        named(&[(1, "person"), (2, "cat"), (4, "cat_4")])
    );
    assert_eq!(joined.len(), 2, "every image is kept");

    // To a label that is no class: the class is renumbered, in place.
    let moved = dataset.map_labels(&[(2, Some(9))]).unwrap();
    assert_eq!(labels(&moved), [1, 9, 3, 4, 1, 77]);
    assert_eq!(
        class_list(&moved),
        named(&[(1, "person"), (9, "cat"), (3, "dog"), (4, "cat_4")])
    );
    assert_eq!(
        moved.classes().get(9).unwrap().supercategory(),
        Some("animal")
    );
    assert_eq!(moved.classes().parents(9).unwrap(), ["animal"]);

    // Dropped: the objects and the class.
    let dropped = dataset.map_labels(&[(1, None)]).unwrap();
    assert_eq!(labels(&dropped), [2, 3, 4, 77]);
    assert_eq!(ids(&dropped), [2, 3, 4, 6]);
    assert_eq!(
        class_list(&dropped),
        named(&[(2, "cat"), (3, "dog"), (4, "cat_4")])
    );
    assert_eq!(dropped.rows_of(0), [0], "the index is rebuilt");
    assert_eq!(dropped.rows_of(1), [1, 2, 3]);

    // Two onto one new label: the first in list order is the class kept.
    let pets = dataset.map_labels(&[(3, Some(8)), (2, Some(8))]).unwrap();
    assert_eq!(labels(&pets), [1, 8, 8, 4, 1, 77]);
    assert_eq!(
        class_list(&pets),
        named(&[(1, "person"), (8, "cat"), (4, "cat_4")])
    );
    // Two onto one that stays.
    let people = dataset.map_labels(&[(2, Some(1)), (3, Some(1))]).unwrap();
    assert_eq!(labels(&people), [1, 1, 1, 4, 1, 77]);
    assert_eq!(class_list(&people), named(&[(1, "person"), (4, "cat_4")]));

    // Every entry at once: a swap, and a shift along a chain.
    let swapped = dataset.map_labels(&[(1, Some(2)), (2, Some(1))]).unwrap();
    assert_eq!(labels(&swapped), [2, 1, 3, 4, 2, 77]);
    assert_eq!(
        class_list(&swapped),
        named(&[(2, "person"), (1, "cat"), (3, "dog"), (4, "cat_4")])
    );
    let shifted = dataset
        .map_labels(&[(1, Some(2)), (2, Some(3)), (3, Some(4)), (4, Some(5))])
        .unwrap();
    assert_eq!(labels(&shifted), [2, 3, 4, 5, 2, 77]);
    assert_eq!(
        class_list(&shifted),
        named(&[(2, "person"), (3, "cat"), (4, "dog"), (5, "cat_4")])
    );
    // Onto a class that is itself dropped: that label is free.
    let replaced = dataset.map_labels(&[(1, Some(2)), (2, None)]).unwrap();
    assert_eq!(labels(&replaced), [2, 3, 4, 2, 77]);
    assert_eq!(
        class_list(&replaced),
        named(&[(2, "person"), (3, "dog"), (4, "cat_4")])
    );

    // The later entry of a repeated `from` is used, as on `Predictions`.
    let later = dataset.map_labels(&[(1, Some(9)), (1, None)]).unwrap();
    assert_eq!(labels(&later), [2, 3, 4, 77]);

    // An unnamed class that stays is still unnamed in its record, and one
    // that moved has the name it was read under.
    let name_of = |d: &data::Dataset, id: u64| {
        let records = d.to_records();
        records
            .categories
            .iter()
            .find(|c| c.id == id)
            .unwrap()
            .name
            .clone()
    };
    assert_eq!(name_of(&moved, 4), "");
    assert_eq!(name_of(&shifted, 5), "cat_4");

    // The image lists move with the classes: a joined class is absent only
    // where every class in it was.
    let absent = |d: &data::Dataset| -> Vec<Vec<u64>> {
        d.images()
            .iter()
            .map(|i| i.absent_labels().to_vec())
            .collect()
    };
    let partial = |d: &data::Dataset| -> Vec<Vec<u64>> {
        d.images()
            .iter()
            .map(|i| i.partial_labels().to_vec())
            .collect()
    };
    assert_eq!(absent(&dataset), [vec![1, 2], vec![2, 3]]);
    assert_eq!(absent(&moved), [vec![1, 9], vec![9, 3]]);
    assert_eq!(absent(&dropped), [vec![2], vec![2, 3]]);
    assert_eq!(
        absent(&joined),
        [vec![1u64], vec![2]],
        "2 and 3 are both absent on image 2 only"
    );
    assert_eq!(absent(&pets), [vec![1u64], vec![8]]);
    assert_eq!(
        partial(&joined),
        [vec![2u64], Vec::new()],
        "partial where any was"
    );
    assert_eq!(
        partial(&dataset.map_labels(&[(3, None)]).unwrap()),
        [Vec::<u64>::new(), Vec::new()]
    );

    // A `from` that is no class, though an object has that label.
    for (map, want) in [
        (vec![(77, Some(1))], vec![77]),
        (
            vec![(1, Some(2)), (9, None), (8, Some(1)), (9, Some(1))],
            vec![9, 8],
        ),
    ] {
        match dataset.map_labels(&map) {
            Err(Error::UnknownCategoryIds(ids)) => assert_eq!(ids, want),
            other => panic!("expected UnknownCategoryIds, got {other:?}"),
        }
    }

    assert_eq!(
        as_json(&dataset.to_records()),
        before,
        "the original is unchanged"
    );
    for (mapped, what) in [
        (&joined, "joined"),
        (&moved, "moved"),
        (&dropped, "dropped"),
        (&pets, "pets"),
        (&swapped, "swapped"),
        (&shifted, "shifted"),
    ] {
        assert_whole(mapped, &[], what);
        // The objects are relabeled by the rule `Predictions` has.
        let pred = data::Predictions::from_records(labeled().annotations, |_| None).unwrap();
        let map: &[(u64, Option<u64>)] = match what {
            "joined" => &[(3, Some(2))],
            "moved" => &[(2, Some(9))],
            "dropped" => &[(1, None)],
            "pets" => &[(3, Some(8)), (2, Some(8))],
            "swapped" => &[(1, Some(2)), (2, Some(1))],
            _ => &[(1, Some(2)), (2, Some(3)), (3, Some(4)), (4, Some(5))],
        };
        assert_eq!(
            pred.map_labels(map).labels(),
            mapped.annotations().labels(),
            "{what}"
        );
    }
}

#[test]
fn a_mapped_dataset_evaluates_as_hand_mapped_records() {
    // 1 joins 2, 3 is renumbered to 9 and 5 joins it there, 4 is dropped.
    let map = [(1, Some(2)), (3, Some(9)), (4, None), (5, Some(9))];
    let by_hand = |label: u64| match label {
        1 => Some(2),
        3 | 5 => Some(9),
        4 => None,
        other => Some(other),
    };
    let relabel = |anns: &[Annotation]| -> Vec<Annotation> {
        anns.iter()
            .filter_map(|a| {
                by_hand(a.category_id).map(|category_id| Annotation {
                    category_id,
                    ..a.clone()
                })
            })
            .collect()
    };
    for mode in [EvalMode::Coco, EvalMode::Lvis] {
        for seed in 0..3 {
            let gt = ground_truth(seed);
            let dets = detections(&gt, seed + 50, 900);
            let mut want_gt = gt.clone();
            want_gt.annotations = relabel(&gt.annotations);
            want_gt.categories = gt
                .categories
                .iter()
                .filter(|c| ![1, 4, 5].contains(&c.id))
                .cloned()
                .map(|mut c| {
                    if c.id == 3 {
                        c.id = 9;
                    }
                    c
                })
                .collect();
            let want = old_way(&want_gt, &relabel(&dets), IouType::Bbox, mode);
            assert!(want.0.metrics["AP"].unwrap() > 0.05);

            let dataset = data::Dataset::from_records(gt.clone())
                .unwrap()
                .map_labels(&map)
                .unwrap();
            assert_eq!(as_json(&dataset.to_records()), as_json(&want_gt));
            let pred = data::Predictions::from_records(dets, |_| None)
                .unwrap()
                .map_labels(&map);
            let mut ev =
                DetectionEval::new(mode.default_params(IouType::Bbox), mode, None).unwrap();
            let warnings = ev
                .update(&Arc::new(dataset.to_coco()), &pred.to_engine().unwrap())
                .unwrap();
            let got = (ev.compute().unwrap(), warnings);
            assert_same(&got, &want, &format!("{mode:?}, seed {seed}"));
        }
    }
}
