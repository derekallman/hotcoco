//! The gate for `data::Annotations` and `data::Predictions`: records go in
//! and come back unchanged, every accessor reads the column it names, and
//! each operation returns the rows it says.

#![allow(clippy::unwrap_used)]

use hotcoco::data::{Annotations, Masks, ObjectColumns, ObjectFilter, Predictions};
use hotcoco::error::Error;
use hotcoco::types::{Annotation, Category, Dataset, Extra, Image, Rle, Segmentation};
use hotcoco::{BoxFormat, COCO};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

fn no_sizes(_: u64) -> Option<(u32, u32)> {
    None
}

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

/// Records that differ in which fields they carry: every optional field is
/// on some rows and off others, and the masks cover each form a file holds.
fn mixed_records() -> Vec<Annotation> {
    vec![
        Annotation {
            id: 7,
            image_id: 1,
            category_id: 3,
            bbox: Some([1.0, 2.0, 30.0, 40.0]),
            area: Some(1200.0),
            segmentation: Some(Segmentation::Polygon(vec![
                vec![1.0, 2.0, 31.0, 2.0, 31.0, 42.0],
                vec![5.5, 5.5, 9.0, 5.5, 9.0, 9.25],
            ])),
            ..Default::default()
        },
        Annotation {
            id: 8,
            image_id: 1,
            category_id: 1,
            iscrowd: true,
            // Runs that cover the 4×5 canvas exactly.
            segmentation: Some(compressed(4, 5, vec![3, 6, 11])),
            extra: extra(&[("source", json!("crowd")), ("tags", json!([1, "a"]))]),
            ..Default::default()
        },
        Annotation {
            id: 9,
            image_id: 2,
            category_id: 1,
            segmentation: Some(Segmentation::UncompressedRle {
                size: [4, 5],
                counts: vec![2, 5, 13],
            }),
            area: Some(5.0),
            ..Default::default()
        },
        Annotation {
            id: 10,
            image_id: 2,
            category_id: 2,
            // Runs that stop short of 4×5, in both spellings.
            segmentation: Some(Segmentation::UncompressedRle {
                size: [4, 5],
                counts: vec![3, 2],
            }),
            ..Default::default()
        },
        Annotation {
            id: 11,
            image_id: 2,
            category_id: 2,
            segmentation: Some(compressed(4, 5, vec![1, 4])),
            is_group_of: Some(true),
            ..Default::default()
        },
        Annotation {
            id: 12,
            image_id: 99,
            category_id: 2,
            bbox: Some([0.5, 0.5, 2.0, 2.0]),
            keypoints: Some(vec![1.0, 2.0, 2.0, 0.0, 0.0, 0.0, 5.0, 6.0, 1.0]),
            num_keypoints: Some(2),
            obb: Some(Box::new([10.0, 10.0, 4.0, 2.0, 0.5])),
            segmentation: Some(Segmentation::Rect([0.5, 0.5, 2.0, 2.0])),
            score: Some(0.25),
            extra: extra(&[("note", json!({"k": null}))]),
            ..Default::default()
        },
        Annotation {
            id: 13,
            image_id: 3,
            category_id: 5,
            ..Default::default()
        },
    ]
}

fn as_json(records: &[Annotation]) -> Value {
    serde_json::to_value(records).unwrap()
}

#[test]
fn annotation_records_round_trip_field_for_field() {
    let records = mixed_records();
    let sizes = |id: u64| (id <= 2).then_some((4, 5));
    let annotations = Annotations::from_records(records.clone(), sizes).unwrap();
    assert_eq!(as_json(&annotations.to_records()), as_json(&records));

    // Polygons are still polygons, and each RLE is the spelling it came in.
    let back = annotations.to_records();
    assert!(matches!(
        back[0].segmentation,
        Some(Segmentation::Polygon(ref p)) if p.len() == 2
    ));
    assert!(matches!(
        back[1].segmentation,
        Some(Segmentation::CompressedRle { .. })
    ));
    assert!(matches!(
        back[2].segmentation,
        Some(Segmentation::UncompressedRle { ref counts, .. }) if counts == &[2, 5, 13]
    ));
    assert!(matches!(
        back[3].segmentation,
        Some(Segmentation::UncompressedRle { ref counts, .. }) if counts == &[3, 2]
    ));
    assert!(matches!(back[5].segmentation, Some(Segmentation::Rect(_))));
    assert!(back[6].segmentation.is_none());

    // A select of every row, reversed, is the records reversed.
    let rows: Vec<usize> = (0..records.len()).rev().collect();
    let reversed: Vec<Annotation> = records.iter().rev().cloned().collect();
    assert_eq!(
        as_json(&annotations.select(&rows).unwrap().to_records()),
        as_json(&reversed)
    );
}

#[test]
fn accessors_read_the_columns() {
    let records = mixed_records();
    let sizes = |id: u64| (id <= 2).then_some((4, 5));
    let a = Annotations::from_records(records, sizes).unwrap();
    assert_eq!(a.len(), 7);
    assert!(!a.is_empty());
    assert_eq!(a.image_ids().unwrap(), [1, 1, 2, 2, 2, 99, 3]);
    assert_eq!(a.ids().unwrap(), [7, 8, 9, 10, 11, 12, 13]);
    assert_eq!(a.labels(), [3, 1, 1, 2, 2, 2, 5]);
    assert_eq!(a.crowd(), [false, true, false, false, false, false, false]);

    let boxes = a.boxes_xywh().unwrap();
    assert_eq!(boxes.len(), 7);
    assert_eq!(boxes.get(0), Some(&[1.0, 2.0, 30.0, 40.0]));
    assert_eq!(boxes.get(1), None);
    assert!(boxes.is_missing(1) && !boxes.is_missing(5) && boxes.is_missing(70));
    assert_eq!(boxes.missing().unwrap()[..2], [false, true]);
    assert_eq!(boxes.values()[5], [0.5, 0.5, 2.0, 2.0]);
    assert_eq!(a.boxes(BoxFormat::Xywh).unwrap()[0], [1.0, 2.0, 30.0, 40.0]);
    assert_eq!(a.boxes(BoxFormat::Xyxy).unwrap()[0], [1.0, 2.0, 31.0, 42.0]);
    assert_eq!(
        a.boxes(BoxFormat::Cxcywh).unwrap()[0],
        [16.0, 22.0, 30.0, 40.0]
    );

    let masks = a.masks().unwrap();
    assert_eq!(masks.len(), 7);
    assert_eq!(
        a.mask_missing().unwrap(),
        [false, false, false, false, false, false, true]
    );
    assert_eq!(
        masks.size(0),
        Some((4, 5)),
        "a polygon takes its image's size"
    );
    assert_eq!(masks.size(5), Some((0, 0)), "image 99 has no size");
    assert_eq!(masks.size(6), Some((0, 0)), "the placeholder");
    assert_eq!(masks.areas().unwrap()[2], 5);
    assert_eq!(
        masks.areas().unwrap()[3],
        2,
        "short runs pad with background"
    );

    let areas = a.areas().unwrap();
    assert_eq!(areas.get(0), Some(&1200.0));
    assert_eq!(areas.get(1), None);
    assert_eq!(a.keypoints().unwrap().get(5).unwrap().len(), 9);
    assert_eq!(a.keypoints().unwrap().get(0), None);
    assert_eq!(a.num_keypoints().unwrap().get(5), Some(&2));
    assert_eq!(a.obbs().unwrap().get(5), Some(&[10.0, 10.0, 4.0, 2.0, 0.5]));
    assert_eq!(a.group_of().unwrap().get(4), Some(&true));
    assert_eq!(a.group_of().unwrap().get(0), None);

    // Absent columns are `None`, not a column of missing rows.
    let bare = Annotations::from_records(
        vec![Annotation {
            image_id: 1,
            category_id: 1,
            ..Default::default()
        }],
        no_sizes,
    )
    .unwrap();
    assert!(bare.boxes_xywh().is_none() && bare.boxes(BoxFormat::Xyxy).is_none());
    assert!(bare.masks().is_none() && bare.mask_missing().is_none());
    assert!(bare.areas().is_none() && bare.keypoints().is_none());
    assert!(bare.num_keypoints().is_none() && bare.obbs().is_none());
    assert!(bare.group_of().is_none());
    assert_eq!(bare.ids().unwrap(), [0], "annotations always carry ids");
}

#[test]
fn select_and_filter_rows_pick_rows() {
    let records = mixed_records();
    let a = Annotations::from_records(records.clone(), no_sizes).unwrap();

    let picked = a.select(&[5, 0, 5]).unwrap();
    let want = [records[5].clone(), records[0].clone(), records[5].clone()];
    assert_eq!(as_json(&picked.to_records()), as_json(&want));
    assert!(invalid(a.select(&[0, 7])).contains("row 7 is out of range for 7 rows"));

    let keep = [true, false, false, true, false, false, true];
    let kept = a.filter_rows(&keep).unwrap();
    let want = [records[0].clone(), records[3].clone(), records[6].clone()];
    assert_eq!(as_json(&kept.to_records()), as_json(&want));
    assert_eq!(kept.mask_missing().unwrap(), [false, false, true]);
    let message = invalid(a.filter_rows(&[true; 3]));
    assert!(message.contains('3') && message.contains('7'), "{message}");

    // Selecting rows that all have a box leaves no missing flags.
    let boxed = a.select(&[0, 5]).unwrap();
    assert!(boxed.boxes_xywh().unwrap().missing().is_none());
    assert_eq!(a.select(&[]).unwrap().len(), 0);
}

#[test]
fn filter_takes_any_of_a_list_and_all_of_its_conditions() {
    let a = Annotations::from_records(mixed_records(), no_sizes).unwrap();
    let ids = |a: &Annotations| a.ids().unwrap().to_vec();

    assert_eq!(ids(&a.filter(&ObjectFilter::new())), ids(&a));
    assert_eq!(
        ids(&a.filter(&ObjectFilter::new().image_ids([2, 3]))),
        [9, 10, 11, 13]
    );
    assert_eq!(
        ids(&a.filter(&ObjectFilter::new().labels([1, 5]))),
        [8, 9, 13]
    );
    assert_eq!(
        ids(&a.filter(&ObjectFilter::new().image_ids([2, 3]).labels([1, 5]))),
        [9, 13]
    );
    assert!(a.filter(&ObjectFilter::new().labels([])).is_empty());

    // With no image ids to read, an image condition matches nothing.
    let loose = Annotations::from_columns(ObjectColumns::new(vec![1, 2])).unwrap();
    assert!(loose.image_ids().is_none());
    assert!(loose.filter(&ObjectFilter::new().image_ids([0])).is_empty());
    assert_eq!(loose.filter(&ObjectFilter::new().labels([2])).len(), 1);
}

#[test]
fn from_columns_checks_lengths_and_scores() {
    let boxes = vec![[10.0, 20.0, 30.0, 60.0], [0.0, 0.0, 4.0, 4.0]];
    let masks = Masks::from_rows(&[1, 0, 0, 1, 1, 1, 1, 1], 2, 2, 2).unwrap();
    let columns = ObjectColumns::new(vec![1, 2])
        .image_ids(vec![5, 6])
        .boxes(boxes.clone(), BoxFormat::Xyxy)
        .masks(masks)
        .crowd(vec![false, true])
        .areas(vec![2.0, 4.0])
        .keypoints(vec![vec![1.0, 1.0, 2.0], vec![]]);

    let a = Annotations::from_columns(columns.clone()).unwrap();
    assert_eq!(
        a.boxes_xywh().unwrap().values()[0],
        [10.0, 20.0, 20.0, 40.0]
    );
    assert_eq!(a.boxes(BoxFormat::Xyxy).unwrap(), boxes);
    assert_eq!(a.crowd(), [false, true]);
    assert_eq!(a.masks().unwrap().areas().unwrap(), [2, 4]);
    assert!(a.ids().is_none() && a.mask_missing().is_none());
    assert_eq!(a.areas().unwrap().values(), [2.0, 4.0]);
    let records = a.to_records();
    assert_eq!(records[1].image_id, 6);
    assert_eq!(records[0].bbox, Some([10.0, 20.0, 20.0, 40.0]));
    assert!(matches!(
        records[0].segmentation,
        Some(Segmentation::CompressedRle { size: [2, 2], .. })
    ));

    let cx = Predictions::from_columns(
        ObjectColumns::new(vec![1]).boxes(vec![[20.0, 40.0, 20.0, 40.0]], BoxFormat::Cxcywh),
    )
    .unwrap();
    assert_eq!(
        cx.boxes_xywh().unwrap().values()[0],
        [10.0, 20.0, 20.0, 40.0]
    );
    assert_eq!(cx.crowd(), [false]);

    // Each column is checked against `labels`, by name.
    for (name, bad) in [
        ("image_ids", columns.clone().image_ids(vec![1])),
        (
            "boxes",
            columns.clone().boxes(vec![[0.0; 4]], BoxFormat::Xywh),
        ),
        ("masks", columns.clone().masks(Masks::new())),
        ("scores", columns.clone().scores(vec![0.5])),
        ("crowd", columns.clone().crowd(vec![true])),
        ("areas", columns.clone().areas(vec![1.0])),
        ("keypoints", columns.clone().keypoints(vec![vec![]])),
    ] {
        let message = invalid(Predictions::from_columns(bad));
        assert!(
            message.starts_with(&format!("{name} has ")) && message.contains("labels has 2"),
            "{name}: {message}"
        );
    }

    let scored = columns.clone().scores(vec![0.5, 0.25]);
    assert!(invalid(Annotations::from_columns(scored.clone())).contains("no scores"));
    assert_eq!(
        Predictions::from_columns(scored).unwrap().scores().unwrap(),
        [0.5, 0.25]
    );
    let message = invalid(Predictions::from_columns(
        columns.clone().scores(vec![0.5, f64::NAN]),
    ));
    assert!(
        message.starts_with("detection 1 (image_id 6) has a NaN score. Scores order"),
        "{message}"
    );
    assert!(
        Predictions::from_columns(columns)
            .unwrap()
            .scores()
            .is_none()
    );
}

fn result_records() -> Vec<Annotation> {
    vec![
        Annotation {
            image_id: 4,
            category_id: 1,
            bbox: Some([1.0, 1.0, 5.0, 5.0]),
            score: Some(0.5),
            ..Default::default()
        },
        Annotation {
            image_id: 4,
            category_id: 2,
            segmentation: Some(compressed(4, 5, vec![3, 6, 11])),
            score: Some(0.75),
            extra: extra(&[("track", json!(3))]),
            ..Default::default()
        },
        Annotation {
            image_id: 5,
            category_id: 2,
            segmentation: Some(Segmentation::Polygon(vec![vec![
                0.0, 0.0, 3.0, 0.0, 3.0, 3.0,
            ]])),
            bbox: Some([0.0, 0.0, 3.0, 3.0]),
            score: Some(0.0),
            ..Default::default()
        },
    ]
}

#[test]
fn result_records_round_trip_through_predictions() {
    let records = result_records();
    let pred =
        Predictions::from_records(records.clone(), |id| (id == 5).then_some((8, 8))).unwrap();
    assert_eq!(as_json(&pred.to_records()), as_json(&records));
    assert_eq!(pred.scores().unwrap(), [0.5, 0.75, 0.0]);
    assert!(pred.ids().is_none(), "a results list has no ids");
    assert_eq!(pred.masks().unwrap().size(2), Some((8, 8)));

    // Ids a results list does carry are kept.
    let mut with_ids = records.clone();
    with_ids[1].id = 44;
    let kept = Predictions::from_records(with_ids.clone(), no_sizes).unwrap();
    assert_eq!(kept.ids().unwrap(), [0, 44, 0]);
    assert_eq!(as_json(&kept.to_records()), as_json(&with_ids));

    // Scores are for every record or for none.
    let mut unscored = records.clone();
    for record in &mut unscored {
        record.score = None;
    }
    let none = Predictions::from_records(unscored.clone(), no_sizes).unwrap();
    assert!(none.scores().is_none());
    assert_eq!(as_json(&none.to_records()), as_json(&unscored));
    unscored[0].score = Some(0.5);
    assert!(invalid(Predictions::from_records(unscored, no_sizes)).contains("annotation 1"));
    let mut nan = records.clone();
    nan[2].score = Some(f64::NAN);
    assert!(invalid(Predictions::from_records(nan, no_sizes)).contains("NaN score"));
}

/// A record whose mask fails `Masks`' check is kept, with a load warning and
/// no mask.
#[test]
fn a_mask_that_cannot_be_read_is_kept_with_a_warning() {
    let mut bad = result_records();
    bad[1].segmentation = Some(Segmentation::UncompressedRle {
        size: [2, 2],
        counts: vec![3, 3],
    });
    bad[2].segmentation = Some(Segmentation::Polygon(vec![vec![
        0.0,
        0.0,
        f64::INFINITY,
        0.0,
        3.0,
        3.0,
    ]]));
    let pred = Predictions::from_records(bad.clone(), no_sizes).unwrap();
    assert_eq!(pred.len(), 3);
    let warnings = pred.load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].starts_with("2 segmentation(s) could not be read as a mask"),
        "{warnings:?}"
    );
    assert!(
        warnings[0].contains(
            "first: annotation 1 (id 0, image_id 4): invalid RLE: total counts 6 exceed h*w=4"
        ),
        "{warnings:?}"
    );
    // The records come back as they went in.
    let back = pred.to_records();
    assert!(matches!(
        &back[1].segmentation,
        Some(Segmentation::UncompressedRle { size: [2, 2], counts }) if counts == &[3, 3]
    ));
    assert!(matches!(
        &back[2].segmentation,
        Some(Segmentation::Polygon(p)) if p[0][2] == f64::INFINITY
    ));
    // The batch holds an empty mask for each, as for the row with none.
    let masks = pred.masks().unwrap();
    assert_eq!(masks.sizes(), [(0, 0); 3]);
    assert_eq!(masks.areas().unwrap(), [0; 3]);
    // No row has a mask; two of them because theirs could not be read.
    assert_eq!(pred.mask_missing(), Some(&[true, true, true][..]));
    assert_eq!(pred.mask_unreadable(), Some(&[false, true, true][..]));

    // The warning and the flags follow the rows.
    let one = pred.select(&[2, 0]).unwrap();
    assert_eq!(one.mask_unreadable(), Some(&[true, false][..]));
    assert_eq!(pred.select(&[0]).unwrap().mask_unreadable(), None);
    // Counted over the rows left: one, and it is now the first row.
    assert_eq!(one.load_warnings().len(), 1);
    assert!(
        one.load_warnings()[0]
            .starts_with("1 segmentation(s) could not be read as a mask (first: annotation 0 "),
        "{:?}",
        one.load_warnings()
    );
    assert!(matches!(
        &one.to_records()[0].segmentation,
        Some(Segmentation::Polygon(_))
    ));
    let twice = Predictions::concat(&[&pred, &pred]).unwrap();
    assert_eq!(twice.load_warnings().len(), 1);
    assert_eq!(
        twice.load_warnings()[0],
        warnings[0].replacen("2 segmentation(s)", "4 segmentation(s)", 1)
    );
    assert_eq!(
        twice.mask_unreadable(),
        Some(&[false, true, true, false, true, true][..])
    );
    assert_eq!(
        as_json(&twice.to_records()[..3]),
        as_json(&twice.to_records()[3..])
    );
    // And through the serialized form, without a second warning.
    let text = serde_json::to_string(&pred.select(&[0, 1]).unwrap()).unwrap();
    let restored: Predictions = serde_json::from_str(&text).unwrap();
    assert_eq!(
        restored.load_warnings(),
        pred.select(&[0, 1]).unwrap().load_warnings(),
        "the one unreadable row of the two kept"
    );
    assert_eq!(restored.load_warnings().len(), 1);
    assert_eq!(restored.mask_unreadable(), Some(&[false, true][..]));

    // Annotations keep the row too; they have no warnings to add to.
    let annotations = Annotations::from_records(bad.clone(), no_sizes).unwrap();
    assert_eq!(as_json(&annotations.to_records()[..2]), as_json(&bad[..2]));
    assert_eq!(annotations.mask_unreadable(), pred.mask_unreadable());
    // Records that all read have no such rows.
    let fine = Predictions::from_records(result_records(), no_sizes).unwrap();
    assert_eq!(fine.mask_unreadable(), None);
    assert_eq!(fine.mask_missing(), Some(&[true, false, false][..]));

    // A `Masks` made directly still refuses the mask.
    let direct =
        hotcoco::data::Masks::from_segmentations([(bad[1].segmentation.clone().unwrap(), 2, 2)]);
    assert!(invalid(direct).starts_with("mask 0: "));
    // And polygons on a canvas too large to address are still an error.
    let huge = Predictions::from_records(result_records(), |_| Some((100_000, 100_000)));
    assert!(invalid(huge).contains("mask 2: "));
}

#[test]
fn load_and_save_are_the_results_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("results.json");
    let records = result_records();
    std::fs::write(&path, serde_json::to_string(&records).unwrap()).unwrap();

    let pred = Predictions::load(&path).unwrap();
    assert_eq!(pred.load_warnings(), [] as [String; 0]);
    assert_eq!(as_json(&pred.to_records()), as_json(&records));

    let saved = dir.path().join("saved.json");
    pred.save(&saved).unwrap();
    let again = Predictions::load(&saved).unwrap();
    assert_eq!(as_json(&again.to_records()), as_json(&records));

    // The refusals and warnings of the existing loader.
    let old = |p: &std::path::Path| hotcoco::Predictions::load(p).map(|_| ()).unwrap_err();
    let new = |p: &std::path::Path| Predictions::load(p).map(|_| ()).unwrap_err();
    let cases = [
        r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": NaN}]"#,
        r#"[{"image_id": 1.5, "category_id": 1, "score": 0.5}]"#,
        r#"[{"image_id": 1"#,
    ];
    for (i, text) in cases.iter().enumerate() {
        let path = dir.path().join(format!("bad{i}.json"));
        std::fs::write(&path, text).unwrap();
        assert_eq!(new(&path).to_string(), old(&path).to_string(), "{text}");
    }
    let missing = dir.path().join("absent.json");
    assert!(matches!(new(&missing), Error::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound));
    assert_eq!(new(&missing).to_string(), old(&missing).to_string());

    let path = dir.path().join("nonfinite.json");
    let text =
        r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "area": NaN, "score": 0.5}]"#;
    std::fs::write(&path, text).unwrap();
    let pred = Predictions::load(&path).unwrap();
    let want = hotcoco::Predictions::load(&path).unwrap();
    assert_eq!(pred.load_warnings(), want.load_warnings());
    assert_eq!(pred.load_warnings().len(), 1);
    // The warning follows the rows through an operation and into the engine.
    assert_eq!(pred.top_k(1).load_warnings().len(), 1);
    assert_eq!(
        pred.to_engine().unwrap().load_warnings(),
        want.load_warnings()
    );
}

/// Whether scores are needed is the evaluation's question, not the file's.
#[test]
fn a_results_file_without_scores_loads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unscored.json");
    let text = r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]},
                   {"image_id": 1, "category_id": 2, "bbox": [0, 0, 2, 2]}]"#;
    std::fs::write(&path, text).unwrap();
    let pred = Predictions::load(&path).unwrap();
    assert_eq!(pred.len(), 2);
    assert!(pred.scores().is_none());
    assert_eq!(pred.load_warnings(), [] as [String; 0]);
    assert_eq!(
        as_json(&pred.to_records()),
        as_json(&serde_json::from_str::<Vec<Annotation>>(text).unwrap())
    );
    // The released loader still refuses the file, and so does the evaluator
    // that ranks, in the same words.
    let old = hotcoco::Predictions::load(&path).map(|_| ()).unwrap_err();
    let message = invalid(pred.to_engine());
    assert_eq!(message, invalid(Err::<(), _>(old)));
    assert!(message.contains("has no score"), "{message}");

    // A score on some records only is refused, naming the first without one.
    let mixed = r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.5},
                    {"image_id": 7, "category_id": 2, "bbox": [0, 0, 2, 2]}]"#;
    std::fs::write(&path, mixed).unwrap();
    let message = invalid(Predictions::load(&path));
    assert!(
        message.contains("annotation 1 (id 0, image_id 7) has no score"),
        "{message}"
    );
    // A NaN score is refused in the loader's words.
    let nan = r#"[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": NaN}]"#;
    std::fs::write(&path, nan).unwrap();
    assert_eq!(
        invalid(Predictions::load(&path)),
        invalid(hotcoco::Predictions::load(&path).map(|_| ()))
    );
}

/// `top_k` keeps the rows `COCO::cap_detections_per_image` keeps, on scores
/// drawn from a few values so most cuts fall inside a tie.
#[test]
fn top_k_is_the_per_image_cap() {
    let gt = COCO::from_dataset(Dataset {
        images: (1..=6)
            .map(|id| Image {
                id,
                width: 100,
                height: 100,
                ..Default::default()
            })
            .collect(),
        categories: (1..=3)
            .map(|id| Category {
                id,
                name: format!("c{id}"),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    for seed in 0..4 {
        let mut rng = StdRng::seed_from_u64(seed);
        let records: Vec<Annotation> = (0..300)
            .map(|row| Annotation {
                image_id: rng.random_range(1..=6),
                category_id: rng.random_range(1..=3),
                bbox: Some([1.0, 1.0, 5.0, 5.0]),
                score: Some(f64::from(rng.random_range(0..6u8)) / 5.0),
                extra: extra(&[("row", json!(row))]),
                ..Default::default()
            })
            .collect();
        let row_of = |a: &Annotation| a.extra.get("row").unwrap().as_u64().unwrap();
        let pred = Predictions::from_records(records.clone(), no_sizes).unwrap();
        for k in [0, 1, 7, 40, 49, 50, 51, 1000] {
            let capped = gt
                .load_res_anns(records.clone())
                .unwrap()
                .cap_detections_per_image(Some(k));
            let want: Vec<u64> = capped.dataset.annotations.iter().map(row_of).collect();
            let got: Vec<u64> = pred.top_k(k).to_records().iter().map(row_of).collect();
            assert_eq!(got, want, "seed {seed}, k {k}");
            assert!(k >= 40 || got.len() == 6 * k);
        }
    }

    // Without image ids the rows are one image's; without scores the first k.
    let loose = Predictions::from_columns(
        ObjectColumns::new(vec![1, 2, 3, 4]).scores(vec![0.1, 0.9, 0.9, 0.5]),
    )
    .unwrap();
    assert_eq!(loose.top_k(2).labels(), [2, 3]);
    let unscored =
        Predictions::from_columns(ObjectColumns::new(vec![1, 2, 3, 4]).image_ids(vec![1, 1, 1, 2]))
            .unwrap();
    assert_eq!(unscored.top_k(2).labels(), [1, 2, 4]);
}

#[test]
fn concat_joins_parts_and_refuses_a_column_some_lack() {
    let records = result_records();
    let pred = |r: &[Annotation]| Predictions::from_records(r.to_vec(), no_sizes).unwrap();
    let (a, b, c) = (
        pred(&records[..1]),
        pred(&records[1..2]),
        pred(&records[2..]),
    );

    // Rows 0 and 2 have boxes and row 1 does not: a per-row column all three
    // parts must have, or none.
    let message = invalid(Predictions::concat(&[&a, &b, &c]));
    assert!(message.contains("boxes"), "{message}");
    let message = invalid(Predictions::concat(&[&b, &c]));
    assert!(message.contains("boxes"), "{message}");

    // Parts cut from one value have the same columns, and join back into it.
    let whole = pred(&records);
    let parts = [
        whole.select(&[0]).unwrap(),
        whole.select(&[]).unwrap(),
        whole.select(&[1, 2]).unwrap(),
    ];
    let joined = Predictions::concat(&[&parts[0], &parts[1], &parts[2]]).unwrap();
    assert_eq!(as_json(&joined.to_records()), as_json(&records));
    assert_eq!(
        joined.boxes_xywh().unwrap().missing().unwrap(),
        [false, true, false]
    );

    // A part with no rows is not checked, whatever columns it has.
    let empty = Predictions::from_columns(ObjectColumns::new(vec![])).unwrap();
    let joined = Predictions::concat(&[&empty, &whole, &empty]).unwrap();
    assert_eq!(as_json(&joined.to_records()), as_json(&records));
    assert!(Predictions::concat(&[]).unwrap().is_empty());
    assert!(Predictions::concat(&[&empty]).unwrap().is_empty());

    let scored = Predictions::from_columns(ObjectColumns::new(vec![1]).scores(vec![0.5])).unwrap();
    let unscored = Predictions::from_columns(ObjectColumns::new(vec![1])).unwrap();
    assert!(invalid(Predictions::concat(&[&scored, &unscored])).contains("scores"));
    let on_image =
        Predictions::from_columns(ObjectColumns::new(vec![1]).image_ids(vec![1])).unwrap();
    assert!(invalid(Predictions::concat(&[&unscored, &on_image])).contains("image_ids"));
    assert_eq!(Predictions::concat(&[&scored, &scored]).unwrap().len(), 2);
}

#[test]
fn map_labels_relabels_drops_and_leaves_the_rest() {
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![0, 1, 2, 1, 3]).scores(vec![0.1, 0.2, 0.3, 0.4, 0.5]),
    )
    .unwrap();
    let mapped = pred.map_labels(&[(0, Some(1)), (1, Some(2)), (2, None)]);
    assert_eq!(mapped.labels(), [1, 2, 2, 3], "0→1 is not then mapped 1→2");
    assert_eq!(mapped.scores().unwrap(), [0.1, 0.2, 0.4, 0.5]);
    assert_eq!(pred.labels(), [0, 1, 2, 1, 3], "the original is unchanged");
    assert_eq!(pred.map_labels(&[]).labels(), pred.labels());
    assert_eq!(
        pred.map_labels(&[(1, None), (1, Some(9))]).labels(),
        [0, 9, 2, 9, 3]
    );
}

#[test]
fn to_engine_gives_the_evaluator_the_same_detections() {
    // Boxes and scores alone go as columns; the records are the same.
    let box_records: Vec<Annotation> = (0..5)
        .map(|i| Annotation {
            image_id: 1 + i % 2,
            category_id: 1,
            bbox: Some([f64::from(i as u32), 0.0, 4.0, 4.0]),
            score: Some(0.5),
            ..Default::default()
        })
        .collect();
    let pred = Predictions::from_records(box_records.clone(), no_sizes).unwrap();
    assert_eq!(
        as_json(&pred.to_engine().unwrap().records()),
        as_json(&box_records)
    );
    // An id and an area go as columns too. Pairing with a ground truth
    // numbers a box result anew and gives it its box's area, so the results
    // set is the one the records give, whatever they held.
    let mut held: Vec<Annotation> = box_records.clone();
    for (i, record) in held.iter_mut().enumerate() {
        record.id = 90 - i as u64;
        record.area = Some(1.5);
    }
    let pred = Predictions::from_records(held.clone(), no_sizes).unwrap();
    assert_eq!(
        as_json(&pred.to_engine().unwrap().records()),
        as_json(&box_records)
    );
    let gt = COCO::from_dataset(Dataset {
        images: (1..=2)
            .map(|id| Image {
                id,
                width: 64,
                height: 64,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    let paired = pred.to_engine().unwrap().to_results(&gt).unwrap();
    assert_eq!(
        as_json(&paired.dataset.annotations),
        as_json(&gt.load_res_anns(held).unwrap().dataset.annotations)
    );
    // Anything more goes as the records it came from.
    let records = result_records();
    let pred = Predictions::from_records(records.clone(), no_sizes).unwrap();
    assert_eq!(
        as_json(&pred.to_engine().unwrap().records()),
        as_json(&records)
    );

    let unscored =
        Predictions::from_columns(ObjectColumns::new(vec![1]).image_ids(vec![1])).unwrap();
    assert!(invalid(unscored.to_engine()).contains("no score"));
    let loose = Predictions::from_columns(ObjectColumns::new(vec![1]).scores(vec![0.5])).unwrap();
    assert!(invalid(loose.to_engine()).contains("image_ids"));
}

#[test]
fn predictions_serialize_through_their_records() {
    let records = result_records();
    let pred =
        Predictions::from_records(records.clone(), |id| (id == 5).then_some((8, 8))).unwrap();
    let text = serde_json::to_string(&pred).unwrap();
    let back: Predictions = serde_json::from_str(&text).unwrap();
    assert_eq!(as_json(&back.to_records()), as_json(&records));
    assert_eq!(
        back.masks().unwrap().size(2),
        Some((8, 8)),
        "a polygon's canvas"
    );
    assert_eq!(back.scores(), pred.scores());

    let loose = Predictions::from_columns(ObjectColumns::new(vec![1, 2])).unwrap();
    let back: Predictions = serde_json::from_str(&serde_json::to_string(&loose).unwrap()).unwrap();
    assert!(back.image_ids().is_none() && back.scores().is_none());
    assert_eq!(back.labels(), [1, 2]);
}

#[test]
fn annotations_serialize_through_their_records() {
    let records = mixed_records();
    let sizes = |id: u64| (id <= 2).then_some((4, 5));
    let annotations = Annotations::from_records(records.clone(), sizes).unwrap();
    let text = serde_json::to_string(&annotations).unwrap();
    let back: Annotations = serde_json::from_str(&text).unwrap();
    assert_eq!(as_json(&back.to_records()), as_json(&records));
    assert_eq!(
        back.masks().unwrap().sizes(),
        annotations.masks().unwrap().sizes(),
        "a polygon's canvas"
    );
    assert_eq!(back.ids(), annotations.ids());
    assert_eq!(back.image_ids(), annotations.image_ids());

    // Columns that are absent stay absent: records always carry both ids.
    let loose = Annotations::from_columns(ObjectColumns::new(vec![1, 2])).unwrap();
    let back: Annotations = serde_json::from_str(&serde_json::to_string(&loose).unwrap()).unwrap();
    assert!(back.image_ids().is_none() && back.ids().is_none());
    assert_eq!(back.labels(), [1, 2]);
}

#[test]
fn a_number_json_cannot_hold_is_not_serialized_away() {
    // `serde_json` writes NaN and infinity as `null`, which reads back as a
    // row with no value: an infinite score would come back as no score.
    let infinite =
        Predictions::from_columns(ObjectColumns::new(vec![1, 2]).scores(vec![0.5, f64::INFINITY]))
            .unwrap();
    let error = serde_json::to_string(&infinite).unwrap_err().to_string();
    assert!(
        error.contains("row 1") && error.contains("scores"),
        "{error}"
    );
    let area =
        Annotations::from_columns(ObjectColumns::new(vec![1]).areas(vec![f64::NAN])).unwrap();
    let error = serde_json::to_string(&area).unwrap_err().to_string();
    assert!(
        error.contains("row 0") && error.contains("areas"),
        "{error}"
    );
    let boxes =
        ObjectColumns::new(vec![1]).boxes(vec![[0.0, 0.0, f64::INFINITY, 1.0]], BoxFormat::Xywh);
    let boxed = Annotations::from_columns(boxes).unwrap();
    assert!(serde_json::to_string(&boxed).is_err());
    // A row with no value at all is not a number to lose.
    let sparse = Annotations::from_records(mixed_records(), no_sizes).unwrap();
    assert!(serde_json::to_string(&sparse).is_ok());
    // A polygon or box that could not be read for holding one is kept in its
    // record, and is refused here like any other.
    for segmentation in [
        Segmentation::Polygon(vec![vec![0.0, 0.0, f64::NAN, 1.0, 2.0, 2.0]]),
        Segmentation::Rect([0.0, 0.0, f64::INFINITY, 1.0]),
    ] {
        let mut records = result_records();
        records[2].segmentation = Some(segmentation);
        let annotations = Annotations::from_records(records.clone(), no_sizes).unwrap();
        let error = serde_json::to_string(&annotations).unwrap_err().to_string();
        assert!(
            error.contains("row 2") && error.contains("segmentation"),
            "{error}"
        );
        let pred = Predictions::from_records(records, no_sizes).unwrap();
        assert!(serde_json::to_string(&pred).is_err());
        // The rows without it serialize.
        assert!(serde_json::to_string(&pred.select(&[0, 1]).unwrap()).is_ok());
    }
    // A huge RLE canvas is one more mask that cannot be read, not an error.
    let mut records = result_records();
    records[1].segmentation = Some(Segmentation::UncompressedRle {
        size: [100_000, 100_000],
        counts: vec![5],
    });
    let pred = Predictions::from_records(records, no_sizes).unwrap();
    assert_eq!(pred.mask_unreadable(), Some(&[false, true, false][..]));
}

/// A results file written by hand, each record with a different set of
/// fields: what `save` must write back, key for key. Compared with the text
/// of the source, never with what this crate's own serializer writes.
const RESULTS_SOURCE: &str = r#"[
  {"image_id": 5, "category_id": 1, "bbox": [1.5, 2.0, 3.0, 4.0], "score": 0.9},
  {"image_id": 5, "category_id": 2, "score": 0.5,
   "segmentation": {"size": [2, 2], "counts": [1, 2, 1]}, "area": 2.0, "iscrowd": 1},
  {"image_id": 7, "category_id": 2, "score": 0.25,
   "segmentation": [[0.0, 0.0, 2.0, 0.0, 2.0, 2.0]], "track": {"id": 3, "tags": [null, "a"]}},
  {"image_id": 7, "category_id": 3, "score": 0.125, "keypoints": [1.0, 2.0, 2.0],
   "num_keypoints": 1, "obb": [1.0, 2.0, 3.0, 4.0, 0.5], "is_group_of": false}
]"#;

fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn saved_predictions_are_their_source() {
    let dir = tempfile::tempdir().unwrap();
    let (path, saved) = (
        dir.path().join("source.json"),
        dir.path().join("saved.json"),
    );
    let source: Value = serde_json::from_str(RESULTS_SOURCE).unwrap();
    std::fs::write(&path, RESULTS_SOURCE).unwrap();
    Predictions::load(&path).unwrap().save(&saved).unwrap();
    assert_eq!(read_json(&saved), source);
    let text = std::fs::read_to_string(&saved).unwrap();
    assert!(
        !text.contains("\"id\":0") && !text.contains("false,\"k"),
        "{text}"
    );
    assert_eq!(
        text.matches("null").count(),
        1,
        "only the one inside a custom key: {text}"
    );

    // Ids the file gives are written, and so is an explicit id column of 0s
    // beside others.
    let mut with_ids = source.clone();
    for (i, record) in with_ids.as_array_mut().unwrap().iter_mut().enumerate() {
        record["id"] = json!(i * 3);
    }
    std::fs::write(&path, with_ids.to_string()).unwrap();
    Predictions::load(&path).unwrap().save(&saved).unwrap();
    assert_eq!(read_json(&saved), with_ids);

    // Built from columns: a column that was not given is not written, and
    // `iscrowd` only where it is true.
    let columns = ObjectColumns::new(vec![1, 2])
        .boxes(
            vec![[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 3.0, 3.0]],
            BoxFormat::Xyxy,
        )
        .scores(vec![0.5, 0.25])
        .crowd(vec![false, true]);
    let built = Predictions::from_columns(columns.clone()).unwrap();
    built.save(&saved).unwrap();
    assert_eq!(
        read_json(&saved),
        json!([
            {"category_id": 1, "bbox": [0.0, 0.0, 4.0, 4.0], "score": 0.5},
            {"category_id": 2, "bbox": [1.0, 1.0, 2.0, 2.0], "score": 0.25, "iscrowd": 1},
        ])
    );
    let keys = built.record_keys();
    assert!(!keys.id && !keys.image_id && !keys.false_iscrowd);
    let on_images = Predictions::from_columns(columns.clone().image_ids(vec![9, 9])).unwrap();
    on_images.save(&saved).unwrap();
    assert_eq!(
        read_json(&saved)[0],
        json!({"image_id": 9, "category_id": 1, "bbox": [0.0, 0.0, 4.0, 4.0], "score": 0.5})
    );
    // Annotations write `iscrowd` on every record, as a dataset file has it.
    let mut columns = columns;
    columns.scores = None;
    let keys = Annotations::from_columns(columns).unwrap().record_keys();
    assert!(!keys.id && !keys.image_id && keys.false_iscrowd);
    // A mask result has no `bbox` key at all: `null` there broke pycocotools.
    let masks = Masks::from_rows(&[1, 1, 0, 0], 1, 2, 2).unwrap();
    let masked = ObjectColumns::new(vec![1])
        .masks(masks)
        .scores(vec![0.5])
        .image_ids(vec![3]);
    Predictions::from_columns(masked)
        .unwrap()
        .save(&saved)
        .unwrap();
    let written = read_json(&saved);
    let keys: Vec<&String> = written[0].as_object().unwrap().keys().collect();
    assert_eq!(keys, ["category_id", "image_id", "score", "segmentation"]);
}

/// `save` refuses what a pickle refuses, in the same words: `null` would
/// read back as a row with no value.
#[test]
fn save_refuses_a_number_json_cannot_hold() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("saved.json");
    let cases = [
        (
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, f64::INFINITY, 5.0]], BoxFormat::Xyxy),
            "boxes",
        ),
        (
            ObjectColumns::new(vec![1]).scores(vec![f64::INFINITY]),
            "scores",
        ),
        (
            ObjectColumns::new(vec![1]).areas(vec![f64::NEG_INFINITY]),
            "areas",
        ),
        (
            ObjectColumns::new(vec![1]).keypoints(vec![vec![1.0, f64::NAN, 2.0]]),
            "keypoints",
        ),
    ];
    for (columns, column) in cases {
        let pred = Predictions::from_columns(columns).unwrap();
        let message = invalid(pred.save(&path));
        assert!(
            message.starts_with("row 0 holds ") && message.contains(column),
            "{message}"
        );
        assert!(message.contains("which JSON cannot write"), "{message}");
        let pickled = serde_json::to_string(&pred).unwrap_err().to_string();
        assert_eq!(pickled, message, "the words of the serialized form");
        assert!(!path.exists(), "nothing is written");
    }
    Predictions::from_columns(ObjectColumns::new(vec![1]).scores(vec![0.5]))
        .unwrap()
        .save(&path)
        .unwrap();
}

/// No rows name no image, so predictions without rows evaluate as no
/// detections whether or not they have the column.
#[test]
fn predictions_with_no_rows_reach_the_evaluator_without_image_ids() {
    let parts: [&Predictions; 0] = [];
    let empties = [
        Predictions::concat(&parts).unwrap(),
        Predictions::default(),
        Predictions::from_columns(ObjectColumns::new(Vec::new())).unwrap(),
        Predictions::from_records(result_records(), no_sizes)
            .unwrap()
            .select(&[])
            .unwrap(),
    ];
    for empty in &empties {
        let engine = empty.to_engine().unwrap();
        assert!(engine.is_empty());
    }
    // With rows, the column is still what pairs them with their images.
    let rows = ObjectColumns::new(vec![1])
        .boxes(vec![[0.0; 4]], BoxFormat::Xywh)
        .scores(vec![0.5]);
    let message = invalid(Predictions::from_columns(rows).unwrap().to_engine());
    assert!(
        message.contains("the predictions have no image_ids"),
        "{message}"
    );
}

/// Records hold a column through their rows, so the serialized form of no
/// rows says which columns there are.
#[test]
fn objects_with_no_rows_keep_their_columns_when_serialized() {
    let columns = || {
        ObjectColumns::new(Vec::new())
            .image_ids(Vec::new())
            .boxes(Vec::new(), BoxFormat::Xyxy)
            .masks(Masks::default())
            .areas(Vec::new())
            .keypoints(Vec::new())
    };
    let pred = Predictions::from_columns(columns().scores(Vec::new())).unwrap();
    let back: Predictions = serde_json::from_str(&serde_json::to_string(&pred).unwrap()).unwrap();
    assert!(back.is_empty() && back.image_ids().is_some());
    assert!(back.boxes_xywh().is_some() && back.masks().is_some() && back.scores().is_some());
    assert!(back.areas().is_some() && back.keypoints().is_some());
    assert!(back.obbs().is_none() && back.group_of().is_none() && back.ids().is_none());
    let again: Predictions = serde_json::from_str(&serde_json::to_string(&back).unwrap()).unwrap();
    assert!(again.boxes_xywh().is_some() && again.scores().is_some());

    let annotations = Annotations::from_columns(columns()).unwrap();
    let text = serde_json::to_string(&annotations).unwrap();
    let back: Annotations = serde_json::from_str(&text).unwrap();
    assert!(back.boxes_xywh().is_some() && back.masks().is_some() && back.areas().is_some());
    assert!(back.keypoints().is_some() && back.image_ids().is_some() && back.ids().is_none());

    // Rows sliced away leave their columns, the ones records carry included.
    let sliced = Predictions::from_records(result_records(), no_sizes).unwrap();
    let none = sliced.select(&[]).unwrap();
    let back: Predictions = serde_json::from_str(&serde_json::to_string(&none).unwrap()).unwrap();
    assert_eq!(back.boxes_xywh().is_some(), sliced.boxes_xywh().is_some());
    assert_eq!(back.masks().is_some(), sliced.masks().is_some());
    assert_eq!(back.scores().is_some(), sliced.scores().is_some());
    assert_eq!(back.keypoints().is_some(), sliced.keypoints().is_some());
    // And no column appears that was not there.
    let bare = Predictions::from_columns(ObjectColumns::new(Vec::new())).unwrap();
    let back: Predictions = serde_json::from_str(&serde_json::to_string(&bare).unwrap()).unwrap();
    assert!(back.boxes_xywh().is_none() && back.masks().is_none() && back.scores().is_none());
    // A form written before the field existed still reads.
    let old = r#"{"records": [], "image_ids": false, "sizes": [], "warnings": []}"#;
    assert!(serde_json::from_str::<Predictions>(old).unwrap().is_empty());
}

/// The load warning about masks that could not be read counts the rows the
/// value holds, as a dataset's does: fewer after a filter, none once they
/// are gone, and all of them after a concat.
#[test]
fn the_unreadable_mask_warning_counts_the_rows_held() {
    let mut bad = result_records();
    bad[1].segmentation = Some(Segmentation::UncompressedRle {
        size: [2, 2],
        counts: vec![3, 3],
    });
    bad[2].segmentation = Some(Segmentation::UncompressedRle {
        size: [2, 2],
        counts: vec![9],
    });
    let pred = Predictions::from_records(bad, no_sizes).unwrap();
    let said = |p: &Predictions| p.load_warnings().to_vec();
    assert!(
        said(&pred)[0].starts_with("2 segmentation(s) "),
        "{:?}",
        said(&pred)
    );
    for one in [
        pred.select(&[0, 2]).unwrap(),
        pred.filter_rows(&[true, false, true]).unwrap(),
    ] {
        let warnings = said(&one);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with("1 segmentation(s) "),
            "{warnings:?}"
        );
        assert!(warnings[0].contains("first: annotation 1 "), "{warnings:?}");
        assert!(
            warnings[0].contains("total counts 9"),
            "its own reason: {warnings:?}"
        );
    }
    assert_eq!(said(&pred.select(&[0]).unwrap()), Vec::<String>::new());
    assert_eq!(said(&pred.top_k(100)), said(&pred));
    let (first, second) = (pred.select(&[1]).unwrap(), pred.select(&[0, 2]).unwrap());
    let joined = said(&Predictions::concat(&[&first, &second]).unwrap());
    assert_eq!(joined.len(), 1, "{joined:?}");
    assert!(joined[0].starts_with("2 segmentation(s) "), "{joined:?}");
    assert!(joined[0].contains("first: annotation 0 "), "{joined:?}");
}

/// Past the size where records are read and written in parallel, a batch is
/// the rows of its parts read on their own: the same records back, the same
/// masks, and the same rows without one.
#[test]
fn a_large_batch_of_records_is_its_parts_one_after_the_other() {
    let mut records = Vec::new();
    for copy in 0..300u64 {
        let mut part = mixed_records();
        // Now and then, a mask that cannot be read: runs past the canvas,
        // and a polygon that is not finite.
        if copy % 50 == 7 {
            part[1].segmentation = Some(Segmentation::CompressedRle {
                size: [2, 2],
                counts: hotcoco::mask::rle_to_string(&Rle {
                    h: 4,
                    w: 5,
                    counts: vec![3, 6, 11],
                }),
            });
            part[0].segmentation = Some(Segmentation::Polygon(vec![vec![0.0, f64::NAN, 3.0]]));
        }
        for record in &mut part {
            record.id += copy * 100;
        }
        records.extend(part);
    }
    assert!(records.len() > 2000);
    let sizes = |id: u64| (id <= 2).then_some((4, 5));
    let whole = Annotations::from_records(records.clone(), sizes).unwrap();
    assert_eq!(as_json(&whole.to_records()), as_json(&records));

    let parts: Vec<Annotations> = records
        .chunks(7)
        .map(|part| Annotations::from_records(part.to_vec(), sizes).unwrap())
        .collect();
    let flags = |of: fn(&Annotations) -> Option<&[bool]>| -> (Vec<bool>, Vec<bool>) {
        let joined = (parts.iter())
            .flat_map(|part| of(part).map_or_else(|| vec![false; part.len()], <[bool]>::to_vec))
            .collect();
        (of(&whole).unwrap().to_vec(), joined)
    };
    let (got, want) = flags(Annotations::mask_missing);
    assert_eq!(got, want);
    let (got, want) = flags(Annotations::mask_unreadable);
    assert_eq!(got, want);
    assert_eq!(got.iter().filter(|&&unreadable| unreadable).count(), 12);
    let whole_masks = whole.masks().unwrap();
    let mut row = 0;
    for part in &parts {
        let masks = part.masks().unwrap();
        for i in 0..masks.len() {
            assert_eq!(
                whole_masks.rle(row).unwrap(),
                masks.rle(i).unwrap(),
                "{row}"
            );
            row += 1;
        }
    }
    assert_eq!(row, whole_masks.len());

    // Predictions take the same road.
    let scored: Vec<Annotation> = (records.iter().cloned())
        .map(|record| Annotation {
            score: Some(0.5),
            ..record
        })
        .collect();
    let pred = Predictions::from_records(scored.clone(), sizes).unwrap();
    assert_eq!(as_json(&pred.to_records()), as_json(&scored));
}
