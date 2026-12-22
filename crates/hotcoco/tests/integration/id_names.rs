//! Ids that are text: a run under text ids is the run under numbers, and a
//! text comes back wherever an id does. `tests/test_text_ids.py` holds every
//! analysis and input form to that, from Python.

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use hotcoco::data::{Dataset, IdNames, ObjectColumns, Predictions};
use hotcoco::error::{Error, Result};
use hotcoco::metrics::semantic::LabelMap;
use hotcoco::panoptic::{ImageUpdate, PanopticEval, SegmentInfo};
use hotcoco::params::IouType;
use hotcoco::types::Category;
use hotcoco::{BoxFormat, DetectionEval, EvalMode, Params};
use serde_json::{Value, json};

use crate::support::fixtures_dir;

/// The text that stands for a number, in the order of the numbers.
fn text_of(kind: &str, id: &Value) -> Value {
    json!(format!("{kind}/{:03}", id.as_u64().expect("a number")))
}

/// A fixture's records with every id a text.
fn renamed(mut records: Value) -> Value {
    let rename = |records: &mut Value, field: &str, kind: &str| {
        for record in records.as_array_mut().into_iter().flatten() {
            if let Some(id) = record.get_mut(field) {
                *id = text_of(kind, id);
            }
        }
    };
    if records.is_object() {
        rename(&mut records["images"], "id", "image");
        rename(&mut records["categories"], "id", "class");
        rename(&mut records["annotations"], "id", "annotation");
    }
    let rows = match records.get("annotations") {
        Some(_) => &mut records["annotations"],
        None => &mut records,
    };
    rename(rows, "image_id", "image");
    rename(rows, "category_id", "class");
    records
}

/// The fixtures as JSON files under text ids, in a directory of their own.
struct Files {
    dir: tempfile::TempDir,
}

impl Files {
    fn new() -> std::io::Result<Self> {
        let dir = tempfile::tempdir()?;
        for name in ["gt.json", "dt.json"] {
            let records = serde_json::from_slice(&std::fs::read(fixtures_dir().join(name))?)?;
            std::fs::write(dir.path().join(name), renamed(records).to_string())?;
        }
        Ok(Files { dir })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }
}

fn evaluator() -> Result<DetectionEval> {
    DetectionEval::new(Params::new(IouType::Bbox), EvalMode::Coco, None)
}

fn update(ev: &mut DetectionEval, gt: Dataset, dt: &Predictions) -> Result<Vec<String>> {
    let gt = Arc::new(Arc::new(gt).ground_truth());
    ev.update_columns(&gt, Arc::new(dt.clone()).to_engine_shared()?)
}

/// The message of the `InvalidInput` that `result` is.
fn refusal<T>(result: Result<T>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("accepted"),
    }
}

#[test]
fn a_text_has_one_id_and_a_number_has_no_text() -> Result<()> {
    let mut names = IdNames::new();
    assert!(names.is_empty());
    let id = names.add("a/b.jpg")?;
    assert_eq!((id, names.add("a/b.jpg")?), (IdNames::id_of("a/b.jpg"), id));
    assert_ne!(id, IdNames::id_of("a/b.jp"));
    assert_eq!((names.text(id), names.text(7)), (Some("a/b.jpg"), None));
    assert_eq!(names.show(id).to_string(), "\"a/b.jpg\"");
    assert_eq!(names.show(7).to_string(), "7");
    assert_eq!(
        names.tell(format!("ids [7, {id}] of {id}x")),
        "ids [7, \"a/b.jpg\"] of \"a/b.jpg\"x"
    );

    // Another table's texts: added to a copy, and the first is as it was.
    let mut others = IdNames::new();
    let other = others.add("other")?;
    let mut both = names.clone();
    both.join(&others)?;
    assert_eq!((both.text(other), names.text(other)), (Some("other"), None));
    Ok(())
}

#[test]
fn numbers_come_before_texts_and_texts_go_by_their_letters() -> Result<()> {
    let mut names = IdNames::new();
    let mut ids = Vec::new();
    for text in ["10", "9", "b", "é", "a"] {
        ids.push(names.add(text)?);
    }
    // A class hierarchy numbers its groups down from here.
    ids.extend([u64::MAX - 1, 40, 5]);
    names.sort(&mut ids);
    let shown: Vec<String> = ids.iter().map(|&id| names.show(id).to_string()).collect();
    let group = (u64::MAX - 1).to_string();
    assert_eq!(
        shown,
        [
            "5", "40", "\"10\"", "\"9\"", "\"a\"", "\"b\"", "\"é\"", &group
        ]
    );
    Ok(())
}

#[test]
fn a_file_with_text_ids_is_read_and_written_back() -> Result<()> {
    let files = Files::new()?;
    let read = |name: &str| -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(files.path(name))?)?)
    };
    let gt = Dataset::load(&files.path("gt.json"))?;
    let dt = Predictions::load(&files.path("dt.json"))?;
    gt.save(&files.path("gt_copy.json"))?;
    dt.save(&files.path("dt_copy.json"))?;
    assert_eq!(Dataset::load(&files.path("gt_copy.json"))?, gt);
    assert_eq!(read("gt_copy.json")?["images"], read("gt.json")?["images"]);
    assert_eq!(Predictions::load(&files.path("dt_copy.json"))?, dt);
    assert_eq!(read("dt_copy.json")?[0]["image_id"], json!("image/001"));

    let first = gt.images()[0].id();
    assert_eq!(first, IdNames::id_of("image/001"));
    assert_eq!(gt.id_names().text(first), Some("image/001"));
    assert_eq!(gt.get(first).map(hotcoco::data::Image::id), Some(first));
    let part = serde_json::to_vec(&dt)?;
    assert_eq!(serde_json::from_slice::<Predictions>(&part)?, dt);

    // Where only a number will do, each kind is counted from 1 in its order.
    let numbered = gt.to_numbered_records();
    let ids = |records: &[Category]| records.iter().map(|c| c.id).collect::<Vec<_>>();
    assert_eq!(ids(&numbered.categories), [1, 2]);
    let original = Dataset::load(&fixtures_dir().join("gt.json"))?;
    assert_eq!(Dataset::from_records(numbered)?, original);
    Ok(())
}

#[test]
fn a_run_under_text_ids_is_the_run_under_numbers() -> Result<()> {
    let files = Files::new()?;
    let mut runs = Vec::new();
    for dir in [fixtures_dir(), files.dir.path().to_path_buf()] {
        let gt = Dataset::load(&dir.join("gt.json"))?;
        let dt = Predictions::load(&dir.join("dt.json"))?;
        // One shard an image, each through its bytes.
        let mut ev = evaluator()?;
        for position in 0..gt.len() {
            let part = gt.select_images(&[position])?;
            let id = part.images()[0].id();
            let on_it = |image: &Option<u64>| *image == Some(id);
            let rows: Vec<bool> = (0..dt.len())
                .map(|row| on_it(&dt.image_ids().map(|ids| ids[row])))
                .collect();
            let mut shard = evaluator()?;
            update(&mut shard, part, &dt.filter_rows(&rows)?)?;
            ev.merge(DetectionEval::from_bytes(&shard.to_bytes())?)?;
        }
        let mut whole = evaluator()?;
        update(&mut whole, gt, &dt)?;
        assert_eq!(ev.compute()?.metrics, whole.compute()?.metrics);
        runs.push(whole);
    }
    let [numbers, texts] = &runs[..] else {
        panic!("two runs");
    };
    assert_eq!(texts.compute()?.metrics, numbers.compute()?.metrics);

    let shown = |ev: &DetectionEval, ids: Vec<u64>| -> Vec<String> {
        ids.iter()
            .map(|&id| ev.id_names().show(id).to_string())
            .collect()
    };
    let matrix = texts.confusion_matrix(0.5, None, None)?;
    assert_eq!(
        matrix.matrix,
        numbers.confusion_matrix(0.5, None, None)?.matrix
    );
    assert_eq!(
        shown(texts, matrix.cat_ids),
        ["\"class/001\"", "\"class/002\""]
    );
    let found = texts.image_diagnostics(0.5, 0.5)?;
    let mut images = shown(texts, found.images.into_keys().collect());
    images.sort();
    assert_eq!(images, ["\"image/001\"", "\"image/002\"", "\"image/003\""]);
    let mut objects = shown(texts, found.annotations.gt_status.into_keys().collect());
    objects.sort();
    assert_eq!(objects[0], "\"annotation/001\"");
    Ok(())
}

#[test]
fn a_column_or_a_run_has_ids_of_one_kind() -> Result<()> {
    let mut names = IdNames::new();
    let one = names.add("1")?;
    let columns = |labels: Vec<u64>, images: Vec<u64>, names: &IdNames| {
        let n = labels.len();
        let columns = ObjectColumns::new(labels)
            .image_ids(images)
            .boxes(vec![[0.0, 0.0, 4.0, 4.0]; n], BoxFormat::Xywh)
            .scores(vec![0.5; n]);
        Predictions::from_columns(columns.id_names(names.clone()))
    };
    let message = refusal(columns(vec![1, one], vec![1, 1], &names));
    assert_eq!(
        message,
        "the labels are numbers and text, such as 1 and \"1\": use one or the other"
    );
    assert!(refusal(columns(vec![1, 1], vec![one, 2], &names)).starts_with("the image ids are"));

    // The ground truth numbers its images, and the predictions name them.
    let gt = || Dataset::load(&fixtures_dir().join("gt.json"));
    let mut ev = evaluator()?;
    let message = refusal(update(
        &mut ev,
        gt()?,
        &columns(vec![1], vec![one], &names)?,
    ));
    assert!(
        message.contains("the ground truth and the predictions"),
        "{message}"
    );
    update(&mut ev, gt()?, &columns(vec![1], vec![1], &IdNames::new())?)?;

    // And a later update, or a shard, names the images it numbered.
    let files = Files::new()?;
    let texts = || Dataset::load(&files.path("gt.json"));
    let none = columns(vec![], vec![], &IdNames::new())?;
    let message = refusal(update(&mut ev, texts()?, &none));
    assert!(message.contains("so far"), "{message}");
    let mut other = evaluator()?;
    update(&mut other, texts()?, &none)?;
    assert!(refusal(ev.merge(other)).contains("numbers and text"));
    Ok(())
}

#[test]
fn a_panoptic_loop_gives_back_the_texts_of_its_ids() -> Result<()> {
    let mut names = IdNames::new();
    let (image, class) = (names.add("one.png")?, names.add("person")?);
    let segment = |category_id| {
        [SegmentInfo {
            id: 1,
            category_id,
            area: None,
            bbox: None,
            iscrowd: false,
            segmentation: None,
        }]
    };
    let map = LabelMap::I32(Cow::Borrowed(&[1, 1, 0, 1]));
    let classes = vec![Category {
        id: class,
        name: "person".into(),
        ..Default::default()
    }];
    let mut ev = PanopticEval::with_categories(classes.clone()).with_id_names(names.clone());
    let segments = segment(class);
    let item = ImageUpdate::new(&map, &segments, &map, &segments)
        .image_id(image)
        .id_names(&names);
    ev.update_images(&[item])?;
    let restored = PanopticEval::from_bytes(&ev.to_bytes()?)?;
    let mut merged = PanopticEval::with_categories(classes).with_id_names(names.clone());
    merged.merge(restored)?;
    merged.run()?;
    let seen: Vec<_> = (merged.eval_imgs().iter())
        .map(|matches| merged.id_names().text(matches.image_id))
        .collect();
    assert_eq!(seen, [Some("one.png")]);

    let twice = refusal(ev.update_images(&[item, item]));
    assert!(twice.contains("\"one.png\""), "{twice}");
    let numbered = refusal(ev.update_images(&[item.image_id(3)]));
    assert!(numbered.contains("numbers and text"), "{numbered}");
    let stray = names.add("stray")?;
    let segments = segment(stray);
    let item = ImageUpdate::new(&map, &segments, &map, &segments)
        .image_id(image)
        .id_names(&names);
    match ev.update_images(&[item]) {
        Err(Error::UnknownCategoryIds(ids)) => assert_eq!(ids, [stray]),
        other => panic!("{other:?}"),
    }
    Ok(())
}
