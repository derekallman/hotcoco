//! Format converters to and from COCO: YOLO, Pascal VOC, CVAT, DOTA, and
//! Open Images CSV.
//!
//! Round trips are exact where the format can hold the data, VOC keeps its
//! 1-based inclusive convention, exporters refuse colliding file stems, and
//! malformed input is an error naming the file (and line, where there is one)
//! — never a smaller dataset.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;

use hotcoco::convert::{
    ConvertError, coco_to_cvat, coco_to_dota, coco_to_oid, coco_to_voc, coco_to_yolo, cvat_to_coco,
    dataset_to_oid, dota_to_coco, oid_results_to_anns, oid_to_coco, oid_to_dataset,
    oid_to_predictions, voc_to_coco, yolo_to_coco,
};
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};

use crate::support::{cat, img, oid_dims, write_csv};
use hotcoco::data::IdNames;

// ---------------------------------------------------------------------------
// COCO ↔ YOLO conversion tests
// ---------------------------------------------------------------------------

fn make_test_dataset_basic() -> Dataset {
    Dataset {
        info: None,
        images: vec![
            Image {
                id: 1,
                file_name: "img1.jpg".into(),
                width: 100,
                height: 200,
                ..Default::default()
            },
            Image {
                id: 2,
                file_name: "img2.jpg".into(),
                width: 400,
                height: 300,
                ..Default::default()
            },
        ],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some([10.0, 20.0, 30.0, 40.0]),
                area: Some(1200.0),
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 2,
                bbox: Some([50.0, 60.0, 20.0, 25.0]),
                area: Some(500.0),
                ..Default::default()
            },
            Annotation {
                id: 3,
                image_id: 2,
                category_id: 1,
                bbox: Some([0.0, 0.0, 200.0, 150.0]),
                area: Some(30000.0),
                ..Default::default()
            },
        ],
        categories: vec![
            Category {
                id: 1,
                name: "cat".into(),
                ..Default::default()
            },
            Category {
                id: 2,
                name: "dog".into(),
                ..Default::default()
            },
        ],
        licenses: vec![],
    }
}

/// Shared round-trip assertion for the converter tests: after export → import,
/// every annotation must come back with the same geometry, keyed by
/// (image, category name).
///
/// `img_key` normalizes image identity across formats — YOLO and DOTA
/// reconstruct file names from bare stems, so they compare by [`file_stem_key`];
/// the XML/CSV formats keep the full name ([`file_name_key`]). `geom` picks the
/// compared array (bbox, obb) and `tol` is one absolute tolerance per
/// component, because precision is format- and component-specific: VOC rounds
/// to integer pixels, CVAT prints 2 decimals, DOTA prints corners to 1 decimal
/// yet round-trips angles much tighter.
///
/// Assumes each (image, category) pair holds at most one annotation, which is
/// what the shared fixtures provide — with duplicates the sorted pairing would
/// be ambiguous.
fn assert_geometry_round_trip<const N: usize>(
    original: &Dataset,
    recovered: &Dataset,
    img_key: fn(&Image) -> String,
    geom: fn(&Annotation) -> [f64; N],
    tol: [f64; N],
) {
    assert_eq!(recovered.images.len(), original.images.len(), "image count");
    assert_eq!(
        recovered.annotations.len(),
        original.annotations.len(),
        "annotation count"
    );
    assert_eq!(
        recovered.categories.len(),
        original.categories.len(),
        "category count"
    );

    let keyed = |ds: &Dataset| -> Vec<(String, String, [f64; N])> {
        let cat_name: HashMap<u64, &str> = ds
            .categories
            .iter()
            .map(|c| (c.id, c.name.as_str()))
            .collect();
        let img_name: HashMap<u64, String> = ds.images.iter().map(|i| (i.id, img_key(i))).collect();
        let mut rows: Vec<(String, String, [f64; N])> = ds
            .annotations
            .iter()
            .map(|a| {
                (
                    img_name[&a.image_id].clone(),
                    cat_name[&a.category_id].to_string(),
                    geom(a),
                )
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        rows
    };

    for ((o_img, o_cat, o_geo), (r_img, r_cat, r_geo)) in
        keyed(original).iter().zip(keyed(recovered).iter())
    {
        assert_eq!(o_img, r_img, "image mismatch");
        assert_eq!(o_cat, r_cat, "category mismatch");
        for i in 0..N {
            assert!(
                (o_geo[i] - r_geo[i]).abs() <= tol[i],
                "geom[{i}] mismatch for {o_img}/{o_cat}: orig={} recovered={}",
                o_geo[i],
                r_geo[i]
            );
        }
    }
}

/// Image key for formats that reconstruct file names from bare stems.
fn file_stem_key(img: &Image) -> String {
    std::path::Path::new(&img.file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(img.file_name.as_str())
        .to_string()
}

/// Image key for formats that preserve the full file name.
fn file_name_key(img: &Image) -> String {
    img.file_name.clone()
}

fn bbox_of(a: &Annotation) -> [f64; 4] {
    a.bbox.expect("annotation should carry a bbox")
}

fn obb_of(a: &Annotation) -> [f64; 5] {
    *a.obb.as_deref().expect("annotation should carry an obb")
}

/// A one-image dataset with the given file name and simple bbox annotations.
fn one_image_dataset(file_name: &str, cats: &[&str], bboxes: &[(u64, [f64; 4])]) -> Dataset {
    Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: file_name.into(),
            width: 640,
            height: 480,
            ..Default::default()
        }],
        annotations: bboxes
            .iter()
            .enumerate()
            .map(|(i, &(cat_id, bbox))| Annotation {
                id: (i + 1) as u64,
                image_id: 1,
                category_id: cat_id,
                bbox: Some(bbox),
                area: Some(bbox[2] * bbox[3]),
                ..Default::default()
            })
            .collect(),
        categories: cats
            .iter()
            .enumerate()
            .map(|(i, name)| Category {
                id: (i + 1) as u64,
                name: (*name).into(),
                ..Default::default()
            })
            .collect(),
        licenses: vec![],
    }
}

// ── 1.4.1 hunt: XML text, truncated files, paths in I/O errors ──────────────

/// Names that need escaping in XML. quick-xml hands text over in pieces split
/// at each entity reference, and the readers kept the last piece: `salt &
/// pepper` came back from its own export as a new category `pepper`, with the
/// annotations moved onto it. `file_name` names a file only in VOC, which
/// writes one XML file per image, so that test passes one every OS allows: a
/// `"` is not a Windows file name character.
fn awkward_names(file_name: &str) -> Dataset {
    one_image_dataset(
        file_name,
        &["salt & pepper", "a<b"],
        &[(1, [10.0, 20.0, 30.0, 40.0]), (2, [50.0, 60.0, 30.0, 40.0])],
    )
}

fn names_and_labels(ds: &Dataset) -> (String, Vec<String>, Vec<u64>) {
    (
        ds.images[0].file_name.clone(),
        ds.categories.iter().map(|c| c.name.clone()).collect(),
        ds.annotations.iter().map(|a| a.category_id).collect(),
    )
}

/// A `w × h` grayscale PNG, the way the semantic family's PNG reader is fed.
fn write_png(path: &std::path::Path, w: u32, h: u32) {
    let file = std::fs::File::create(path).expect("create png");
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().expect("png header");
    writer
        .write_image_data(&vec![0; (w * h) as usize])
        .expect("png data");
}

// ── VOC ──────────────────────────────────────────────────────────────────────

/// Write one VOC annotation file whose single `<object>` body is `object_body`.
fn voc_with_object(object_body: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("a.xml"),
        format!(
            "<annotation><filename>a.jpg</filename>\
             <size><width>640</width><height>480</height></size>\
             <object>{object_body}</object></annotation>"
        ),
    )
    .expect("write xml");
    dir
}

fn assert_voc_parse_error(object_body: &str, needle: &str) {
    let dir = voc_with_object(object_body);
    match voc_to_coco(dir.path()) {
        Err(ConvertError::ParseError(msg)) => {
            assert!(msg.contains(needle), "expected `{needle}` in: {msg}");
            assert!(msg.contains("a.xml"), "error must name the file: {msg}");
        }
        Ok(ds) => panic!(
            "expected a parse error, got bboxes {:?}",
            ds.annotations.iter().map(|a| a.bbox).collect::<Vec<_>>()
        ),
        Err(other) => panic!("expected ParseError, got {other:?}"),
    }
}

#[test]
fn test_coco_to_yolo_basic() {
    let dataset = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    assert_eq!(stats.images, 2);
    assert_eq!(stats.annotations, 3);
    assert_eq!(stats.skipped_crowd, 0);
    assert_eq!(stats.skipped_no_bbox, 0);

    // data.yaml: assert the category names by parsing with the crate's own
    // reader rather than string-matching one legal spelling of the YAML —
    // `names:` may be written flow or block style and both must read back.
    let yaml = std::fs::read_to_string(dir.path().join("data.yaml")).expect("data.yaml");
    assert!(yaml.contains("nc: 2"), "yaml: {yaml}");
    let dims: HashMap<String, (u32, u32)> = [
        ("img1".to_string(), (100u32, 200u32)),
        ("img2".to_string(), (400u32, 300u32)),
    ]
    .into_iter()
    .collect();
    let parsed = yolo_to_coco(dir.path(), &dims).expect("re-import of our own export");
    let names: Vec<&str> = parsed.categories.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["cat", "dog"], "yaml was: {yaml}");

    // img1.txt: 2 annotations
    let txt1 = std::fs::read_to_string(dir.path().join("img1.txt")).expect("img1.txt");
    let lines1: Vec<&str> = txt1.lines().collect();
    assert_eq!(lines1.len(), 2, "img1.txt should have 2 lines");

    // img2.txt: 1 annotation
    let txt2 = std::fs::read_to_string(dir.path().join("img2.txt")).expect("img2.txt");
    let lines2: Vec<&str> = txt2.lines().collect();
    assert_eq!(lines2.len(), 1, "img2.txt should have 1 line");

    // Spot-check: ann id=1, bbox=[10,20,30,40], img width=100, height=200
    // cx = (10+15)/100 = 0.25, cy = (20+20)/200 = 0.2, w=0.3, h=0.2, class=0
    let first_line = lines1[0];
    let parts: Vec<f64> = first_line
        .split_whitespace()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    assert!((parts[0] - 0.25).abs() < 1e-5, "cx mismatch: {}", parts[0]);
    assert!((parts[1] - 0.2).abs() < 1e-5, "cy mismatch: {}", parts[1]);
    assert!((parts[2] - 0.3).abs() < 1e-5, "nw mismatch: {}", parts[2]);
    assert!((parts[3] - 0.2).abs() < 1e-5, "nh mismatch: {}", parts[3]);
}

#[test]
fn test_coco_to_yolo_category_remapping() {
    // COCO cat IDs {1, 3, 7} → YOLO class IDs {0, 1, 2} after sorting by ID
    let dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "img.jpg".into(),
            width: 200,
            height: 200,
            ..Default::default()
        }],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 7,
                bbox: Some([10.0, 10.0, 40.0, 40.0]),
                area: Some(1600.0),
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 3,
                bbox: Some([60.0, 60.0, 20.0, 20.0]),
                area: Some(400.0),
                ..Default::default()
            },
        ],
        // Unsorted in dataset; coco_to_yolo must sort by ID
        categories: vec![
            Category {
                id: 7,
                name: "bird".into(),
                ..Default::default()
            },
            Category {
                id: 1,
                name: "cat".into(),
                ..Default::default()
            },
            Category {
                id: 3,
                name: "dog".into(),
                ..Default::default()
            },
        ],
        licenses: vec![],
    };

    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    // Sorted order: cat(1), dog(3), bird(7) — asserted through the crate's own
    // data.yaml reader, so the assertion survives a formatting change.
    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (200u32, 200u32))]
        .into_iter()
        .collect();
    let parsed = yolo_to_coco(dir.path(), &dims).expect("re-import of our own export");
    let names: Vec<&str> = parsed.categories.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["cat", "dog", "bird"]);

    let txt = std::fs::read_to_string(dir.path().join("img.txt")).expect("img.txt");
    let lines: Vec<&str> = txt.lines().collect();
    assert_eq!(lines.len(), 2);

    // category_id=7 → class_idx=2 (sorted: cat→0, dog→1, bird→2)
    let class0: usize = lines[0].split_whitespace().next().unwrap().parse().unwrap();
    assert_eq!(
        class0, 2,
        "cat_id=7 should map to class_idx=2, got {class0}"
    );

    // category_id=3 → class_idx=1
    let class1: usize = lines[1].split_whitespace().next().unwrap().parse().unwrap();
    assert_eq!(
        class1, 1,
        "cat_id=3 should map to class_idx=1, got {class1}"
    );
}

#[test]
fn test_coco_to_yolo_crowd_skipped() {
    let dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "img.jpg".into(),
            width: 100,
            height: 100,
            ..Default::default()
        }],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some([10.0, 10.0, 20.0, 20.0]),
                area: Some(400.0),
                iscrowd: true, // should be skipped
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 1,
                bbox: Some([50.0, 50.0, 20.0, 20.0]),
                area: Some(400.0),
                ..Default::default()
            },
        ],
        categories: vec![Category {
            id: 1,
            name: "thing".into(),
            ..Default::default()
        }],
        licenses: vec![],
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    assert_eq!(stats.skipped_crowd, 1);
    assert_eq!(stats.annotations, 1);

    let txt = std::fs::read_to_string(dir.path().join("img.txt")).expect("img.txt");
    assert_eq!(txt.lines().count(), 1, "only one non-crowd annotation");
}

#[test]
fn test_coco_to_yolo_missing_bbox() {
    let dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "img.jpg".into(),
            width: 100,
            height: 100,
            ..Default::default()
        }],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: None, // no bbox — should be skipped
                area: Some(400.0),
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 1,
                bbox: Some([50.0, 50.0, 20.0, 20.0]),
                area: Some(400.0),
                ..Default::default()
            },
        ],
        categories: vec![Category {
            id: 1,
            name: "thing".into(),
            ..Default::default()
        }],
        licenses: vec![],
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    assert_eq!(stats.skipped_no_bbox, 1);
    assert_eq!(stats.annotations, 1);
}

#[test]
fn test_coco_to_yolo_empty_image() {
    // Image with no annotations → empty .txt must still be created
    let dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "empty.jpg".into(),
            width: 640,
            height: 480,
            ..Default::default()
        }],
        annotations: vec![],
        categories: vec![Category {
            id: 1,
            name: "thing".into(),
            ..Default::default()
        }],
        licenses: vec![],
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    assert_eq!(stats.images, 1);
    assert_eq!(stats.annotations, 0);

    let txt_path = dir.path().join("empty.txt");
    assert!(txt_path.exists(), "empty.txt should be created");
    let content = std::fs::read_to_string(&txt_path).expect("empty.txt");
    assert!(content.is_empty(), "empty.txt should have no content");
}

#[test]
fn test_yolo_to_coco_basic() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Write data.yaml
    std::fs::write(dir.path().join("data.yaml"), "nc: 2\nnames: [cat, dog]\n")
        .expect("write data.yaml");

    // Write label files
    std::fs::write(
        dir.path().join("img1.txt"),
        "0 0.250000 0.200000 0.300000 0.200000\n1 0.700000 0.725000 0.200000 0.250000\n",
    )
    .expect("write img1.txt");
    std::fs::write(
        dir.path().join("img2.txt"),
        "0 0.250000 0.250000 0.500000 0.500000\n",
    )
    .expect("write img2.txt");

    let dims: HashMap<String, (u32, u32)> = [
        ("img1".to_string(), (100u32, 200u32)),
        ("img2".to_string(), (400u32, 300u32)),
    ]
    .into_iter()
    .collect();

    let dataset = yolo_to_coco(dir.path(), &dims).expect("yolo_to_coco");

    assert_eq!(dataset.images.len(), 2);
    assert_eq!(dataset.annotations.len(), 3);
    assert_eq!(dataset.categories.len(), 2);

    // Categories: id=1→cat, id=2→dog
    assert_eq!(dataset.categories[0].id, 1);
    assert_eq!(dataset.categories[0].name, "cat");
    assert_eq!(dataset.categories[1].id, 2);
    assert_eq!(dataset.categories[1].name, "dog");

    // Find the img1 image and check dims
    let img1 = dataset
        .images
        .iter()
        .find(|i| i.file_name == "img1")
        .unwrap();
    assert_eq!(img1.width, 100);
    assert_eq!(img1.height, 200);

    // Check bbox reconstruction for first annotation of img1:
    // YOLO: class=0, cx=0.25, cy=0.2, w=0.3, h=0.2; image 100×200
    // COCO: x=(0.25-0.15)*100=10, y=(0.2-0.2)*200=0... wait let me recalculate
    // cx=0.25 → x = (0.25 - 0.3/2)*100 = (0.25-0.15)*100 = 10
    // cy=0.20 → y = (0.20 - 0.2/2)*200 = (0.20-0.10)*200 = 20
    // bw = 0.3*100 = 30, bh = 0.2*200 = 40
    let ann = dataset
        .annotations
        .iter()
        .find(|a| a.image_id == img1.id && a.category_id == 1)
        .unwrap();
    let bbox = ann.bbox.unwrap();
    assert!((bbox[0] - 10.0).abs() < 1e-4, "x: {}", bbox[0]);
    assert!((bbox[1] - 20.0).abs() < 1e-4, "y: {}", bbox[1]);
    assert!((bbox[2] - 30.0).abs() < 1e-4, "w: {}", bbox[2]);
    assert!((bbox[3] - 40.0).abs() < 1e-4, "h: {}", bbox[3]);
}

#[test]
fn test_yolo_round_trip() {
    let original = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");

    // COCO → YOLO
    coco_to_yolo(&original, dir.path()).expect("coco_to_yolo");

    // Build image_dims from original dataset for the round-trip
    let dims: HashMap<String, (u32, u32)> = original
        .images
        .iter()
        .map(|img| {
            let stem = std::path::Path::new(&img.file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(img.file_name.as_str())
                .to_string();
            (stem, (img.width, img.height))
        })
        .collect();

    // YOLO → COCO
    let recovered = yolo_to_coco(dir.path(), &dims).expect("yolo_to_coco");

    // YOLO reconstructs file names from bare stems; 6-decimal normalized
    // coordinates round-trip within 1e-4 of a pixel here.
    assert_geometry_round_trip(&original, &recovered, file_stem_key, bbox_of, [1e-4; 4]);
}

// ── VOC conversion tests ─────────────────────────────────────────────────────

#[test]
fn test_coco_to_voc_basic() {
    let dataset = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");

    assert_eq!(stats.images, 2);
    assert_eq!(stats.annotations, 3);
    assert_eq!(stats.crowd_as_difficult, 0);
    assert_eq!(stats.skipped_no_bbox, 0);

    // Annotations/ directory should exist
    let ann_dir = dir.path().join("Annotations");
    assert!(ann_dir.is_dir(), "Annotations/ directory should exist");

    // labels.txt should list categories sorted by COCO ID
    let labels = std::fs::read_to_string(dir.path().join("labels.txt")).expect("labels.txt");
    assert_eq!(labels.trim(), "cat\ndog");

    // img1.xml should exist with 2 objects
    let xml1 = std::fs::read_to_string(ann_dir.join("img1.xml")).expect("img1.xml");
    assert!(xml1.contains("<filename>img1.jpg</filename>"), "filename");
    assert!(xml1.contains("<width>100</width>"), "width");
    assert!(xml1.contains("<height>200</height>"), "height");

    // Spot-check first annotation: bbox=[10,20,30,40] under the VOC 1-based
    // inclusive convention → xmin=11, ymin=21, xmax=40, ymax=60
    assert!(xml1.contains("<xmin>11</xmin>"), "xmin");
    assert!(xml1.contains("<ymin>21</ymin>"), "ymin");
    assert!(xml1.contains("<xmax>40</xmax>"), "xmax");
    assert!(xml1.contains("<ymax>60</ymax>"), "ymax");
    assert!(xml1.contains("<name>cat</name>"), "cat object");
    assert!(xml1.contains("<name>dog</name>"), "dog object");

    // img2.xml should have 1 object
    let xml2 = std::fs::read_to_string(ann_dir.join("img2.xml")).expect("img2.xml");
    assert!(xml2.contains("<name>cat</name>"), "cat object in img2");
    // bbox=[0,0,200,150] → xmin=0, ymin=0, xmax=200, ymax=150
    assert!(xml2.contains("<xmax>200</xmax>"), "xmax img2");
    assert!(xml2.contains("<ymax>150</ymax>"), "ymax img2");
}

/// A VOC2012 `<part>` describes a sub-region of its object — a person's head,
/// hand, or foot. Its `<name>` and `<bndbox>` belong to the part, and neither may
/// reach the object being built.
///
/// The `<part>` always follows the object's own `<bndbox>` in VOC2012, so a
/// parser that skips `<name>` but not `<bndbox>` reports the *last part's* box as
/// the person's — silently, on the single most common class in the dataset.
#[test]
fn test_voc_part_elements_do_not_overwrite_the_object() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ann_dir = dir.path().join("Annotations");
    std::fs::create_dir_all(&ann_dir).expect("mkdir");

    let xml = r"<annotation>
  <filename>person.jpg</filename>
  <size>
    <width>640</width>
    <height>480</height>
  </size>
  <object>
    <name>person</name>
    <bndbox>
      <xmin>100</xmin>
      <ymin>50</ymin>
      <xmax>300</xmax>
      <ymax>400</ymax>
    </bndbox>
    <part>
      <name>head</name>
      <bndbox>
        <xmin>150</xmin>
        <ymin>60</ymin>
        <xmax>220</xmax>
        <ymax>130</ymax>
      </bndbox>
    </part>
    <part>
      <name>foot</name>
      <bndbox>
        <xmin>110</xmin>
        <ymin>360</ymin>
        <xmax>180</xmax>
        <ymax>400</ymax>
      </bndbox>
    </part>
  </object>
</annotation>";
    std::fs::write(ann_dir.join("person.xml"), xml).expect("write xml");

    let dataset = voc_to_coco(dir.path()).expect("voc_to_coco");

    // Parts are not objects.
    assert_eq!(
        dataset.categories.len(),
        1,
        "only `person` is an object; `head` and `foot` are parts. Got: {:?}",
        dataset
            .categories
            .iter()
            .map(|c| &c.name)
            .collect::<Vec<_>>()
    );
    assert_eq!(dataset.categories[0].name, "person");
    assert_eq!(dataset.annotations.len(), 1);

    // xmin=100, ymin=50, xmax=300, ymax=400 → 1-based inclusive VOC coords
    // become [99, 49, 201, 351].
    assert_eq!(
        dataset.annotations[0].bbox,
        Some([99.0, 49.0, 201.0, 351.0]),
        "the person's own box, not the last part's"
    );
}

#[test]
fn test_voc_to_coco_basic() {
    // Write a known VOC XML and parse it back
    let dir = tempfile::tempdir().expect("tempdir");
    let ann_dir = dir.path().join("Annotations");
    std::fs::create_dir_all(&ann_dir).expect("mkdir");

    let xml = r"<annotation>
  <folder>Annotations</folder>
  <filename>test.jpg</filename>
  <size>
    <width>640</width>
    <height>480</height>
    <depth>3</depth>
  </size>
  <segmented>0</segmented>
  <object>
    <name>person</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox>
      <xmin>100</xmin>
      <ymin>50</ymin>
      <xmax>300</xmax>
      <ymax>400</ymax>
    </bndbox>
  </object>
  <object>
    <name>car</name>
    <pose>Left</pose>
    <truncated>1</truncated>
    <difficult>1</difficult>
    <bndbox>
      <xmin>400</xmin>
      <ymin>200</ymin>
      <xmax>600</xmax>
      <ymax>450</ymax>
    </bndbox>
  </object>
</annotation>";
    std::fs::write(ann_dir.join("test.xml"), xml).expect("write xml");

    let dataset = voc_to_coco(dir.path()).expect("voc_to_coco");

    assert_eq!(dataset.images.len(), 1);
    assert_eq!(dataset.images[0].file_name, "test.jpg");
    assert_eq!(dataset.images[0].width, 640);
    assert_eq!(dataset.images[0].height, 480);

    assert_eq!(dataset.annotations.len(), 2);
    // Categories sorted alphabetically: car=1, person=2
    assert_eq!(dataset.categories.len(), 2);
    assert_eq!(dataset.categories[0].name, "car");
    assert_eq!(dataset.categories[1].name, "person");

    // person: xmin=100, ymin=50, xmax=300, ymax=400 → 1-based inclusive VOC
    // coords become bbox=[99, 49, 201, 351]
    let person_ann = dataset
        .annotations
        .iter()
        .find(|a| {
            a.category_id
                == dataset
                    .categories
                    .iter()
                    .find(|c| c.name == "person")
                    .unwrap()
                    .id
        })
        .expect("person annotation");
    let bbox = person_ann.bbox.unwrap();
    assert_eq!(bbox, [99.0, 49.0, 201.0, 351.0]);

    // car: xmin=400, ymin=200, xmax=600, ymax=450 → bbox=[399, 199, 201, 251]
    let car_ann = dataset
        .annotations
        .iter()
        .find(|a| {
            a.category_id
                == dataset
                    .categories
                    .iter()
                    .find(|c| c.name == "car")
                    .unwrap()
                    .id
        })
        .expect("car annotation");
    let bbox = car_ann.bbox.unwrap();
    assert_eq!(bbox, [399.0, 199.0, 201.0, 251.0]);

    // <difficult> imports to iscrowd, the inverse of the export mapping
    assert!(!person_ann.iscrowd, "difficult=0 → iscrowd=false");
    assert!(car_ann.iscrowd, "difficult=1 → iscrowd=true");
}

#[test]
fn test_voc_round_trip() {
    let original = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");

    // COCO → VOC
    coco_to_voc(&original, dir.path()).expect("coco_to_voc");

    // VOC → COCO. VOC uses integer coords, so the tolerance is 1.0 pixel.
    let recovered = voc_to_coco(dir.path()).expect("voc_to_coco");
    assert_geometry_round_trip(&original, &recovered, file_name_key, bbox_of, [1.0; 4]);
}

#[test]
fn test_coco_to_voc_crowd_as_difficult() {
    let dataset = Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "img.jpg".into(),
            width: 100,
            height: 100,
            ..Default::default()
        }],
        annotations: vec![
            Annotation {
                id: 1,
                image_id: 1,
                category_id: 1,
                bbox: Some([10.0, 20.0, 30.0, 40.0]),
                area: Some(1200.0),
                iscrowd: true,
                ..Default::default()
            },
            Annotation {
                id: 2,
                image_id: 1,
                category_id: 1,
                bbox: Some([50.0, 60.0, 10.0, 10.0]),
                area: Some(100.0),
                ..Default::default()
            },
        ],
        categories: vec![Category {
            id: 1,
            name: "thing".into(),
            ..Default::default()
        }],
        licenses: vec![],
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let stats = coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");

    assert_eq!(stats.annotations, 2, "both annotations should be written");
    assert_eq!(stats.crowd_as_difficult, 1, "one crowd annotation");

    let xml = std::fs::read_to_string(dir.path().join("Annotations/img.xml")).expect("img.xml");
    // The crowd annotation should have <difficult>1</difficult>
    assert!(
        xml.contains("<difficult>1</difficult>"),
        "crowd → difficult=1"
    );
    assert!(
        xml.contains("<difficult>0</difficult>"),
        "non-crowd → difficult=0"
    );
}

#[test]
fn test_voc_labels_txt_ordering() {
    // When labels.txt is present, it should determine category ordering
    let dir = tempfile::tempdir().expect("tempdir");
    let ann_dir = dir.path().join("Annotations");
    std::fs::create_dir_all(&ann_dir).expect("mkdir");

    // Write labels.txt with non-alphabetical order
    std::fs::write(dir.path().join("labels.txt"), "zebra\napple\n").expect("labels.txt");

    let xml = r"<annotation>
  <filename>img.jpg</filename>
  <size><width>100</width><height>100</height><depth>3</depth></size>
  <object>
    <name>apple</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
  </object>
  <object>
    <name>zebra</name>
    <bndbox><xmin>50</xmin><ymin>50</ymin><xmax>100</xmax><ymax>100</ymax></bndbox>
  </object>
</annotation>";
    std::fs::write(ann_dir.join("img.xml"), xml).expect("write xml");

    let dataset = voc_to_coco(dir.path()).expect("voc_to_coco");

    // labels.txt ordering: zebra=1, apple=2
    assert_eq!(dataset.categories[0].name, "zebra");
    assert_eq!(dataset.categories[0].id, 1);
    assert_eq!(dataset.categories[1].name, "apple");
    assert_eq!(dataset.categories[1].id, 2);
}

// ── CVAT conversion tests ────────────────────────────────────────────────────

#[test]
fn test_coco_to_cvat_basic() {
    let dataset = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("annotations.xml");
    let stats = coco_to_cvat(&dataset, &out).expect("coco_to_cvat");

    assert_eq!(stats.images, 2);
    assert_eq!(stats.boxes, 3);
    assert_eq!(stats.polygons, 0);
    assert_eq!(stats.skipped_no_geometry, 0);

    let xml = std::fs::read_to_string(&out).expect("read xml");
    assert!(xml.contains("<version>1.1</version>"), "version");
    assert!(xml.contains("<name>cat</name>"), "cat label");
    assert!(xml.contains("<name>dog</name>"), "dog label");
    assert!(xml.contains("name=\"img1.jpg\""), "image name");
    // ann id=1: bbox=[10,20,30,40] → xtl=10, ytl=20, xbr=40, ybr=60
    assert!(xml.contains("xtl=\"10.00\""), "xtl");
    assert!(xml.contains("ytl=\"20.00\""), "ytl");
    assert!(xml.contains("xbr=\"40.00\""), "xbr");
    assert!(xml.contains("ybr=\"60.00\""), "ybr");
}

#[test]
fn test_cvat_to_coco_basic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta>
    <task>
      <labels>
        <label><name>person</name></label>
        <label><name>car</name></label>
      </labels>
    </task>
  </meta>
  <image id="0" name="test.jpg" width="640" height="480">
    <box label="person" xtl="100" ytl="50" xbr="300" ybr="400" occluded="0"/>
    <box label="car" xtl="400" ytl="200" xbr="600" ybr="450" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let (dataset, stats) = cvat_to_coco(&xml_path).expect("cvat_to_coco");
    assert_eq!(stats.images, 1);
    assert_eq!(stats.boxes, 2);

    assert_eq!(dataset.images.len(), 1);
    assert_eq!(dataset.images[0].file_name, "test.jpg");
    assert_eq!(dataset.images[0].width, 640);
    assert_eq!(dataset.images[0].height, 480);

    assert_eq!(dataset.annotations.len(), 2);
    // Categories from meta: person=1, car=2 (meta ordering preserved)
    assert_eq!(dataset.categories[0].name, "person");
    assert_eq!(dataset.categories[1].name, "car");

    // person: xtl=100, ytl=50, xbr=300, ybr=400 → bbox=[100, 50, 200, 350]
    let person_cat = dataset
        .categories
        .iter()
        .find(|c| c.name == "person")
        .unwrap();
    let person_ann = dataset
        .annotations
        .iter()
        .find(|a| a.category_id == person_cat.id)
        .expect("person annotation");
    let bbox = person_ann.bbox.unwrap();
    assert_eq!(bbox, [100.0, 50.0, 200.0, 350.0]);
}

#[test]
fn test_cvat_round_trip_boxes() {
    let original = make_test_dataset_basic();
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("output.xml");

    coco_to_cvat(&original, &xml_path).expect("coco_to_cvat");
    let (recovered, _stats) = cvat_to_coco(&xml_path).expect("cvat_to_coco");

    // CVAT prints float coords to 2 decimals — round-trip within 0.01.
    assert_geometry_round_trip(&original, &recovered, file_name_key, bbox_of, [0.01; 4]);
}

#[test]
fn test_cvat_polygons() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("poly.xml");
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><labels><label><name>shape</name></label></labels></task></meta>
  <image id="0" name="img.jpg" width="100" height="100">
    <polygon label="shape" points="10.0,20.0;50.0,20.0;50.0,80.0;10.0,80.0" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let (dataset, _stats) = cvat_to_coco(&xml_path).expect("cvat_to_coco");
    assert_eq!(dataset.annotations.len(), 1);

    let ann = &dataset.annotations[0];
    // bbox should be [10, 20, 40, 60]
    let bbox = ann.bbox.unwrap();
    assert!((bbox[0] - 10.0).abs() < 1e-6, "x");
    assert!((bbox[1] - 20.0).abs() < 1e-6, "y");
    assert!((bbox[2] - 40.0).abs() < 1e-6, "w");
    assert!((bbox[3] - 60.0).abs() < 1e-6, "h");

    // area via shoelace: 40 * 60 = 2400
    assert!((ann.area.unwrap() - 2400.0).abs() < 1e-6, "area");

    // segmentation should be a polygon
    match &ann.segmentation {
        Some(hotcoco::types::Segmentation::Polygon(polys)) => {
            assert_eq!(polys.len(), 1);
            assert_eq!(
                polys[0],
                vec![10.0, 20.0, 50.0, 20.0, 50.0, 80.0, 10.0, 80.0]
            );
        }
        other => panic!("expected Polygon segmentation, got: {other:?}"),
    }
}

#[test]
fn test_cvat_skips_unsupported() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("mixed.xml");
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><labels><label><name>thing</name></label></labels></task></meta>
  <image id="0" name="img.jpg" width="100" height="100">
    <box label="thing" xtl="10" ytl="10" xbr="50" ybr="50" occluded="0"/>
    <polyline label="thing" points="10,10;50,50" occluded="0"/>
    <points label="thing" points="25,25" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let (dataset, stats) = cvat_to_coco(&xml_path).expect("cvat_to_coco");
    // Only the box should be imported; polyline and points are unsupported
    // shape kinds — skipped and counted.
    assert_eq!(dataset.annotations.len(), 1);
    assert_eq!(stats.skipped_unsupported, 2);
    assert_eq!(
        dataset.annotations[0].bbox.unwrap(),
        [10.0, 10.0, 40.0, 40.0]
    );
}

#[test]
fn test_dota_round_trip_integration() {
    let dataset = Dataset {
        info: None,
        images: vec![img(1)],
        annotations: vec![Annotation {
            id: 1,
            image_id: 1,
            category_id: 1,
            bbox: Some([90.0, 90.0, 220.0, 120.0]),
            area: Some(20000.0),
            obb: Some(Box::new([200.0, 150.0, 200.0, 100.0, 0.0])),
            ..Default::default()
        }],
        categories: vec![cat(1, "vehicle")],
        licenses: vec![],
    };

    let tmp = tempfile::TempDir::new().unwrap();
    let label_dir = tmp.path().join("labels");

    // Export COCO → DOTA
    let stats = coco_to_dota(&dataset, &label_dir).unwrap();
    assert_eq!(stats.images, 1);
    assert_eq!(stats.annotations, 1);

    // Import DOTA → COCO
    let mut dims = HashMap::new();
    dims.insert("obb_test".into(), (800u32, 600u32));
    let result = dota_to_coco(&label_dir, None, &dims).unwrap();

    assert_eq!(result.categories[0].name, "vehicle");

    // DOTA reconstructs file names from stems and prints corners to 1 decimal
    // place (0.2 tolerance on center/extent); the recovered angle is far
    // tighter than the coordinate rounding.
    assert_geometry_round_trip(
        &dataset,
        &result,
        file_stem_key,
        obb_of,
        [0.2, 0.2, 0.2, 0.2, 0.01],
    );
}

#[test]
fn test_oid_to_coco_column_order() {
    // Open Images orders columns XMin,XMax,YMin,YMax — XMax before YMin. Every
    // number below is distinct so a transposed read cannot coincidentally pass.
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\n\
         abc123,/m/01,0.1,0.5,0.3,0.4,0\n",
    );

    let dims = oid_dims(&[("abc123", (1000, 500))]);
    let ds = oid_to_coco(&csv, None, &dims).expect("oid_to_coco");

    assert_eq!(ds.images.len(), 1);
    assert_eq!(ds.annotations.len(), 1);
    let bbox = ds.annotations[0].bbox.expect("bbox");
    // x = 0.1*1000, y = 0.3*500, w = (0.5-0.1)*1000, h = (0.4-0.3)*500
    assert!((bbox[0] - 100.0).abs() < 1e-6, "x: {}", bbox[0]);
    assert!((bbox[1] - 150.0).abs() < 1e-6, "y: {}", bbox[1]);
    assert!((bbox[2] - 400.0).abs() < 1e-6, "w: {}", bbox[2]);
    assert!((bbox[3] - 50.0).abs() < 1e-6, "h: {}", bbox[3]);
}

#[test]
fn test_oid_header_drives_parsing_not_position() {
    // The same row under the full V6 layout and under a deliberately shuffled
    // header must produce identical boxes. This is the guard that makes the
    // XMin,XMax,YMin,YMax ordering trap unreachable.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dims = oid_dims(&[("abc123", (1000, 500))]);

    let v6 = write_csv(
        tmp.path(),
        "v6.csv",
        "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,\
         IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n\
         abc123,xclick,/m/01,1,0.1,0.5,0.3,0.4,0,0,0,0,0\n",
    );
    let shuffled = write_csv(
        tmp.path(),
        "shuffled.csv",
        "IsGroupOf,YMax,LabelName,XMin,ImageID,YMin,XMax\n\
         0,0.4,/m/01,0.1,abc123,0.3,0.5\n",
    );

    let a = oid_to_coco(&v6, None, &dims).expect("v6");
    let b = oid_to_coco(&shuffled, None, &dims).expect("shuffled");
    assert_eq!(a.annotations[0].bbox, b.annotations[0].bbox);

    // The V6 `Confidence` column is ground-truth provenance, always 1 — it must
    // not be mistaken for a detection score.
    assert_eq!(a.annotations[0].score, None);
}

#[test]
fn test_oid_missing_required_column_errors() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "bad.csv",
        "ImageID,LabelName,XMin,YMin,YMax\nabc,/m/01,0.1,0.3,0.4\n",
    );
    let err = oid_to_coco(&csv, None, &HashMap::new()).expect_err("must reject missing XMax");
    assert!(err.to_string().contains("xmax"), "error was: {err}");
}

#[test]
fn test_oid_group_of_becomes_is_group_of() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\n\
         img1,/m/01,0.0,0.5,0.0,0.5,1\n\
         img1,/m/01,0.5,1.0,0.5,1.0,0\n",
    );

    let ds = oid_to_coco(&csv, None, &HashMap::new()).expect("oid_to_coco");
    assert_eq!(ds.annotations[0].is_group_of, Some(true));
    assert_eq!(ds.annotations[1].is_group_of, Some(false));
    // group-of is Open Images' own flag, distinct from COCO's iscrowd.
    assert!(!ds.annotations[0].iscrowd);
}

#[test]
fn test_oid_class_descriptions_resolve_mids() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax\nimg1,/m/0cmf2,0.1,0.2,0.1,0.2\n",
    );
    // Headerless, and one name carries a comma inside quotes.
    let desc = write_csv(
        tmp.path(),
        "class-descriptions-boxable.csv",
        "/m/0cmf2,Beer\n/m/0dv5r,\"Camera, still\"\n",
    );

    let ds = oid_to_coco(&csv, Some(&desc), &HashMap::new()).expect("oid_to_coco");
    assert_eq!(ds.categories.len(), 1);
    assert_eq!(ds.categories[0].name, "Beer");

    // Without the map, the MID stands in as the name.
    let plain = oid_to_coco(&csv, None, &HashMap::new()).expect("oid_to_coco");
    assert_eq!(plain.categories[0].name, "/m/0cmf2");
}

#[test]
fn test_oid_without_dims_keeps_normalized_coords() {
    // No image sizes available: boxes stay in [0,1] against a 1x1 image. IoU and
    // IoA are ratios of areas scaled identically on both axes, so Open Images AP
    // is unchanged — only absolute areas lose meaning.
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax\nimg1,/m/01,0.25,0.75,0.25,0.75\n",
    );

    let ds = oid_to_coco(&csv, None, &HashMap::new()).expect("oid_to_coco");
    assert_eq!(ds.images[0].width, 1);
    assert_eq!(ds.images[0].height, 1);
    let bbox = ds.annotations[0].bbox.expect("bbox");
    assert!((bbox[2] - 0.5).abs() < 1e-9, "w: {}", bbox[2]);
    assert!((bbox[3] - 0.5).abs() < 1e-9, "h: {}", bbox[3]);
}

#[test]
fn test_oid_ids_are_deterministic() {
    // IDs come from sorted distinct values, not file order, so two orderings of
    // the same rows produce the same dataset.
    let tmp = tempfile::tempdir().expect("tempdir");
    let header = "ImageID,LabelName,XMin,XMax,YMin,YMax\n";
    let row_a = "aaa,/m/02,0.1,0.2,0.1,0.2\n";
    let row_b = "bbb,/m/01,0.3,0.4,0.3,0.4\n";

    let fwd = write_csv(tmp.path(), "fwd.csv", &format!("{header}{row_a}{row_b}"));
    let rev = write_csv(tmp.path(), "rev.csv", &format!("{header}{row_b}{row_a}"));

    let a = oid_to_coco(&fwd, None, &HashMap::new()).expect("fwd");
    let b = oid_to_coco(&rev, None, &HashMap::new()).expect("rev");

    let names = |ds: &hotcoco::Dataset| -> Vec<(u64, String)> {
        ds.categories
            .iter()
            .map(|c| (c.id, c.name.clone()))
            .collect()
    };
    assert_eq!(names(&a), names(&b));
    let files = |ds: &hotcoco::Dataset| -> Vec<(u64, String)> {
        ds.images
            .iter()
            .map(|i| (i.id, i.file_name.clone()))
            .collect()
    };
    assert_eq!(files(&a), files(&b));
}

#[test]
fn test_oid_round_trip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\n\
         img1,/m/01,0.100000,0.500000,0.300000,0.400000,1\n\
         img2,/m/02,0.200000,0.600000,0.100000,0.900000,0\n",
    );
    let dims = oid_dims(&[("img1", (1000, 500)), ("img2", (640, 480))]);

    let ds = oid_to_coco(&csv, None, &dims).expect("oid_to_coco");
    let out = tmp.path().join("out.csv");
    let stats = coco_to_oid(&ds, &out).expect("coco_to_oid");

    assert_eq!(stats.images, 2);
    assert_eq!(stats.annotations, 2);
    assert_eq!(stats.group_of, 1);
    assert_eq!(stats.skipped_no_bbox, 0);

    let back = oid_to_coco(&out, None, &dims).expect("re-import");
    // 6-decimal normalized CSV coords land within 1e-3 of a pixel here.
    assert_geometry_round_trip(&ds, &back, file_name_key, bbox_of, [1e-3; 4]);
    // The group-of flag is OID's own semantics on top of the geometry.
    for (before, after) in ds.annotations.iter().zip(&back.annotations) {
        assert_eq!(before.is_group_of, after.is_group_of);
    }
}

#[test]
fn test_oid_ids_are_the_files_own_in_the_data_types() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,Score,XMin,XMax,YMin,YMax,IsGroupOf\n\
         b,/m/02,0.500000,0.250000,0.500000,0.125000,0.500000,1\n\
         a,/m/01,0.900000,0.000000,0.500000,0.000000,1.000000,0\n",
    );
    let dims = oid_dims(&[("a", (100, 10)), ("b", (8, 16))]);
    let dataset = oid_to_dataset(&csv, None, &dims).expect("oid_to_dataset");
    let pred = oid_to_predictions(&csv, &dims).expect("oid_to_predictions");

    let ids = |texts: [&str; 2]| texts.map(IdNames::id_of);
    let images: Vec<u64> = dataset
        .images()
        .iter()
        .map(hotcoco::data::Image::id)
        .collect();
    assert_eq!(images, ids(["a", "b"]));
    assert_eq!(dataset.classes().ids(), ids(["/m/01", "/m/02"]));
    assert_eq!(dataset.id_names().text(images[1]), Some("b"));
    assert_eq!(pred.labels(), ids(["/m/02", "/m/01"]));
    assert_eq!(pred.image_ids(), Some(ids(["b", "a"]).as_slice()));
    assert_eq!(pred.id_names().text(pred.labels()[0]), Some("/m/02"));
    assert_eq!(pred.scores(), Some([0.5, 0.9].as_slice()));

    let out = tmp.path().join("out.csv");
    let stats = dataset_to_oid(&dataset, &out).expect("dataset_to_oid");
    assert_eq!((stats.images, stats.annotations, stats.group_of), (2, 2, 1));
    let back = oid_to_dataset(&out, None, &dims).expect("re-import");
    assert_eq!(back.images(), dataset.images());
    assert_eq!(back.classes(), dataset.classes());
}

#[test]
fn test_oid_round_trips_category_names_containing_commas() {
    // Open Images' own descriptions include names like "Camera, still". Written
    // bare, that name adds a field to the row and re-imports as "Camera" — a
    // corruption that looks like a plausible category rather than an error.
    let tmp = tempfile::tempdir().expect("tempdir");
    let csv = write_csv(
        tmp.path(),
        "boxes.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax\nimg1,/m/0dv5r,0.1,0.5,0.3,0.4\n",
    );
    let desc = write_csv(tmp.path(), "desc.csv", "/m/0dv5r,\"Camera, still\"\n");

    let ds = oid_to_coco(&csv, Some(&desc), &HashMap::new()).expect("oid_to_coco");
    assert_eq!(ds.categories[0].name, "Camera, still");

    let out = tmp.path().join("out.csv");
    coco_to_oid(&ds, &out).expect("coco_to_oid");

    let back = oid_to_coco(&out, None, &HashMap::new()).expect("re-import");
    assert_eq!(back.categories.len(), 1);
    assert_eq!(back.categories[0].name, "Camera, still");
    assert_eq!(back.annotations.len(), 1);
    let bbox = back.annotations[0].bbox.expect("bbox");
    assert!(
        (bbox[2] - 0.4).abs() < 1e-5,
        "w survived quoting: {}",
        bbox[2]
    );
}

#[test]
fn test_oid_results_align_with_ground_truth_ids() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gt_csv = write_csv(
        tmp.path(),
        "gt.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\n\
         zzz,/m/01,0.1,0.5,0.3,0.4,0\n\
         aaa,/m/02,0.1,0.5,0.3,0.4,0\n",
    );
    let dims = oid_dims(&[("zzz", (1000, 500)), ("aaa", (1000, 500))]);
    let gt = oid_to_coco(&gt_csv, None, &dims).expect("gt");

    let dt_csv = write_csv(
        tmp.path(),
        "dt.csv",
        "ImageID,LabelName,Score,XMin,XMax,YMin,YMax\nzzz,/m/01,0.9,0.1,0.5,0.3,0.4\n",
    );
    let anns = oid_results_to_anns(&gt, &dt_csv, None).expect("results");

    assert_eq!(anns.len(), 1);
    // "zzz" sorts after "aaa", so a detection reader that numbered images in file
    // order would attach this to image 1 instead of image 2.
    let gt_img = gt
        .images
        .iter()
        .find(|i| i.file_name == "zzz")
        .expect("gt image");
    assert_eq!(anns[0].image_id, gt_img.id);
    assert_eq!(anns[0].score, Some(0.9));
    let bbox = anns[0].bbox.expect("bbox");
    assert!((bbox[0] - 100.0).abs() < 1e-6, "x: {}", bbox[0]);
    assert!((bbox[3] - 50.0).abs() < 1e-6, "h: {}", bbox[3]);
}

#[test]
fn test_oid_results_reject_unknown_references() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gt_csv = write_csv(
        tmp.path(),
        "gt.csv",
        "ImageID,LabelName,XMin,XMax,YMin,YMax\nimg1,/m/01,0.1,0.5,0.3,0.4\n",
    );
    let gt = oid_to_coco(&gt_csv, None, &HashMap::new()).expect("gt");

    let bad_img = write_csv(
        tmp.path(),
        "bad_img.csv",
        "ImageID,LabelName,Score,XMin,XMax,YMin,YMax\nnope,/m/01,0.9,0.1,0.5,0.3,0.4\n",
    );
    let err = oid_results_to_anns(&gt, &bad_img, None).expect_err("unknown ImageID");
    assert!(err.to_string().contains("nope"), "error was: {err}");

    let bad_cat = write_csv(
        tmp.path(),
        "bad_cat.csv",
        "ImageID,LabelName,Score,XMin,XMax,YMin,YMax\nimg1,/m/99,0.9,0.1,0.5,0.3,0.4\n",
    );
    let err = oid_results_to_anns(&gt, &bad_cat, None).expect_err("unknown LabelName");
    assert!(err.to_string().contains("/m/99"), "error was: {err}");
}

// ── CVAT ─────────────────────────────────────────────────────────────────────

/// CVAT writes a shape as an open/close pair whenever it has `<attribute>`
/// children. Those shapes must import, not vanish — a real CVAT export can
/// otherwise read as zero annotations with no error.
#[test]
fn cvat_start_event_shapes_with_attribute_children_import() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><labels>
    <label><name>person</name></label>
    <label><name>region</name></label>
  </labels></task></meta>
  <image id="0" name="test.jpg" width="640" height="480">
    <box label="person" xtl="100" ytl="50" xbr="300" ybr="400" occluded="0">
      <attribute name="pose">standing</attribute>
      <attribute name="verified">true</attribute>
    </box>
    <polygon label="region" points="10.0,20.0;50.0,20.0;50.0,80.0" occluded="0">
      <attribute name="kind">roi</attribute>
    </polygon>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let (dataset, stats) = cvat_to_coco(&xml_path).expect("cvat_to_coco");

    assert_eq!(dataset.annotations.len(), 2, "both pair-form shapes import");
    assert_eq!(stats.boxes, 1);
    assert_eq!(stats.polygons, 1);
    assert_eq!(stats.skipped_unsupported, 0, "<attribute> is not a shape");

    let box_ann = &dataset.annotations[0];
    assert_eq!(box_ann.bbox.expect("bbox"), [100.0, 50.0, 200.0, 350.0]);
    let poly_ann = &dataset.annotations[1];
    assert!(matches!(
        poly_ann.segmentation,
        Some(Segmentation::Polygon(_))
    ));
}

/// A `<box>` missing a coordinate attribute must be an error, never a silent
/// `0.0` default producing a plausible wrong box.
#[test]
fn cvat_missing_coordinate_attribute_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    let xml = r#"<annotations>
  <image id="0" name="a.jpg" width="10" height="10">
    <box label="thing" xtl="1" ytl="2" xbr="3" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let err = cvat_to_coco(&xml_path).expect_err("missing ybr must fail");
    let msg = err.to_string();
    assert!(msg.contains("ybr"), "error names the attribute: {msg}");
    assert!(
        msg.contains("annotations.xml"),
        "error names the file: {msg}"
    );
}

/// A missing `points` attribute is malformed input (error); a *present* points
/// list with fewer than 3 points is degenerate — skipped and counted, keeping
/// the rest of the file.
#[test]
fn cvat_degenerate_polygon_is_skipped_and_counted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    let xml = r#"<annotations>
  <image id="0" name="a.jpg" width="100" height="100">
    <polygon label="thing" points="10,10;50,50" occluded="0"/>
    <box label="thing" xtl="10" ytl="10" xbr="50" ybr="50" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let (dataset, stats) = cvat_to_coco(&xml_path).expect("file must survive");
    assert_eq!(dataset.annotations.len(), 1, "the box still imports");
    assert_eq!(
        stats.skipped_degenerate, 1,
        "the 2-point polygon is counted"
    );

    let no_points = r#"<annotations>
  <image id="0" name="a.jpg" width="100" height="100">
    <polygon label="thing" occluded="0"/>
  </image>
</annotations>"#;
    std::fs::write(&xml_path, no_points).expect("write xml");
    let err = cvat_to_coco(&xml_path).expect_err("missing points attribute");
    assert!(err.to_string().contains("points"), "error was: {err}");
}

/// A CVAT for *video* export nests shapes under `<track>`, not `<image>`.
/// Importing one used to yield an empty dataset with no error.
#[test]
fn cvat_video_export_is_a_clear_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    let xml = r#"<annotations>
  <version>1.1</version>
  <track id="0" label="person">
    <box frame="0" xtl="1" ytl="2" xbr="3" ybr="4" outside="0"/>
  </track>
</annotations>"#;
    std::fs::write(&xml_path, xml).expect("write xml");

    let err = cvat_to_coco(&xml_path).expect_err("video export must not import as empty");
    assert!(err.to_string().contains("video"), "error was: {err}");
}

/// Export: an annotation whose polygons are all degenerate falls back to its
/// bbox instead of vanishing; the degenerate polygons are counted.
#[test]
fn cvat_export_counts_degenerate_polygons_and_falls_back_to_bbox() {
    let mut dataset = one_image_dataset("a.jpg", &["thing"], &[(1, [10.0, 10.0, 20.0, 20.0])]);
    dataset.annotations[0].segmentation =
        Some(Segmentation::Polygon(vec![vec![1.0, 1.0, 2.0, 2.0]])); // 2 points

    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out.xml");
    let stats = hotcoco::convert::coco_to_cvat(&dataset, &out).expect("coco_to_cvat");
    assert_eq!(stats.skipped_degenerate, 1);
    assert_eq!(stats.boxes, 1, "bbox fallback");
    assert_eq!(stats.polygons, 0);
    assert_eq!(stats.skipped_no_geometry, 0);

    let (recovered, _) = cvat_to_coco(&out).expect("re-import");
    assert_eq!(recovered.annotations.len(), 1);
    assert_eq!(
        recovered.annotations[0].bbox.expect("bbox"),
        [10.0, 10.0, 20.0, 20.0]
    );
}

// ── YOLO ─────────────────────────────────────────────────────────────────────

/// The block/mapping form of `names:` is what Ultralytics writes by default;
/// rejecting it means rejecting most real data.yaml files.
#[test]
fn yolo_block_mapping_names_parse() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("data.yaml"),
        "path: ../datasets/coco\ntrain: images/train\nnc: 2\nnames:\n  0: person\n  1: bicycle\nextra: 1\n",
    )
    .expect("write data.yaml");
    std::fs::write(dir.path().join("img.txt"), "1 0.5 0.5 0.2 0.2\n").expect("write label");

    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (100u32, 100u32))].into();
    let ds = yolo_to_coco(dir.path(), &dims).expect("yolo_to_coco");

    assert_eq!(ds.categories.len(), 2);
    assert_eq!(ds.categories[0].name, "person");
    assert_eq!(ds.categories[1].name, "bicycle");
    assert_eq!(ds.annotations[0].category_id, 2, "class 1 → bicycle");
}

/// The block list form (`- person`) also appears in the wild.
#[test]
fn yolo_block_list_names_parse() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("data.yaml"),
        "nc: 2\nnames:\n  - person\n  - bicycle\n",
    )
    .expect("write data.yaml");
    std::fs::write(dir.path().join("img.txt"), "0 0.5 0.5 0.2 0.2\n").expect("write label");

    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (100u32, 100u32))].into();
    let ds = yolo_to_coco(dir.path(), &dims).expect("yolo_to_coco");
    assert_eq!(ds.categories.len(), 2);
    assert_eq!(ds.categories[0].name, "person");
}

/// PyYAML's `dump` puts a list at its key's own indent, so this is how a
/// `data.yaml` written from Python looks. The list ends at the next key, or at
/// a document marker, which starts with a dash too.
#[test]
fn yolo_unindented_block_list_names_parse() {
    for rest in ["nc: 2\n", "---\n", ""] {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("data.yaml"),
            format!("names:\n- person\n- 'no'\n{rest}"),
        )
        .expect("write data.yaml");

        let ds = yolo_to_coco(dir.path(), &HashMap::new()).expect("yolo_to_coco");
        let names: Vec<&str> = ds.categories.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["person", "no"], "followed by {rest:?}");
    }
}

/// Written bare, these names reach a YAML reader as a boolean, a null, a
/// number, or a date. Ours reads every scalar as text, so the file itself is
/// checked as well as the round trip.
#[test]
fn yolo_names_yaml_would_retype_are_quoted() {
    let names = [
        "no",
        "Yes",
        "null",
        "1",
        "1.5",
        ".inf",
        "~",
        "2024-01-01",
        "nose",
    ];
    let dataset = one_image_dataset("img.jpg", &names, &[]);
    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    let yaml = std::fs::read_to_string(dir.path().join("data.yaml")).expect("data.yaml");
    assert!(
        yaml.contains("names: ['no', 'Yes', 'null', '1', '1.5', '.inf', '~', '2024-01-01', nose]"),
        "yaml was: {yaml}"
    );

    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (100u32, 100u32))].into();
    let recovered = yolo_to_coco(dir.path(), &dims).expect("re-import of our own export");
    let back: Vec<&str> = recovered
        .categories
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(back, names);
}

/// Gaps or duplicates in the mapping indices would silently shift class ids.
#[test]
fn yolo_block_mapping_with_gap_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("data.yaml"),
        "names:\n  0: person\n  2: bicycle\n",
    )
    .expect("write data.yaml");

    let err = yolo_to_coco(dir.path(), &HashMap::new()).expect_err("gap in indices");
    assert!(err.to_string().contains("gaps"), "error was: {err}");
}

/// A comma inside a category name must not split the flow list and shift every
/// later class index.
#[test]
fn yolo_names_containing_commas_round_trip() {
    let dataset = one_image_dataset(
        "img.jpg",
        &["Camera, still", "dog"],
        &[(1, [10.0, 10.0, 20.0, 20.0]), (2, [40.0, 40.0, 20.0, 20.0])],
    );
    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_yolo(&dataset, dir.path()).expect("coco_to_yolo");

    let yaml = std::fs::read_to_string(dir.path().join("data.yaml")).expect("data.yaml");
    assert!(
        yaml.contains("'Camera, still'"),
        "comma name is quoted: {yaml}"
    );

    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (640u32, 480u32))].into();
    let recovered = yolo_to_coco(dir.path(), &dims).expect("yolo_to_coco");
    assert_eq!(
        recovered.categories.len(),
        2,
        "comma did not split the list"
    );
    assert_eq!(recovered.categories[0].name, "Camera, still");
    assert_eq!(recovered.categories[1].name, "dog");
}

/// Importing a YOLO label with no known image size used to multiply by 0×0 and
/// produce silent zero-size boxes; it is now an error.
#[test]
fn yolo_import_missing_dims_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("data.yaml"), "nc: 1\nnames: [thing]\n")
        .expect("write data.yaml");
    std::fs::write(dir.path().join("img.txt"), "0 0.5 0.5 0.2 0.2\n").expect("write label");

    let err = yolo_to_coco(dir.path(), &HashMap::new()).expect_err("no dims for img");
    assert!(
        matches!(err, ConvertError::MissingImageDimensions(_)),
        "got: {err}"
    );
}

/// Label parse errors carry the file and line.
#[test]
fn yolo_label_errors_name_file_and_line() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("data.yaml"), "nc: 1\nnames: [thing]\n")
        .expect("write data.yaml");
    std::fs::write(
        dir.path().join("img.txt"),
        "0 0.5 0.5 0.2 0.2\n0 0.5 oops 0.2 0.2\n",
    )
    .expect("write label");

    let dims: HashMap<String, (u32, u32)> = [("img".to_string(), (100u32, 100u32))].into();
    let err = yolo_to_coco(dir.path(), &dims).expect_err("bad cy");
    let msg = err.to_string();
    assert!(msg.contains("img.txt"), "names the file: {msg}");
    assert!(msg.contains("line 2"), "names the line: {msg}");
}

// ── VOC ──────────────────────────────────────────────────────────────────────

/// Real-world VOC files carry float coordinates like `156.00`; parsing them as
/// integers failed the file and aborted the whole directory import.
#[test]
fn voc_float_coordinates_parse() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ann_dir = dir.path().join("Annotations");
    std::fs::create_dir_all(&ann_dir).expect("mkdir");
    let xml = r"<annotation>
  <filename>a.jpg</filename>
  <size><width>640</width><height>480</height></size>
  <object>
    <name>person</name>
    <bndbox><xmin>156.00</xmin><ymin>50.5</ymin><xmax>300.00</xmax><ymax>400.0</ymax></bndbox>
  </object>
</annotation>";
    std::fs::write(ann_dir.join("a.xml"), xml).expect("write xml");

    let ds = voc_to_coco(dir.path()).expect("float coords must parse");
    assert_eq!(ds.annotations.len(), 1);
    let bbox = ds.annotations[0].bbox.expect("bbox");
    // 1-based inclusive: x = 156 - 1, w = 300 - 156 + 1.
    assert!((bbox[0] - 155.0).abs() < 1e-9, "x: {}", bbox[0]);
    assert!((bbox[2] - 145.0).abs() < 1e-9, "w: {}", bbox[2]);
}

/// iscrowd → `<difficult>` → iscrowd survives a full round trip, and integer
/// boxes round-trip exactly under the 1-based inclusive convention.
#[test]
fn voc_round_trip_is_exact_and_keeps_iscrowd() {
    let mut dataset = one_image_dataset(
        "img.jpg",
        &["thing"],
        &[(1, [10.0, 20.0, 30.0, 40.0]), (1, [0.0, 0.0, 200.0, 150.0])],
    );
    dataset.annotations[0].iscrowd = true;

    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");
    let recovered = voc_to_coco(dir.path()).expect("voc_to_coco");

    assert_eq!(recovered.annotations.len(), 2);
    // Sorted output preserves annotation order within the single image.
    assert_eq!(
        recovered.annotations[0].bbox.expect("bbox"),
        [10.0, 20.0, 30.0, 40.0],
        "integer boxes round-trip exactly"
    );
    assert_eq!(
        recovered.annotations[1].bbox.expect("bbox"),
        [0.0, 0.0, 200.0, 150.0]
    );
    assert!(recovered.annotations[0].iscrowd, "iscrowd survives");
    assert!(!recovered.annotations[1].iscrowd);
}

/// VOC parse errors name the failing file.
#[test]
fn voc_errors_name_the_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ann_dir = dir.path().join("Annotations");
    std::fs::create_dir_all(&ann_dir).expect("mkdir");
    let xml = r"<annotation>
  <filename>a.jpg</filename>
  <size><width>640</width><height>480</height></size>
  <object>
    <name>person</name>
    <bndbox><xmin>oops</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox>
  </object>
</annotation>";
    std::fs::write(ann_dir.join("bad.xml"), xml).expect("write xml");

    let err = voc_to_coco(dir.path()).expect_err("bad coordinate");
    assert!(err.to_string().contains("bad.xml"), "error was: {err}");
}

// ── Stem collisions ──────────────────────────────────────────────────────────

/// `train/img.jpg` and `val/img.jpg` share the stem `img`; every exporter that
/// keys output by stem must refuse rather than silently overwrite.
#[test]
fn exporters_reject_colliding_file_stems() {
    let mut dataset = one_image_dataset("train/img.jpg", &["thing"], &[(1, [1.0, 1.0, 2.0, 2.0])]);
    dataset.images.push(Image {
        id: 2,
        file_name: "val/img.jpg".into(),
        width: 640,
        height: 480,
        ..Default::default()
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let is_collision = |e: &ConvertError| matches!(e, ConvertError::StemCollision { .. });

    let err = coco_to_yolo(&dataset, dir.path()).expect_err("yolo");
    assert!(is_collision(&err), "yolo: {err}");
    let err = coco_to_voc(&dataset, dir.path()).expect_err("voc");
    assert!(is_collision(&err), "voc: {err}");
    let err = coco_to_dota(&dataset, dir.path()).expect_err("dota");
    assert!(is_collision(&err), "dota: {err}");
    let err = coco_to_oid(&dataset, &dir.path().join("out.csv")).expect_err("oid");
    assert!(is_collision(&err), "oid: {err}");
}

// ── DOTA ─────────────────────────────────────────────────────────────────────

/// Malformed DOTA lines used to be skipped silently and uncounted; they are now
/// errors naming the file and line.
#[test]
fn dota_malformed_line_is_an_error_with_context() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("P0001.txt"),
        "0.0 0.0 4.0 0.0 4.0 3.0 0.0 3.0 plane 0\n1.0 2.0 nonsense\n",
    )
    .expect("write label");

    let err = dota_to_coco(dir.path(), None, &HashMap::new()).expect_err("short line");
    let msg = err.to_string();
    assert!(msg.contains("P0001.txt"), "names the file: {msg}");
    assert!(msg.contains("line 2"), "names the line: {msg}");

    std::fs::write(
        dir.path().join("P0001.txt"),
        "0.0 0.0 4.0 0.0 4.0 3.0 0.0 3.0 plane notanumber\n",
    )
    .expect("write label");
    let err = dota_to_coco(dir.path(), None, &HashMap::new()).expect_err("bad difficulty");
    assert!(err.to_string().contains("difficulty"), "error was: {err}");
}

/// Real DOTA labels start with `imagesource:`/`gsd:` metadata lines; the
/// stricter malformed-line policy must not reject them.
#[test]
fn dota_metadata_header_lines_are_skipped() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("P0001.txt"),
        "imagesource:GoogleEarth\ngsd:0.146343\n0.0 0.0 4.0 0.0 4.0 3.0 0.0 3.0 plane 0\n",
    )
    .expect("write label");

    let ds = dota_to_coco(dir.path(), None, &HashMap::new()).expect("metadata lines skipped");
    assert_eq!(ds.annotations.len(), 1);
    assert_eq!(ds.categories[0].name, "plane");
    // Dims are metadata for DOTA: unknown stays 0×0, and file_name is the stem.
    assert_eq!(ds.images[0].file_name, "P0001");
    assert_eq!((ds.images[0].width, ds.images[0].height), (0, 0));
}

// ── Open Images ──────────────────────────────────────────────────────────────

/// OID CSV errors name the file as well as the line.
#[test]
fn oid_errors_name_the_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let csv = dir.path().join("boxes.csv");
    std::fs::write(
        &csv,
        "ImageID,LabelName,XMin,XMax,YMin,YMax\nimg1,/m/01,oops,0.5,0.3,0.4\n",
    )
    .expect("write csv");

    let err = hotcoco::convert::oid_to_coco(&csv, None, &HashMap::new()).expect_err("bad XMin");
    let msg = err.to_string();
    assert!(msg.contains("boxes.csv"), "names the file: {msg}");
    assert!(msg.contains("line 2"), "names the line: {msg}");
}

/// Exporting an annotated image with unknown dimensions used to skip its rows
/// with only a counter; normalization needs the true size, so it is an error.
#[test]
fn coco_to_oid_missing_dims_is_an_error() {
    let mut dataset = one_image_dataset("img.jpg", &["thing"], &[(1, [1.0, 1.0, 2.0, 2.0])]);
    dataset.images[0].width = 0;

    let dir = tempfile::tempdir().expect("tempdir");
    let err = coco_to_oid(&dataset, &dir.path().join("out.csv")).expect_err("zero width");
    assert!(
        matches!(err, ConvertError::MissingImageDimensions(_)),
        "got: {err}"
    );
}

// ── Cross-format policies ────────────────────────────────────────────────────

/// A dangling `category_id` is a data-integrity error on export, not a silent
/// skip (or a fabricated "unknown" label).
#[test]
fn exporters_reject_unknown_category_ids() {
    let mut dataset = one_image_dataset("img.jpg", &["thing"], &[(1, [1.0, 1.0, 2.0, 2.0])]);
    dataset.annotations[0].category_id = 99;

    let dir = tempfile::tempdir().expect("tempdir");
    let err = coco_to_yolo(&dataset, dir.path()).expect_err("dangling category");
    assert!(
        matches!(
            err,
            ConvertError::UnknownCategory {
                ann_id: 1,
                category_id: 99
            }
        ),
        "got: {err}"
    );
    let err = coco_to_voc(&dataset, dir.path()).expect_err("dangling category");
    assert!(
        matches!(err, ConvertError::UnknownCategory { .. }),
        "voc: {err}"
    );
    let err = coco_to_oid(&dataset, &dir.path().join("out.csv")).expect_err("dangling category");
    assert!(
        matches!(err, ConvertError::UnknownCategory { .. }),
        "oid: {err}"
    );
}

#[test]
fn voc_round_trips_names_that_need_escaping() {
    let dataset = awkward_names("R&D 'x'.jpg");
    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");
    let recovered = voc_to_coco(dir.path()).expect("voc_to_coco");
    assert_eq!(names_and_labels(&recovered), names_and_labels(&dataset));
}

#[test]
fn cvat_round_trips_names_that_need_escaping() {
    let dataset = awkward_names("R&D \"x\".jpg");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("annotations.xml");
    hotcoco::convert::coco_to_cvat(&dataset, &path).expect("coco_to_cvat");
    let (recovered, _) = cvat_to_coco(&path).expect("cvat_to_coco");
    assert_eq!(names_and_labels(&recovered), names_and_labels(&dataset));
}

/// A character reference and CDATA are text too.
#[test]
fn voc_reads_character_references_and_cdata() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml = r"<annotation>
  <filename>a.jpg</filename>
  <size><width>640</width><height>480</height></size>
  <object><name>ros&#233;</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
  <object><name><![CDATA[a&b]]></name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
</annotation>";
    std::fs::write(dir.path().join("a.xml"), xml).expect("write xml");
    let recovered = voc_to_coco(dir.path()).expect("voc_to_coco");
    let names: Vec<&str> = recovered
        .categories
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["a&b", "rosé"]);
}

/// A file cut short used to import as a smaller dataset: one object where the
/// file held two, one image where it held two.
#[test]
fn truncated_xml_is_an_error_not_a_smaller_dataset() {
    let dataset = one_image_dataset(
        "a.jpg",
        &["thing"],
        &[(1, [10.0, 20.0, 30.0, 40.0]), (1, [50.0, 60.0, 30.0, 40.0])],
    );
    let cut_after = |path: &std::path::Path, marker: &str, nth: usize| {
        let text = std::fs::read_to_string(path).expect("read");
        let at = text.match_indices(marker).nth(nth).expect("marker").0 + marker.len();
        std::fs::write(path, &text[..at]).expect("write");
    };

    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");
    let voc_xml = dir.path().join("Annotations").join("a.xml");
    cut_after(&voc_xml, "</object>", 0);
    let err = voc_to_coco(dir.path()).expect_err("truncated VOC");
    assert!(
        err.to_string().contains("a.xml") && err.to_string().contains("never closed"),
        "{err}"
    );

    let mut two_images = dataset.clone();
    two_images.images.push(Image {
        id: 2,
        file_name: "b.jpg".into(),
        width: 640,
        height: 480,
        ..Default::default()
    });
    let cvat = dir.path().join("annotations.xml");
    hotcoco::convert::coco_to_cvat(&two_images, &cvat).expect("coco_to_cvat");
    cut_after(&cvat, "</image>", 0);
    let err = cvat_to_coco(&cvat).expect_err("truncated CVAT");
    assert!(err.to_string().contains("never closed"), "{err}");
}

/// A file that is not CVAT XML used to import as an empty dataset, so
/// `coco convert --from cvat` on a COCO JSON reported success.
#[test]
fn a_file_that_is_not_cvat_xml_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("x.xml");
    for content in [
        "",
        "hello",
        "{\"images\": []}",
        "<annotation><filename>a</filename></annotation>",
    ] {
        std::fs::write(&path, content).expect("write");
        let err = cvat_to_coco(&path).expect_err(content);
        assert!(
            err.to_string().contains("x.xml") && err.to_string().contains("annotations"),
            "{content:?}: {err}"
        );
    }
}

/// A box narrower than a pixel rounded to `xmax = xmin - 1`, which the
/// importer rejects as inverted: one such box made the export unreadable.
#[test]
fn voc_exports_a_sub_pixel_box_it_can_read_back() {
    let dataset = one_image_dataset(
        "a.jpg",
        &["thing"],
        &[(1, [10.0, 10.0, 0.0, 0.0]), (1, [10.0, 10.0, 0.4, 0.4])],
    );
    let dir = tempfile::tempdir().expect("tempdir");
    coco_to_voc(&dataset, dir.path()).expect("coco_to_voc");
    let recovered = voc_to_coco(dir.path()).expect("voc_to_coco");
    assert_eq!(recovered.annotations.len(), 2);
}

/// A missing input is `NotFound` with the path in the message; the bare
/// "No such file or directory (os error 2)" named nothing.
#[test]
fn a_missing_input_names_its_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let nope = dir.path().join("nope");
    let dims = HashMap::new();
    let errors = [
        voc_to_coco(&nope).expect_err("voc"),
        cvat_to_coco(&nope).expect_err("cvat"),
        dota_to_coco(&nope, None, &dims).expect_err("dota"),
        hotcoco::convert::oid_to_coco(&nope, None, &dims).expect_err("oid"),
    ];
    for err in errors {
        match &err {
            ConvertError::Io(e) => {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "{err}");
                assert!(e.to_string().contains("nope"), "{err}");
            }
            other => panic!("expected Io, got {other:?}"),
        }
    }
}

/// Bytes that are not UTF-8 are bad content: a parse error naming the file,
/// where it was a bare I/O error, "stream did not contain valid UTF-8".
#[test]
fn a_label_file_that_is_not_utf8_is_a_parse_error_naming_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("bad.txt"), b"\xff\xfe 1 2 3").expect("write");
    let err = dota_to_coco(dir.path(), None, &HashMap::new()).expect_err("dota");
    assert!(
        matches!(err, ConvertError::ParseError(_)) && err.to_string().contains("bad.txt"),
        "{err:?}"
    );
}

/// `read_image_dims` keys `(width, height)` by stem, reads an extension in
/// any case, skips files that are not images by name, and names the file
/// whose header is no image. `tests/test_image_dims.py` holds every format to
/// Pillow's size.
#[test]
fn read_image_dims_reads_headers_by_stem() {
    use hotcoco::convert::{ConvertError, read_image_dims};
    let dir = tempfile::tempdir().expect("tempdir");
    write_png(&dir.path().join("wide.png"), 37, 21);
    write_png(&dir.path().join("TALL.PNG"), 5, 40);
    std::fs::write(dir.path().join("notes.txt"), "not an image").expect("write");
    let dims = read_image_dims(dir.path()).expect("readable");
    assert_eq!(dims.len(), 2);
    assert_eq!(dims["wide"], (37, 21));
    assert_eq!(dims["TALL"], (5, 40));

    std::fs::write(dir.path().join("broken.jpg"), b"\x00\x01 not a jpeg").expect("write");
    match read_image_dims(dir.path()) {
        Err(ConvertError::ParseError(m)) => assert!(m.contains("broken.jpg"), "{m}"),
        other => panic!("{other:?}"),
    }
    match read_image_dims(&dir.path().join("nowhere")) {
        Err(ConvertError::Io(e)) => {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
            assert!(e.to_string().contains("nowhere"), "{e}");
        }
        other => panic!("{other:?}"),
    }
}

// ── CVAT ─────────────────────────────────────────────────────────────────────

/// A label's `<attributes><attribute><name>` must not overwrite the label's own
/// `<name>`: the categories follow the declared labels, by name and order.
#[test]
fn cvat_label_attribute_name_does_not_replace_label_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let xml_path = dir.path().join("annotations.xml");
    std::fs::write(
        &xml_path,
        r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta>
    <task>
      <labels>
        <label>
          <name>car</name>
          <attributes>
            <attribute>
              <name>model</name>
              <input_type>text</input_type>
            </attribute>
          </attributes>
        </label>
        <label>
          <name>person</name>
        </label>
      </labels>
    </task>
  </meta>
  <image id="0" name="a.jpg" width="640" height="480">
    <box label="car" xtl="10" ytl="10" xbr="50" ybr="50"/>
  </image>
</annotations>
"#,
    )
    .expect("write xml");

    let (dataset, _) = cvat_to_coco(&xml_path).expect("cvat_to_coco");
    let cats: Vec<(u64, &str)> = dataset
        .categories
        .iter()
        .map(|c| (c.id, c.name.as_str()))
        .collect();
    assert_eq!(cats, vec![(1, "car"), (2, "person")]);
    assert_eq!(dataset.annotations.len(), 1);
    assert_eq!(dataset.annotations[0].category_id, 1);
}

#[test]
fn voc_object_without_bndbox_is_an_error() {
    assert_voc_parse_error("<name>car</name>", "<bndbox>");
}

#[test]
fn voc_bndbox_missing_ymax_is_an_error() {
    assert_voc_parse_error(
        "<name>car</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax></bndbox>",
        "ymax",
    );
}

#[test]
fn voc_object_with_empty_name_is_an_error() {
    assert_voc_parse_error(
        "<name></name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>",
        "<name>",
    );
    assert_voc_parse_error(
        "<bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>",
        "<name>",
    );
}

#[test]
fn voc_inverted_bndbox_is_an_error() {
    assert_voc_parse_error(
        "<name>car</name><bndbox><xmin>10</xmin><ymin>50</ymin><xmax>50</xmax><ymax>10</ymax></bndbox>",
        "ymax",
    );
}

/// The validation must not reject a well-formed object.
#[test]
fn voc_complete_object_still_imports() {
    let dir = voc_with_object(
        "<name>car</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>40</ymax></bndbox>",
    );
    let ds = voc_to_coco(dir.path()).expect("voc_to_coco");
    assert_eq!(ds.annotations.len(), 1);
    assert_eq!(ds.annotations[0].bbox, Some([9.0, 9.0, 41.0, 31.0]));
}
