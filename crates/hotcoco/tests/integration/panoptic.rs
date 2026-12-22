//! End-to-end panoptic evaluation: hand-worked numbers through
//! `PanopticEval`, the PNG and mask paths agreeing on the same pixels, and
//! the input errors the reference raises on.
//!
//! Parity against panopticapi itself is `tests/test_parity_panoptic.py`
//! (synthetic, in CI) and `scripts/parity_panoptic.py` (val2017, local).

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::Path;

use hotcoco::metrics::semantic::LabelMap;
use hotcoco::panoptic::{
    ImageUpdate, PanopticAnnotation, PanopticDataset, PanopticEval, SegmentInfo,
};
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{Error, Provenance, Rle};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// A row-major `h × w` id map, as a test writes it.
struct Map {
    h: u32,
    w: u32,
    ids: Vec<u32>,
}

impl Map {
    fn filled(h: u32, w: u32, id: u32) -> Self {
        Map {
            h,
            w,
            ids: vec![id; (h * w) as usize],
        }
    }

    /// Paint the rectangle `[y0, y1) × [x0, x1)` with `id`.
    fn rect(mut self, y0: u32, y1: u32, x0: u32, x1: u32, id: u32) -> Self {
        for y in y0..y1 {
            for x in x0..x1 {
                self.ids[(y * self.w + x) as usize] = id;
            }
        }
        self
    }

    fn area(&self, id: u32) -> u64 {
        self.ids.iter().filter(|&&v| v == id).count() as u64
    }

    /// Write as a COCO panoptic PNG: RGB with `id2rgb`.
    fn write_png(&self, path: &Path) {
        let file = std::fs::File::create(path).expect("create png");
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), self.w, self.h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("header");
        let data: Vec<u8> = self
            .ids
            .iter()
            .flat_map(|&id| {
                [
                    (id & 0xff) as u8,
                    ((id >> 8) & 0xff) as u8,
                    ((id >> 16) & 0xff) as u8,
                ]
            })
            .collect();
        writer.write_image_data(&data).expect("write");
    }

    /// The mask of `id` as an uncompressed (column-major) RLE.
    fn rle(&self, id: u32) -> Segmentation {
        let mut mask = vec![0u8; (self.h * self.w) as usize];
        for y in 0..self.h {
            for x in 0..self.w {
                if self.ids[(y * self.w + x) as usize] == id {
                    mask[(x * self.h + y) as usize] = 1;
                }
            }
        }
        let rle: Rle = hotcoco::mask::encode(&mask, self.h, self.w).expect("encode");
        Segmentation::UncompressedRle {
            size: [self.h, self.w],
            counts: rle.counts,
        }
    }
}

fn category(id: u64, isthing: Option<bool>) -> Category {
    Category {
        id,
        name: format!("c{id}"),
        isthing,
        ..Default::default()
    }
}

fn segment(id: u64, category_id: u64, area: Option<u64>, iscrowd: bool) -> SegmentInfo {
    SegmentInfo {
        id,
        category_id,
        area,
        bbox: None,
        iscrowd,
        segmentation: None,
    }
}

/// A PNG-backed dataset of one image under `dir`.
fn png_dataset(
    dir: &Path,
    name: &str,
    map: &Map,
    segments: Vec<SegmentInfo>,
    categories: Vec<Category>,
) -> PanopticDataset {
    let folder = dir.join(name);
    std::fs::create_dir_all(&folder).expect("folder");
    map.write_png(&folder.join("1.png"));
    PanopticDataset {
        images: vec![Image {
            id: 1,
            height: map.h,
            width: map.w,
            ..Default::default()
        }],
        annotations: vec![PanopticAnnotation {
            image_id: 1,
            file_name: Some("1.png".to_string()),
            segments_info: segments,
        }],
        categories,
        ..Default::default()
    }
    .with_folder(folder)
}

/// The same image as detection-style annotations carrying RLEs, one per id.
fn mask_dataset(map: &Map, segments: &[SegmentInfo], categories: Vec<Category>) -> Dataset {
    Dataset {
        images: vec![Image {
            id: 1,
            height: map.h,
            width: map.w,
            ..Default::default()
        }],
        annotations: segments
            .iter()
            .map(|s| Annotation {
                id: s.id,
                image_id: 1,
                category_id: s.category_id,
                iscrowd: s.iscrowd,
                segmentation: Some(map.rle(s.id as u32)),
                ..Default::default()
            })
            .collect(),
        categories,
        ..Default::default()
    }
}

/// Ground truth: segment 1 (cat 10, thing) is the 4×4 block at the top left,
/// segment 2 (cat 20, stuff) is the right half, and the rest is void.
/// Prediction: segment 7 covers segment 1 shifted one column right (IoU 3/5),
/// segment 8 covers the right half exactly, segment 9 (cat 10) sits on void.
fn worked_example() -> (Map, Map, Vec<SegmentInfo>, Vec<SegmentInfo>, Vec<Category>) {
    let gt = Map::filled(8, 8, 0).rect(0, 4, 0, 4, 1).rect(0, 8, 4, 8, 2);
    let pred = Map::filled(8, 8, 0)
        .rect(0, 4, 1, 5, 7)
        .rect(0, 8, 4, 8, 8)
        .rect(5, 7, 1, 3, 9)
        // pred 7 was painted over by 8 in column 4: redo 8 after 7 so 7 keeps [1,4) only.
        .rect(0, 8, 4, 8, 8);
    let gt_segs = vec![
        segment(1, 10, Some(gt.area(1)), false),
        segment(2, 20, Some(gt.area(2)), false),
    ];
    let pred_segs = vec![
        segment(7, 10, None, false),
        segment(8, 20, None, false),
        segment(9, 10, None, false),
    ];
    let cats = vec![category(10, Some(true)), category(20, Some(false))];
    (gt, pred, gt_segs, pred_segs, cats)
}

#[test]
fn worked_example_scores_by_hand() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    // pred 7 covers columns 1..4 of rows 0..4 (12 px) over gt 1 (16 px):
    // intersection 12, union 12 + 16 - 12 - 0 = 16 -> 0.75 > 0.5, matched.
    assert_eq!(pred.area(7), 12);
    let gt_ds = png_dataset(dir.path(), "gt", &gt, gt_segs, cats.clone());
    let pred_ds = png_dataset(dir.path(), "pred", &pred, pred_segs, Vec::new());
    let mut ev = PanopticEval::new(gt_ds, pred_ds);
    ev.run().expect("runs");
    let r = ev.result().expect("result");

    // cat 10: 1 TP (iou 0.75), 1 FP (pred 9 on void: 4/4 void -> ignored!).
    // pred 9 lies entirely on void, so it is ignored, not a false positive.
    let c10 = &r.per_category[&10];
    assert_eq!((c10.tp, c10.fp, c10.fn_), (1, 0, 0));
    assert!((c10.iou - 0.75).abs() < 1e-12);
    let c20 = &r.per_category[&20];
    assert_eq!((c20.tp, c20.fp, c20.fn_), (1, 0, 0));
    assert_eq!(c20.iou, 1.0);

    // PQ = mean(0.75, 1.0) = 0.875; SQ the same; RQ = 1.0.
    assert!((r.all.scores.pq - 0.875).abs() < 1e-12);
    assert!((r.all.scores.sq - 0.875).abs() < 1e-12);
    assert_eq!(r.all.scores.rq, 1.0);
    assert_eq!(r.all.n, 2);
    assert!((r.things.scores.pq - 0.75).abs() < 1e-12);
    assert_eq!(r.things.n, 1);
    assert_eq!(r.stuff.scores.pq, 1.0);
    assert_eq!(r.stuff.n, 1);
    assert_eq!(r.n_images, 1);

    // The same pixels as semantic segmentation. Ground-truth void (rows 4..8,
    // cols 0..4, 16 px — pred 9's 4 px among them) is ignored. Category 10
    // (16 px): 12 predicted 10, 4 predicted void (column 0). Category 20
    // (32 px): all 32 predicted 20. Rows and columns are category rank; the
    // last column is the predicted void.
    assert_eq!(r.pixels.num_classes(), 2);
    assert_eq!(r.pixels.unlabeled_pred(), Some(2));
    assert_eq!(r.pixels.get(0, 0), 12);
    assert_eq!(r.pixels.get(0, 2), 4);
    assert_eq!(r.pixels.get(1, 1), 32);
    assert_eq!(r.pixels.total(), 48);
    let sem = r.semantic();
    assert_eq!(sem.per_class.len(), 2, "the void column is not a class");
    assert_eq!(sem.per_class[0].iou, 0.75); // 12 / (16 + 12 - 12)
    assert_eq!(sem.per_class[0].acc, 0.75); // 12 / 16
    assert_eq!(sem.per_class[1].iou, 1.0);
    assert_eq!(sem.miou, 0.875);
    assert!((sem.aacc - 44.0 / 48.0).abs() < 1e-12);
    assert!((sem.fwiou - 44.0 / 48.0).abs() < 1e-12);

    assert_eq!(ev.provenance(), Provenance::ParityVerified);
    let report = ev.report().expect("report");
    assert_eq!(report.task, "panoptic");
    assert!((report.metric("PQ").expect("PQ") - 0.875).abs() < 1e-12);
    assert!((report.metric("PQ_th").expect("PQ_th") - 0.75).abs() < 1e-12);
    assert_eq!(report.metric("mIoU"), Some(0.875));
    assert!((report.metric("aAcc").expect("aAcc") - 44.0 / 48.0).abs() < 1e-12);
    assert_eq!(report.per_class["c10"]["PQ"], 0.75);
    assert_eq!(report.per_class["c10"]["IoU"], 0.75);
    assert_eq!(report.per_class["c20"]["Acc"], 1.0);
    assert_eq!(report.per_group["things"]["n"], 1.0);

    let lines = ev.summarize_lines();
    assert_eq!(lines[0], "          |    PQ     SQ     RQ     N");
    assert_eq!(lines[2], "All       |  87.5   87.5  100.0     2");

    // `results()` is panopticapi's shape: flat splits, per-class scores with
    // the counts beside them, `fn` spelled as the reference spells it.
    let results = ev.results().expect("results");
    let json: serde_json::Value =
        serde_json::from_str(&results.to_json().expect("json")).expect("parses");
    assert_eq!(json["All"]["pq"], 0.875);
    assert_eq!(json["Things"]["n"], 1);
    assert_eq!(json["per_class"]["10"]["tp"], 1);
    assert_eq!(json["per_class"]["10"]["fn"], 0);
    assert_eq!(json["per_class"]["10"]["pq"], 0.75);
    assert_eq!(json["provenance"], "parity_verified");
    assert!(json["per_class"].get("20").is_some());
}

#[test]
fn match_records_name_every_segment_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs, cats),
        png_dataset(dir.path(), "pred", &pred, pred_segs, Vec::new()),
    );
    assert!(ev.eval_imgs().is_empty(), "no records before run()");
    ev.run().expect("runs");

    let [rec] = ev.eval_imgs() else {
        panic!("one record per image: {:?}", ev.eval_imgs())
    };
    assert_eq!(rec.image_id, 1);
    // pred 7 covers 12 of segment 1's 16 pixels and nothing else: 0.75.
    assert_eq!(rec.matches.matched, vec![(1, 7, 0.75), (2, 8, 1.0)]);
    assert_eq!(rec.matches.missed, Vec::<u64>::new());
    assert_eq!(rec.matches.false_positives, Vec::<u64>::new());
    // pred 9 lies entirely on void.
    assert_eq!(rec.matches.ignored, vec![9]);

    // A crowd segment is in no list; predictions it absorbs are ignored.
    let gt = Map::filled(4, 8, 0).rect(0, 4, 0, 4, 1).rect(0, 2, 6, 8, 2);
    let pred = Map::filled(4, 8, 0)
        .rect(0, 3, 0, 4, 7)
        .rect(0, 4, 6, 8, 8)
        .rect(3, 4, 4, 6, 9);
    let mut ev = PanopticEval::new(
        png_dataset(
            dir.path(),
            "gt2",
            &gt,
            vec![
                segment(1, 10, Some(gt.area(1)), true),
                segment(2, 10, Some(gt.area(2)), false),
                segment(3, 10, Some(5), false),
            ],
            vec![category(10, Some(true))],
        ),
        png_dataset(
            dir.path(),
            "pred2",
            &pred,
            vec![
                segment(7, 10, None, false),
                segment(8, 10, None, false),
                segment(9, 10, None, false),
            ],
            Vec::new(),
        ),
    );
    ev.run().expect("runs");
    let rec = &ev.eval_imgs()[0];
    assert_eq!(rec.matches.matched, vec![(2, 8, 1.0)]);
    // Segment 3 is in the JSON and not the PNG: a miss, as panopticapi has it.
    assert_eq!(rec.matches.missed, vec![3]);
    // pred 9: 2 of its 2 pixels on void beside the crowd -> ignored, not FP.
    assert_eq!(rec.matches.ignored, vec![7, 9]);
    assert_eq!(rec.matches.false_positives, Vec::<u64>::new());
    let c = &ev.result().expect("result").per_category[&10];
    assert_eq!(
        (c.tp, c.fp, c.fn_),
        (
            rec.matches.matched.len() as u64,
            rec.matches.false_positives.len() as u64,
            rec.matches.missed.len() as u64
        )
    );
}

/// The PNG path labels a segment by its id and the mask path by its position,
/// and `matched` follows the label: the order each path sums the IoUs in.
/// Ids the mask path is given twice stay two segments, under one id.
#[test]
fn match_records_follow_each_paths_labels() {
    let dir = tempfile::tempdir().expect("tempdir");
    let map = Map::filled(4, 4, 0)
        .rect(0, 4, 0, 2, 30)
        .rect(0, 4, 2, 4, 10);
    let segs = vec![segment(30, 1, None, false), segment(10, 1, None, false)];
    let cats = vec![category(1, Some(true))];

    let mut png = PanopticEval::new(
        png_dataset(dir.path(), "gt", &map, segs.clone(), cats.clone()),
        png_dataset(dir.path(), "pred", &map, segs.clone(), Vec::new()),
    );
    png.run().expect("png path runs");
    assert_eq!(
        png.eval_imgs()[0].matches.matched,
        vec![(10, 10, 1.0), (30, 30, 1.0)]
    );

    let mut masks = PanopticEval::new(
        PanopticDataset::from_dataset(&mask_dataset(&map, &segs, cats.clone())),
        PanopticDataset::from_dataset(&mask_dataset(&map, &segs, Vec::new())),
    );
    masks.run().expect("mask path runs");
    assert_eq!(
        masks.eval_imgs()[0].matches.matched,
        vec![(30, 30, 1.0), (10, 10, 1.0)]
    );

    // A converter's `id: 0` on every annotation: two segments, both id 0.
    let mut zeros = mask_dataset(&map, &segs, cats);
    for ann in &mut zeros.annotations {
        ann.id = 0;
    }
    let mut ev = PanopticEval::new(
        PanopticDataset::from_dataset(&zeros),
        PanopticDataset::from_dataset(&zeros),
    );
    ev.run().expect("repeated ids run on the mask path");
    assert_eq!(
        ev.eval_imgs()[0].matches.matched,
        vec![(0, 0, 1.0), (0, 0, 1.0)]
    );
    assert_eq!(ev.result().expect("result").per_category[&1].tp, 2);
}

#[test]
fn png_and_mask_paths_agree() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    let mut from_png = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        png_dataset(dir.path(), "pred", &pred, pred_segs.clone(), Vec::new()),
    );
    from_png.run().expect("png path runs");

    let mut from_masks = PanopticEval::new(
        PanopticDataset::from_dataset(&mask_dataset(&gt, &gt_segs, cats.clone())),
        PanopticDataset::from_dataset(&mask_dataset(&pred, &pred_segs, Vec::new())),
    );
    from_masks.run().expect("mask path runs");

    assert_eq!(from_png.result(), from_masks.result());

    // Mixed: ground truth from PNG files, prediction from masks.
    let mut mixed = PanopticEval::new(
        png_dataset(dir.path(), "gt2", &gt, gt_segs, cats.clone()),
        PanopticDataset::from_dataset(&mask_dataset(&pred, &pred_segs, Vec::new())),
    );
    mixed.run().expect("mixed runs");
    assert_eq!(mixed.result(), from_png.result());
}

#[test]
fn a_dataset_without_isthing_is_an_extension() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, gt_segs, pred_segs, _) = worked_example();
    let cats = vec![category(10, Some(true)), category(20, None)];
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs, cats),
        png_dataset(dir.path(), "pred", &pred, pred_segs, Vec::new()),
    );
    assert_eq!(ev.provenance(), Provenance::Extension);
    assert_eq!(ev.reference_deviations().len(), 1);
    ev.run().expect("runs");
    let r = ev.result().expect("result");
    // All still averages both; stuff has nothing that says it is stuff.
    assert_eq!(r.all.n, 2);
    assert_eq!(r.things.n, 1);
    assert_eq!(r.stuff.n, 0);
    assert_eq!(r.stuff.scores.pq, -1.0);
    let report = ev.report().expect("report");
    assert_eq!(report.provenance, Provenance::Extension);
    assert!(
        !report.per_group.contains_key("stuff"),
        "no sentinel groups in a report"
    );
    assert_eq!(
        report.metrics["PQ_st"], None,
        "a headline nothing was computed for is None"
    );
    assert_eq!(
        report.legacy_value().expect("serializes")["metrics"]["PQ_st"],
        -1.0,
        "the pre-1.5 shape keeps the sentinel"
    );
    assert!(ev.summarize_lines()[4].starts_with("Stuff     |     -      -      -     0"));
}

#[test]
fn reference_errors_are_errors_here() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();

    // A ground-truth image with no prediction.
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        PanopticDataset::default().with_folder(dir.path().join("pred")),
    );
    let err = ev.run().expect_err("no prediction");
    assert!(
        err.to_string()
            .contains("no prediction for the image with id 1"),
        "{err}"
    );
    assert!(ev.result().is_none());

    // A predicted segment in the PNG but not the JSON (drop segment 9).
    let mut short = pred_segs.clone();
    short.retain(|s| s.id != 9);
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        png_dataset(dir.path(), "pred", &pred, short, Vec::new()),
    );
    let err = ev.run().expect_err("png id missing from json");
    assert!(
        err.to_string()
            .contains("segment 9 is in the label map but not in segments_info"),
        "{err}"
    );

    // A predicted segment in the JSON but not the PNG.
    let mut extra = pred_segs.clone();
    extra.push(segment(11, 10, None, false));
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        png_dataset(dir.path(), "pred", &pred, extra, Vec::new()),
    );
    let err = ev.run().expect_err("json id missing from png");
    assert!(
        err.to_string()
            .contains("segment 11 is in segments_info but not in the label map"),
        "{err}"
    );

    // An unknown prediction category.
    let mut odd = pred_segs.clone();
    odd[0].category_id = 99;
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        png_dataset(dir.path(), "pred", &pred, odd, Vec::new()),
    );
    let err = ev.run().expect_err("unknown category");
    assert!(err.to_string().contains("unknown category_id 99"), "{err}");

    // Maps of different sizes.
    let small = Map::filled(4, 4, 0).rect(0, 4, 0, 4, 7);
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs.clone(), cats.clone()),
        png_dataset(
            dir.path(),
            "pred",
            &small,
            vec![segment(7, 10, None, false)],
            Vec::new(),
        ),
    );
    let err = ev.run().expect_err("size mismatch");
    assert!(
        err.to_string().contains("8×8 but the prediction is 4×4"),
        "{err}"
    );

    // A mask-path image with no size.
    let mut sizeless = mask_dataset(&pred, &pred_segs, Vec::new());
    sizeless.images[0].height = 0;
    let mut ev = PanopticEval::new(
        PanopticDataset::from_dataset(&mask_dataset(&gt, &gt_segs, cats.clone())),
        PanopticDataset::from_dataset(&sizeless),
    );
    // The ground truth's images win, so this still runs; drop them too.
    ev.run().expect("ground truth supplies the size");
    let mut gt_sizeless = mask_dataset(&gt, &gt_segs, cats);
    gt_sizeless.images[0].height = 0;
    let mut ev = PanopticEval::new(
        PanopticDataset::from_dataset(&gt_sizeless),
        PanopticDataset::from_dataset(&sizeless),
    );
    let err = ev.run().expect_err("no size anywhere");
    assert!(err.to_string().contains("has no height and width"), "{err}");
}

#[test]
fn crowd_void_and_threshold_rules_through_the_driver() {
    let dir = tempfile::tempdir().expect("tempdir");
    // gt: crowd 1 (cat 10) on the left half, segment 2 (cat 10) a 2×2 block on
    // the right, void elsewhere.
    let gt = Map::filled(4, 8, 0).rect(0, 4, 0, 4, 1).rect(0, 2, 6, 8, 2);
    // pred: 7 (cat 10) mostly on the crowd -> ignored; 8 (cat 10) covers
    // segment 2 plus 4 void pixels -> iou = 4 / (8 + 4 - 4 - 4) = 1.0;
    // 9 (cat 10) half on the crowd, half on void -> ignored (crowd + void = all).
    let pred = Map::filled(4, 8, 0)
        .rect(0, 3, 0, 4, 7)
        .rect(0, 4, 6, 8, 8)
        .rect(3, 4, 2, 6, 9);
    let gt_segs = vec![
        segment(1, 10, Some(gt.area(1)), true),
        segment(2, 10, Some(gt.area(2)), false),
    ];
    let pred_segs = vec![
        segment(7, 10, None, false),
        segment(8, 10, None, false),
        segment(9, 10, None, false),
    ];
    let cats = vec![category(10, Some(true))];
    let mut ev = PanopticEval::new(
        png_dataset(dir.path(), "gt", &gt, gt_segs, cats),
        png_dataset(dir.path(), "pred", &pred, pred_segs, Vec::new()),
    );
    ev.run().expect("runs");
    let c = &ev.result().expect("result").per_category[&10];
    assert_eq!((c.tp, c.fp, c.fn_), (1, 0, 0), "{c:?}");
    assert_eq!(c.iou, 1.0);
}

#[test]
fn loads_a_panoptic_json_with_the_default_folder() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, _, gt_segs, _, cats) = worked_example();
    let ds = png_dataset(dir.path(), "panoptic_x", &gt, gt_segs, cats);
    let json_path = dir.path().join("panoptic_x.json");
    std::fs::write(&json_path, ds.to_json().expect("json")).expect("write");
    let loaded = PanopticDataset::from_file(&json_path).expect("load");
    assert_eq!(
        loaded.folder.as_deref(),
        Some(dir.path().join("panoptic_x").as_path())
    );
    assert_eq!(loaded.annotations.len(), 1);
    assert_eq!(loaded.categories[0].isthing, Some(true));

    // Scoring it against itself is perfect.
    let mut ev = PanopticEval::new(loaded.clone(), loaded);
    ev.run().expect("runs");
    assert_eq!(ev.result().expect("result").all.scores.pq, 1.0);
}

// ---------------------------------------------------------------- one image at a time

/// One image as a loop has it.
struct LoopImage {
    id: u64,
    gt: LabelMap<'static>,
    gt_segments: Vec<SegmentInfo>,
    pred: LabelMap<'static>,
    pred_segments: Vec<SegmentInfo>,
}

impl LoopImage {
    fn update(&self) -> ImageUpdate<'_> {
        ImageUpdate::new(&self.gt, &self.gt_segments, &self.pred, &self.pred_segments)
    }

    fn with_id(&self) -> ImageUpdate<'_> {
        self.update().image_id(self.id)
    }
}

fn i32_map(ids: &[u32]) -> LabelMap<'static> {
    LabelMap::I32(Cow::Owned(ids.iter().map(|&id| id as i32).collect()))
}

/// `n` images of random rectangles, with crowd, void, and an empty side, as
/// COCO panoptic files under `dir` and as a loop has them. The ids are out
/// of order in the loop.
fn random_corpus(
    dir: &Path,
    n: u64,
) -> (
    PanopticDataset,
    PanopticDataset,
    Vec<LoopImage>,
    Vec<Category>,
) {
    let mut rng = StdRng::seed_from_u64(7);
    let cats = vec![
        category(10, Some(true)),
        category(20, Some(false)),
        category(5, Some(true)),
        category(30, Some(false)),
    ];
    let side = |rng: &mut StdRng, near: Option<&Map>, crowd: bool| {
        let mut map = match near {
            Some(map) => Map {
                h: map.h,
                w: map.w,
                ids: map.ids.clone(),
            },
            None => Map::filled(24, 30, 0),
        };
        for id in 1..=rng.random_range(2..7) {
            let (y, x) = (rng.random_range(0..20), rng.random_range(0..24));
            let (y1, x1) = (
                (y + rng.random_range(3..14)).min(24),
                (x + rng.random_range(3..16)).min(30),
            );
            let id = if near.is_some() { id + 40 } else { id * 300 };
            map = map.rect(y, y1, x, x1, id);
        }
        let present: BTreeSet<u32> = map.ids.iter().copied().filter(|&id| id != 0).collect();
        let segments: Vec<SegmentInfo> = present
            .into_iter()
            .map(|id| {
                let cat = cats[(id / 300 + id) as usize % cats.len()].id;
                let crowd = crowd && rng.random_bool(0.2);
                segment(u64::from(id), cat, Some(map.area(id)), crowd)
            })
            .collect();
        (map, segments)
    };
    let write = |name: &str, images: &[(u64, Map, Vec<SegmentInfo>)], categories| {
        let folder = dir.join(name);
        std::fs::create_dir_all(&folder).expect("folder");
        let mut out = PanopticDataset {
            categories,
            ..Default::default()
        };
        for (id, map, segments) in images {
            map.write_png(&folder.join(format!("{id}.png")));
            out.images.push(Image {
                id: *id,
                height: map.h,
                width: map.w,
                ..Default::default()
            });
            out.annotations.push(PanopticAnnotation {
                image_id: *id,
                file_name: Some(format!("{id}.png")),
                segments_info: segments.clone(),
            });
        }
        out.with_folder(folder)
    };

    let (mut gts, mut preds, mut images) = (Vec::new(), Vec::new(), Vec::new());
    for id in 1..=n {
        let (gt, gt_segments) = side(&mut rng, None, true);
        let (pred, pred_segments) = if id == 3 {
            (Map::filled(24, 30, 0), Vec::new())
        } else {
            side(&mut rng, Some(&gt), false)
        };
        images.push(LoopImage {
            id,
            gt: i32_map(&gt.ids),
            gt_segments: gt_segments.clone(),
            pred: LabelMap::I64(Cow::Owned(pred.ids.iter().map(|&v| i64::from(v)).collect())),
            pred_segments: pred_segments.clone(),
        });
        gts.push((id, gt, gt_segments));
        preds.push((id, pred, pred_segments));
    }
    let gt = write("gt", &gts, cats.clone());
    let pred = write("pred", &preds, Vec::new());
    images.sort_by_key(|image| (image.id * 7) % 13);
    (gt, pred, images, cats)
}

fn assert_same_run(ev: &mut PanopticEval, want: &PanopticEval) {
    ev.run().expect("runs");
    assert_eq!(ev.result(), want.result());
    assert_eq!(ev.eval_imgs(), want.eval_imgs());
}

/// The same images given one at a time, in batches, out of order, by several
/// evaluators, or through bytes are the run over the files.
#[test]
fn a_loop_scores_as_the_files_do() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, images, cats) = random_corpus(dir.path(), 12);
    let mut want = PanopticEval::new(gt, pred);
    want.run().expect("runs");
    let result = want.result().expect("result");
    assert!(result.all.scores.pq > 0.1 && result.all.scores.pq < 0.9);
    assert!(result.per_category.values().all(|c| c.tp > 0 && c.fn_ > 0));
    assert!(
        want.eval_imgs()
            .iter()
            .any(|m| !m.matches.ignored.is_empty())
    );

    let fed = |images: &[LoopImage], batch: usize| {
        let mut ev = PanopticEval::with_categories(cats.clone());
        for part in images.chunks(batch) {
            let updates: Vec<_> = part.iter().map(LoopImage::with_id).collect();
            ev.update_images(&updates).expect("updates");
        }
        ev
    };
    for batch in [1, 5, 12] {
        assert_same_run(&mut fed(&images, batch), &want);
    }

    // The classes in another order are the same classes: a row of the pixel
    // counts is a class's rank by id. The means are left out, since they are
    // summed in the order given, as panopticapi sums them.
    let mut ev = PanopticEval::with_categories(cats.iter().rev().cloned().collect());
    let updates: Vec<_> = images.iter().map(LoopImage::with_id).collect();
    ev.update_images(&updates).expect("updates");
    ev.run().expect("runs");
    let reversed = ev.result().expect("result");
    assert_eq!(reversed.per_category, result.per_category);
    assert_eq!(reversed.pixels, result.pixels);

    // An image seen again replaces its counts: here a first, wrong, pass.
    let mut ev = PanopticEval::with_categories(cats.clone());
    let wrong: Vec<_> = images
        .iter()
        .map(|i| ImageUpdate::new(&i.gt, &i.gt_segments, &i.gt, &i.gt_segments).image_id(i.id))
        .collect();
    ev.update_images(&wrong).expect("updates");
    ev.run().expect("runs");
    assert_ne!(ev.result(), want.result());
    let updates: Vec<_> = images.iter().map(LoopImage::with_id).collect();
    ev.update_images(&updates).expect("updates");
    assert!(ev.result().is_none() && ev.eval_imgs().is_empty());
    assert_same_run(&mut ev, &want);

    let (left, right) = images.split_at(5);
    let mut ev = fed(left, 2);
    ev.run().expect("runs");
    let bytes = fed(right, 3).to_bytes().expect("bytes");
    ev.merge(PanopticEval::from_bytes(&bytes).expect("restores"))
        .expect("merges");
    assert!(ev.result().is_none());
    assert_same_run(&mut ev, &want);
}

/// The call was refused for the state the evaluator is in.
fn wrong_state<T: std::fmt::Debug>(result: hotcoco::error::Result<T>) {
    assert!(matches!(result, Err(Error::InvalidState(_))), "{result:?}");
}

/// Images without ids are numbered as they come, across a merge too.
#[test]
fn images_without_ids_are_numbered() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (gt, pred, mut images, cats) = random_corpus(dir.path(), 9);
    images.sort_by_key(|image| image.id);
    let mut want = PanopticEval::new(gt, pred);
    want.run().expect("runs");

    let fed = |images: &[LoopImage]| {
        let mut ev = PanopticEval::with_categories(cats.clone());
        for part in images.chunks(2) {
            let updates: Vec<_> = part.iter().map(LoopImage::update).collect();
            ev.update_images(&updates).expect("updates");
        }
        ev
    };
    assert_same_run(&mut fed(&images), &want);
    let mut ev = fed(&images[..4]);
    ev.merge(fed(&images[4..])).expect("merges");
    ev.merge(PanopticEval::with_categories(cats.clone()))
        .expect("merges with one that has no image");
    assert_same_run(&mut ev, &want);
    // The next image is numbered after all of them.
    ev.update_images(&[images[0].update()]).expect("updates");
    ev.run().expect("runs");
    assert_eq!(ev.result().expect("result").n_images, 10);

    // One evaluator has one source of ids.
    wrong_state(ev.update_images(&[images[0].with_id()]));
    let mut given = PanopticEval::with_categories(cats.clone());
    given
        .update_images(&[images[0].with_id()])
        .expect("updates");
    wrong_state(given.update_images(&[images[1].update()]));
    wrong_state(given.clone().merge(ev.clone()));
    wrong_state(ev.merge(given));
}

/// `-1` is void as `0` is, and an area is the map's pixels, whatever the
/// segment states.
#[test]
fn a_loop_reads_minus_one_as_void_and_no_stated_area() {
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    let minus_one = |map: &Map| {
        let ids = map
            .ids
            .iter()
            .map(|&id| if id == 0 { -1 } else { id as i32 });
        LabelMap::I32(Cow::Owned(ids.collect()))
    };
    let run = |gt: LabelMap<'_>, segs: &[SegmentInfo], pred: LabelMap<'_>| {
        let mut ev = PanopticEval::with_categories(cats.clone());
        ev.update_images(&[ImageUpdate::new(&gt, segs, &pred, &pred_segs)])
            .expect("updates");
        ev.run().expect("runs");
        ev.result().expect("result").clone()
    };
    let want = run(i32_map(&gt.ids), &gt_segs, i32_map(&pred.ids));
    assert_eq!(want.per_category[&10].iou, 0.75);
    assert_eq!(want, run(minus_one(&gt), &gt_segs, minus_one(&pred)));
    let stated = [
        segment(1, 10, Some(4000), false),
        segment(2, 20, Some(1), false),
    ];
    assert_eq!(want, run(i32_map(&gt.ids), &stated, i32_map(&pred.ids)));
}

/// What a loop cannot score is refused, and the evaluator is as it was.
#[test]
fn a_refused_update_leaves_the_evaluator_as_it_was() {
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    let (g, p) = (i32_map(&gt.ids), i32_map(&pred.ids));
    let good = ImageUpdate::new(&g, &gt_segs, &p, &pred_segs);
    let mut ev = PanopticEval::with_categories(cats.clone());
    assert!(matches!(ev.run(), Err(Error::InvalidState(_))));
    ev.update_images(&[]).expect("no image is no update");
    assert!(matches!(ev.run(), Err(Error::InvalidState(_))));
    ev.update_images(&[good.image_id(1)]).expect("updates");
    let before = ev.to_bytes().expect("bytes");

    let short = i32_map(&gt.ids[..60]);
    let negative = LabelMap::I32(Cow::Owned(vec![-2; 64]));
    let wide = LabelMap::I64(Cow::Owned(vec![1 << 32; 64]));
    let zero = [segment(0, 10, None, false)];
    let extra = [pred_segs.clone(), vec![segment(77, 10, None, false)]].concat();
    let refused = [
        (
            ImageUpdate::new(&short, &gt_segs, &p, &pred_segs),
            "the ground-truth map has 60 pixels and the predicted map 64",
        ),
        (
            ImageUpdate::new(&g, &gt_segs, &negative, &pred_segs),
            "predicted pixel 0 has a negative label",
        ),
        (
            ImageUpdate::new(&wide, &gt_segs, &p, &pred_segs),
            "ground-truth pixel 0 has label 4294967296",
        ),
        (
            ImageUpdate::new(&g, &zero, &p, &pred_segs),
            "a ground-truth segment has id 0",
        ),
        (
            ImageUpdate::new(&g, &gt_segs, &p, &zero),
            "a predicted segment has id 0",
        ),
        (
            ImageUpdate::new(&g, &gt_segs[..1], &p, &pred_segs),
            "ground-truth segment 2 is in the label map but not in segments_info",
        ),
        (
            ImageUpdate::new(&g, &gt_segs, &p, &pred_segs[..2]),
            "predicted segment 9 is in the label map but not in segments_info",
        ),
        (
            ImageUpdate::new(&g, &gt_segs, &p, &extra),
            "predicted segment 77 is in segments_info but not in the label map",
        ),
    ];
    for (bad, why) in refused {
        // The first bad item is named, and the good one before it not kept.
        let batch = [good.image_id(2), bad.image_id(3), bad.image_id(4)];
        match ev.update_images(&batch) {
            Err(Error::InvalidInput(m)) => {
                assert!(
                    m.starts_with("gt[1] and pred[1]: ") && m.contains(why),
                    "{m}"
                );
            }
            other => panic!("{why}: {other:?}"),
        }
        assert_eq!(ev.to_bytes().expect("bytes"), before);
    }

    let twice = [good.image_id(5), good.image_id(5)];
    let some = [good.image_id(5), good];
    let two_ids = [good.image_id(5).pred_image_id(6)];
    for (batch, why) in [
        (&twice[..], "gt[0] and gt[1] are both image 5"),
        (&some[..], "gt[1] and pred[1] carry no image_id"),
        (&two_ids[..], "gt[0] and pred[0] name images 5 and 6"),
    ] {
        match ev.update_images(batch) {
            Err(Error::InvalidInput(m)) => assert!(m.contains(why), "{m}"),
            other => panic!("{why}: {other:?}"),
        }
    }
    let (odd, odder) = ([segment(1, 99, None, false)], [segment(7, 98, None, false)]);
    match ev.update_images(&[ImageUpdate::new(&g, &odd, &p, &odder).image_id(5)]) {
        Err(Error::UnknownCategoryIds(ids)) => assert_eq!(ids, [98, 99]),
        other => panic!("{other:?}"),
    }

    let mut other = PanopticEval::with_categories(vec![category(10, Some(true))]);
    assert!(matches!(
        ev.merge(other.clone()),
        Err(Error::InvalidInput(_))
    ));
    other
        .merge(PanopticEval::with_categories(vec![category(
            10,
            Some(true),
        )]))
        .expect("merges");
    let stuff = vec![category(10, Some(false)), category(20, Some(false))];
    let other = PanopticEval::with_categories(stuff);
    assert!(matches!(ev.merge(other), Err(Error::InvalidInput(_))));
    assert_eq!(ev.to_bytes().expect("bytes"), before);
}

/// The two kinds of evaluator do not mix, and bytes `to_bytes` did not write
/// are refused.
#[test]
fn an_evaluator_over_datasets_takes_no_images() {
    let (gt, pred, gt_segs, pred_segs, cats) = worked_example();
    let (g, p) = (i32_map(&gt.ids), i32_map(&pred.ids));
    let image = ImageUpdate::new(&g, &gt_segs, &p, &pred_segs);
    let mut looped = PanopticEval::with_categories(cats.clone());
    looped.update_images(&[image]).expect("updates");
    let data = PanopticDataset {
        categories: cats,
        ..Default::default()
    };
    let mut whole = PanopticEval::new(data.clone(), data);
    wrong_state(whole.update_images(&[image]));
    wrong_state(whole.update_images(&[]));
    wrong_state(whole.merge(looped.clone()));
    wrong_state(looped.merge(whole.clone()));
    wrong_state(whole.to_bytes());

    let bytes = looped.to_bytes().expect("bytes");
    let mut newer = bytes.clone();
    newer[4] += 1;
    let text = String::from_utf8(bytes[8..].to_vec()).expect("text");
    let out_of_range = text.replacen("\"pixels\":[[0,", "\"pixels\":[[9,", 1);
    assert_ne!(text, out_of_range);
    let out_of_range = [&bytes[..8], out_of_range.as_bytes()].concat();
    for (bad, why) in [
        (&bytes[..5], "not a PanopticEval state"),
        (&bytes[..bytes.len() - 3], "EOF"),
        (&b"{}"[..], "not a PanopticEval state"),
        (&newer[..], "format version 2"),
        (&out_of_range[..], "a category it does not have"),
    ] {
        match PanopticEval::from_bytes(bad) {
            Err(Error::InvalidInput(m)) => assert!(m.contains(why), "{m}"),
            other => panic!("{why}: {:?}", other.map(|_| ())),
        }
    }
}
