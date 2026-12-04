//! Builders and checks shared by more than one test module.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::path::PathBuf;

use hotcoco::params::IouType;
use hotcoco::types::{Annotation, Category, Dataset, Image, Segmentation};
use hotcoco::{COCO, COCOeval};

pub(crate) fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

// ---------------------------------------------------------------------------
// Inline dataset builders
//
// A bare `Annotation` literal is thirteen lines, so a two-GT/three-detection
// scenario runs past a hundred and the geometry — the only part that decides
// what the test exercises — ends up buried in field boilerplate. That is not
// hypothetical: `test_oid_group_of_multi_match` sat at IoU 0.16 against a
// threshold of 0.5 for a whole release, never reaching the code path it was
// written for, because 6400/40000 is invisible inside that much noise.
//
// Keep each box on one line so the geometry is readable at a glance, and state
// the IoU in a comment wherever a test depends on clearing a threshold.
// ---------------------------------------------------------------------------

/// Ground-truth annotation. Chain `.group_of()` / `.crowd()` / `.in_cat()` as needed.
pub(crate) fn ann(id: u64, bbox: [f64; 4]) -> Annotation {
    Annotation {
        id,
        image_id: 1,
        category_id: 1,
        bbox: Some(bbox),
        area: Some(bbox[2] * bbox[3]),
        ..Default::default()
    }
}

/// Detection annotation — an [`ann`] carrying a score.
pub(crate) fn det(id: u64, bbox: [f64; 4], score: f64) -> Annotation {
    Annotation {
        score: Some(score),
        ..ann(id, bbox)
    }
}

/// Modifiers for the builders above. Add variants as tests need them —
/// `-D warnings` rejects any that sit unused.
pub(crate) trait AnnExt {
    fn group_of(self) -> Self;
    /// Mark as a COCO crowd region (`iscrowd`).
    fn crowd(self) -> Self;
    /// Move to image `img_id`; both builders default to image 1.
    fn in_img(self, img_id: u64) -> Self;
    /// Move to category `cat_id`; both builders default to category 1.
    fn in_cat(self, cat_id: u64) -> Self;
    /// Attach a segmentation mask.
    fn mask(self, seg: Segmentation) -> Self;
    /// Attach keypoints `[x, y, v, …]`; sets `num_keypoints` to the count of
    /// entries with `v > 0`, which is what gates GT-ignore in keypoint eval.
    fn kpts(self, kpts: Vec<f64>) -> Self;
    /// Override `area` (the builders default it to the bbox area) — for masks
    /// whose pixel count differs from their bbox.
    fn with_area(self, area: f64) -> Self;
}

impl AnnExt for Annotation {
    fn group_of(mut self) -> Self {
        self.is_group_of = Some(true);
        self
    }

    fn crowd(mut self) -> Self {
        self.iscrowd = true;
        self
    }

    fn in_img(mut self, img_id: u64) -> Self {
        self.image_id = img_id;
        self
    }

    fn in_cat(mut self, cat_id: u64) -> Self {
        self.category_id = cat_id;
        self
    }

    fn mask(mut self, seg: Segmentation) -> Self {
        self.segmentation = Some(seg);
        self
    }

    fn kpts(mut self, kpts: Vec<f64>) -> Self {
        let visible = kpts.iter().skip(2).step_by(3).filter(|&&v| v > 0.0).count();
        self.num_keypoints = Some(visible as u32);
        self.keypoints = Some(kpts);
        self
    }

    fn with_area(mut self, area: f64) -> Self {
        self.area = Some(area);
        self
    }
}

pub(crate) fn img(id: u64) -> Image {
    Image {
        id,
        file_name: format!("img{id}.jpg"),
        height: 640,
        width: 640,
        ..Default::default()
    }
}

pub(crate) fn cat(id: u64, name: &str) -> Category {
    Category {
        id,
        name: name.into(),
        ..Default::default()
    }
}

/// Assemble a dataset from the pieces above.
pub(crate) fn dataset(
    images: Vec<Image>,
    categories: Vec<Category>,
    annotations: Vec<Annotation>,
) -> Dataset {
    Dataset {
        info: None,
        images,
        annotations,
        categories,
        licenses: vec![],
    }
}

pub(crate) fn gt_dataset() -> Dataset {
    Dataset {
        info: None,
        images: vec![Image {
            id: 1,
            file_name: "img1.jpg".into(),
            height: 20,
            width: 20,
            ..Default::default()
        }],
        annotations: vec![Annotation {
            id: 1,
            image_id: 1,
            category_id: 1,
            bbox: Some([1.0, 1.0, 4.0, 4.0]),
            area: Some(16.0),
            ..Default::default()
        }],
        categories: vec![Category {
            id: 1,
            name: "thing".into(),
            ..Default::default()
        }],
        licenses: vec![],
    }
}

// ── RLE string decoding ──────────────────────────────────────────────────────

/// Unbounded continuation characters: a string `rle_from_string` rejects.
/// Each 'P' (48 + 32) is payload 0 with the continuation bit set; 20 of them
/// would push the shift to 100.
pub(crate) const MALFORMED_COUNTS: &str = "PPPPPPPPPPPPPPPPPPPP";

pub(crate) fn image_with_dims(id: u64, dims: Option<(u32, u32)>) -> Image {
    let (height, width) = dims.unwrap_or_default();
    Image {
        id,
        width,
        height,
        ..Default::default()
    }
}

pub(crate) fn numbered_cat(id: u64) -> Category {
    Category {
        id,
        name: format!("cat_{id}"),
        ..Default::default()
    }
}

pub(crate) fn gt_box(id: u64, image_id: u64, category_id: u64, bbox: [f64; 4]) -> Annotation {
    Annotation {
        id,
        image_id,
        category_id,
        bbox: Some(bbox),
        area: Some(bbox[2] * bbox[3]),
        ..Default::default()
    }
}

pub(crate) fn det_box_without_id(
    image_id: u64,
    category_id: u64,
    bbox: [f64; 4],
    score: f64,
) -> Annotation {
    Annotation {
        image_id,
        category_id,
        bbox: Some(bbox),
        score: Some(score),
        ..Default::default()
    }
}

/// A square polygon with the box's corners, the way a COCO file spells it.
pub(crate) fn square(x: f64, y: f64, s: f64) -> Vec<f64> {
    vec![x, y, x + s, y, x + s, y + s, x, y + s]
}

pub(crate) fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

pub(crate) fn stats(ev: &mut COCOeval) -> Vec<f64> {
    ev.evaluate().expect("evaluable inputs");
    ev.accumulate();
    ev.summarize();
    ev.stats().unwrap().to_vec()
}

/// Axis-aligned IoU, for asserting the precondition a scenario depends on.
///
/// Tests that turn on a detection clearing an IoU threshold should assert that it
/// does, rather than trusting the reader to multiply. Independent of
/// `primitives::sim` on purpose — an oracle that shares code with its subject
/// checks nothing.
pub(crate) fn iou_of(a: [f64; 4], b: [f64; 4]) -> f64 {
    let (ax2, ay2) = (a[0] + a[2], a[1] + a[3]);
    let (bx2, by2) = (b[0] + b[2], b[1] + b[3]);
    let iw = (ax2.min(bx2) - a[0].max(b[0])).max(0.0);
    let ih = (ay2.min(by2) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// A fixed 64-bit linear congruential generator.
///
/// Fixtures whose ties carry the test use this rather than `rand`: its output
/// cannot move with a `rand` release, and `tests/test_parity.py` runs the
/// same generator, so the Python and Rust copies of a fixture stay identical.
pub(crate) struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    /// Two-decimal scores: 100 distinct values over ~500 detections.
    fn score(&mut self) -> f64 {
        f64::from(self.next() % 100) / 100.0
    }
}

/// Two ground truths and two detections under masks: DT1 matches exactly,
/// DT2 shares GT2's box but its mask is half-width, IoU exactly 0.5.
pub(crate) fn segm_datasets() -> (Dataset, Dataset) {
    let gt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            ann(1, [0.0, 0.0, 20.0, 20.0]).mask(rect_mask(640, 640, 0, 0, 20, 20)),
            ann(2, [50.0, 50.0, 20.0, 20.0]).mask(rect_mask(640, 640, 50, 50, 20, 20)),
        ],
    );
    let dt = dataset(
        vec![img(1)],
        vec![cat(1, "thing")],
        vec![
            det(101, [0.0, 0.0, 20.0, 20.0], 0.9).mask(rect_mask(640, 640, 0, 0, 20, 20)),
            // bbox deliberately equals GT2's; only the mask is half-width.
            det(102, [50.0, 50.0, 20.0, 20.0], 0.8)
                .mask(rect_mask(640, 640, 50, 50, 10, 20))
                .with_area(200.0),
        ],
    );
    (gt, dt)
}

/// Two poses: GT1/DT1 identical, and DT2 4.2 px off GT2's one visible
/// keypoint, an OKS that straddles the 0.50 and 0.55 thresholds (see
/// `test_keypoints_eval_end_to_end`). The second pose sits in `second_img`.
pub(crate) fn keypoint_datasets(second_img: u64) -> (Dataset, Dataset) {
    let mut gt1_kpts = Vec::with_capacity(51);
    for i in 0..17 {
        gt1_kpts.extend_from_slice(&[100.0 + i as f64, 100.0, 2.0]);
    }
    let mut gt2_kpts = vec![0.0; 51];
    gt2_kpts[0] = 300.0;
    gt2_kpts[1] = 300.0;
    gt2_kpts[2] = 2.0;
    let mut dt2_kpts = vec![0.0; 51];
    dt2_kpts[0] = 304.2; // d = 4.2 from GT2's visible keypoint
    dt2_kpts[1] = 300.0;

    let images: Vec<Image> = if second_img == 1 {
        vec![img(1)]
    } else {
        vec![img(1), img(second_img)]
    };
    let gt = dataset(
        images.clone(),
        vec![cat(1, "person")],
        vec![
            ann(1, [80.0, 80.0, 100.0, 50.0]).kpts(gt1_kpts.clone()),
            ann(2, [280.0, 280.0, 100.0, 50.0])
                .in_img(second_img)
                .kpts(gt2_kpts),
        ],
    );
    let dt = dataset(
        images,
        vec![cat(1, "person")],
        vec![
            det(101, [80.0, 80.0, 100.0, 50.0], 0.9).kpts(gt1_kpts),
            det(102, [280.0, 280.0, 100.0, 50.0], 0.8)
                .in_img(second_img)
                .kpts(dt2_kpts),
        ],
    );
    (gt, dt)
}

/// Ground truth and detections built so that tie order decides the answer.
///
/// 12 images × 3 categories, 14 detections per (image, category) cell, scores
/// quantized to two decimals so equal scores span images, plus one hand-built
/// cross-image tie: a TP in image 1 and an FP in image 2 both scoring exactly
/// 0.70. Category 3 has no ground truth, so the `-1.0` early return runs
/// alongside the real curves. Every cell holds more detections than a `maxDets`
/// cap of 10, so per-image truncation fires. Same data, same generator, and
/// same seed as `_tie_heavy_dataset` in `tests/test_parity.py`, which proves
/// the arrays it yields equal pycocotools'; the tests here add invariants on
/// top of that.
pub(crate) fn tie_heavy_datasets() -> (Dataset, Dataset) {
    const DETS_PER_CELL: usize = 14;
    const SIZES: [f64; 3] = [20.0, 50.0, 120.0]; // small, medium, large by COCO area
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);

    let images: Vec<Image> = (1..=12).map(img).collect();
    let categories = vec![cat(1, "a"), cat(2, "b"), cat(3, "no-gt")];
    let mut gts = Vec::new();
    let mut dts = Vec::new();
    let (mut gt_id, mut dt_id) = (1u64, 1u64);
    for image_id in 1..=12u64 {
        for cat_id in 1..=3u64 {
            let n_gt = if cat_id == 3 {
                0
            } else {
                ((image_id + cat_id) % 4) as usize
            };
            for j in 0..n_gt {
                let size = SIZES[(j + cat_id as usize) % 3];
                let gt_box = [
                    20.0 + 130.0 * j as f64,
                    20.0 + 150.0 * cat_id as f64,
                    size,
                    size,
                ];
                gts.push(ann(gt_id, gt_box).in_img(image_id).in_cat(cat_id));
                gt_id += 1;
                // Two pixels off the box: IoU well above 0.5 at every size, so
                // it is the cell's TP candidate.
                let tp_box = [gt_box[0] + 2.0, gt_box[1] + 2.0, size, size];
                assert!(iou_of(gt_box, tp_box) > 0.5);
                dts.push(
                    det(dt_id, tp_box, rng.score())
                        .in_img(image_id)
                        .in_cat(cat_id),
                );
                dt_id += 1;
            }
            for _ in n_gt..DETS_PER_CELL {
                let size = SIZES[(rng.next() % 3) as usize];
                // Far from every GT row (y >= 480 + size <= 640).
                let fp_box = [f64::from(rng.next() % 500), 480.0, size, size];
                dts.push(
                    det(dt_id, fp_box, rng.score())
                        .in_img(image_id)
                        .in_cat(cat_id),
                );
                dt_id += 1;
            }
        }
    }
    // The hand-built tie: image 1 / category 1 has three GT boxes
    // (`(1 + 1) % 4`); the first is `[20, 170, 50, 50]`.
    let tie_gt = [20.0, 170.0, 50.0, 50.0];
    assert!(
        gts.iter()
            .any(|g| g.image_id == 1 && g.category_id == 1 && g.bbox == Some(tie_gt))
    );
    let tie_tp = [22.0, 172.0, 50.0, 50.0];
    assert!(iou_of(tie_gt, tie_tp) > 0.5);
    dts.push(det(dt_id, tie_tp, 0.70).in_img(1));
    dts.push(det(dt_id + 1, [300.0, 480.0, 50.0, 50.0], 0.70).in_img(2));

    (
        dataset(images.clone(), categories.clone(), gts),
        dataset(images, categories, dts),
    )
}

/// Intersection-over-area of `a` — `inter / area(a)`, where `a` is the detection.
///
/// This is the measure COCO uses for crowd regions and Open Images uses for
/// group-of boxes: "the area of intersection of the detection and the box divided
/// by the area of the detection". A detection wholly inside the box scores 1.0
/// however small it is, which is the entire point and the thing plain IoU misses.
pub(crate) fn ioa_of(a: [f64; 4], b: [f64; 4]) -> f64 {
    let (ax2, ay2) = (a[0] + a[2], a[1] + a[3]);
    let (bx2, by2) = (b[0] + b[2], b[1] + b[3]);
    let iw = (ax2.min(bx2) - a[0].max(b[0])).max(0.0);
    let ih = (ay2.min(by2) - a[1].max(b[1])).max(0.0);
    let area_a = a[2] * a[3];
    if area_a > 0.0 { iw * ih / area_a } else { 0.0 }
}

/// Pixel-exact uncompressed RLE for the rectangle `x..x+rw` by `y..y+rh` in an
/// `h`-tall, `w`-wide image.
///
/// Built by construction, independent of `crate::mask` on purpose (an oracle
/// that shares code with its subject checks nothing). COCO RLE runs scan
/// column-major and alternate `[zeros, ones, zeros, …]` starting with zeros,
/// so a solid rectangle is: `x·h + y` leading zeros, then per column `rh` ones
/// separated by `h − rh` zeros, then the zeros after the last set pixel.
/// Rectangle masks make every intersection/union a product of side lengths, so
/// the segm tests below can state their IoUs as exact fractions.
pub(crate) fn rect_mask(h: u32, w: u32, x: u32, y: u32, rw: u32, rh: u32) -> Segmentation {
    assert!(x + rw <= w && y + rh <= h, "rectangle must fit the image");
    assert!(rw > 0 && rh > 0, "rectangle must have pixels");
    let mut counts = vec![x * h + y];
    for col in 0..rw {
        counts.push(rh);
        if col + 1 < rw {
            counts.push(h - rh);
        }
    }
    counts.push((h - y - rh) + (w - x - rw) * h);
    Segmentation::UncompressedRle {
        size: [h, w],
        counts,
    }
}

// ---------------------------------------------------------------------------
// End-to-end invariants
//
// Properties that must hold for any dataset, checkable without a reference
// implementation. This is the only kind of check available on the surfaces
// `report()` marks `Provenance::Extension` — Open Images and oriented boxes have
// no reference to compare against, which is exactly why a wrong number there
// survived until an invariant was written down. `recall <= 1.0` is not a
// hypothetical: Open Images returned 4.0.
// ---------------------------------------------------------------------------

/// Run every fixture pair we have through an evaluation and assert the
/// dataset-independent properties of the result.
pub(crate) fn assert_eval_invariants(ev: &COCOeval, label: &str) {
    let acc = ev
        .accumulated()
        .unwrap_or_else(|| panic!("{label}: accumulate() must have been called"));
    let a_idx = ev.params.all_area_idx();

    for (i, &r) in acc.recall.iter().enumerate() {
        // -1.0 is "not computed for this configuration" and is not a low score.
        // Compare against it exactly: a `>= 0.0` guard would let a genuine sign
        // bug hide behind the sentinel.
        assert!(
            r == -1.0 || (0.0..=1.0).contains(&r),
            "{label}: recall {r} outside [0,1] at flat index {i}"
        );
    }

    for (i, &p) in acc.precision.iter().enumerate() {
        assert!(
            p == -1.0 || (0.0..=1.0).contains(&p),
            "{label}: precision {p} outside [0,1] at flat index {i}"
        );
    }

    // Max-detections caps are nested: a larger cap keeps a superset of each
    // image's detections while `num_gt` is unchanged, so recall cannot fall.
    // (Stated over the "all" area range, where every fixture has ground truth.)
    for t in 0..acc.shape.t {
        for k in 0..acc.shape.k {
            let at = |m: usize| acc.recall[acc.shape.recall_idx(t, k, a_idx, m)];
            for m in 1..acc.shape.m {
                let (prev, cur) = (at(m - 1), at(m));
                if prev == -1.0 || cur == -1.0 {
                    continue;
                }
                assert!(
                    cur >= prev - 1e-12,
                    "{label}: recall fell from {prev} to {cur} when raising maxDets \
                     (t={t}, k={k}, m={} -> {m})",
                    m - 1
                );
            }
        }
    }
}

pub(crate) fn fixture_eval() -> COCOeval {
    let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
    let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
    COCOeval::new(gt, dt, IouType::Bbox)
}

// ---------------------------------------------------------------------------
// The K axis belongs to the accumulation, not to `params` as they stand later
// ---------------------------------------------------------------------------

pub(crate) fn lvis_cat(id: u64, frequency: &str) -> Category {
    Category {
        frequency: Some(frequency.to_string()),
        ..numbered_cat(id)
    }
}

/// Three LVIS categories, one per frequency bucket, each with a perfect
/// detection — so AP of any bucket is 1.0 and a bucket outside the K axis is
/// `-1.0`. Nothing in between.
pub(crate) fn lvis_pair() -> (COCO, COCO) {
    let boxes = [
        [0.0, 0.0, 20.0, 20.0],
        [50.0, 50.0, 20.0, 20.0],
        [100.0, 100.0, 20.0, 20.0],
    ];
    let gt = COCO::from_dataset(Dataset {
        images: vec![image_with_dims(1, Some((200, 200)))],
        annotations: (1..=3)
            .map(|c| gt_box(c, 1, c, boxes[c as usize - 1]))
            .collect(),
        categories: vec![lvis_cat(1, "r"), lvis_cat(2, "c"), lvis_cat(3, "f")],
        ..Default::default()
    });
    let dt = gt
        .load_res_anns(
            (1..=3)
                .map(|c| det_box_without_id(1, c, boxes[c as usize - 1], 0.9))
                .collect(),
        )
        .unwrap();
    (gt, dt)
}

pub(crate) fn det_box(
    id: u64,
    image_id: u64,
    category_id: u64,
    bbox: [f64; 4],
    score: f64,
) -> Annotation {
    Annotation {
        score: Some(score),
        ..gt_box(id, image_id, category_id, bbox)
    }
}

/// Four images, two categories. Every image has one ground truth per category
/// and one detection on it, shifted so its IoU lands between 0.5 and 0.75 on
/// some images and above 0.9 on others — AP50 and AP75 differ, so a threshold
/// row read under the wrong label shows up as a different number.
pub(crate) fn two_category_eval(cat_ids: Option<Vec<u64>>, use_cats: bool) -> COCOeval {
    let images: Vec<Image> = (1..=4).map(img).collect();
    let mut gts = Vec::new();
    let mut dts = Vec::new();
    let mut id = 1;
    for img in 1..=4u64 {
        for c in 1..=2u64 {
            let b = [10.0, 10.0, 100.0, 100.0];
            gts.push(gt_box(id, img, c, b));
            // IoU 0.667 on odd images (TP at 0.5, FP at 0.75), 0.905 on even.
            let shift = if img % 2 == 1 { 20.0 } else { 5.0 };
            let score = 0.5 + 0.1 * img as f64 - 0.05 * c as f64;
            dts.push(det_box(
                id + 100,
                img,
                c,
                [b[0] + shift, b[1], b[2], b[3]],
                score,
            ));
            id += 1;
        }
    }
    let cats = vec![numbered_cat(1), numbered_cat(2)];
    let gt = COCO::from_dataset(dataset(images.clone(), cats.clone(), gts));
    let dt = COCO::from_dataset(dataset(images, cats, dts));
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    if let Some(ids) = cat_ids {
        ev.params.cat_ids = ids;
    }
    ev.params.use_cats = use_cats;
    ev.evaluate().expect("evaluable inputs");
    ev
}

pub(crate) fn summarized(mut ev: COCOeval) -> Vec<f64> {
    ev.accumulate();
    ev.summarize();
    ev.stats().expect("summarized").to_vec()
}

// ---------------------------------------------------------------------------
// Open Images CSV conversion
// ---------------------------------------------------------------------------

/// Write `contents` to a file inside `dir` and return its path.
pub(crate) fn write_csv(dir: &std::path::Path, name: &str, contents: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write csv");
    path
}

/// Image dimensions keyed by Open Images image ID.
pub(crate) fn oid_dims(entries: &[(&str, (u32, u32))]) -> HashMap<String, (u32, u32)> {
    entries
        .iter()
        .map(|(k, v)| ((*k).to_string(), *v))
        .collect()
}
