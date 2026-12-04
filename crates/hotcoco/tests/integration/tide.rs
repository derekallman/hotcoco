//! TIDE error analysis: each error type, the priority between them, and the
//! ΔAP of fixing each.
//!
//! # Loc and Cls fixes follow tidecv's `BestGTMatch`
//!
//! tidecv fixes a `Loc` or `Cls` false positive into a true positive only when
//! (1) its target ground truth was *not* already matched, and (2) it is the
//! highest-scoring `Loc`/`Cls` error targeting that ground truth — the winner is
//! picked across both error types, since `best_score` lives on the GT. Every
//! other such error is suppressed (dropped from the AP data, neither TP nor FP).
//! A fixed `Cls` error is credited to the **ground truth's** category, not the
//! detection's.
//!
//! In `tidecv_best_gt_match_cases`, which checks this, every expected number is
//! tidecv 1.0.1's own output,
//! produced by this script (`uv run python`, from the repo root):
//!
//! ```python
//! from tidecv import TIDE, Data
//!
//! CASES = {  # (gts: [(cat, box)], dets: [(cat, score, box)])
//!     "reviewer_loc": (
//!         [(1, [10, 10, 40, 40]), (1, [120, 120, 40, 40])],
//!         [(1, 0.9, [10, 10, 40, 40]), (1, 0.8, [30, 30, 40, 40]),
//!          (1, 0.7, [300, 300, 40, 40]), (1, 0.6, [120, 120, 40, 40])],
//!     ),
//!     "cls_lands_in_gt_cat": (
//!         [(1, [0, 0, 50, 50]), (2, [100, 0, 50, 50])],
//!         [(2, 0.9, [0, 0, 50, 50]), (2, 0.5, [100, 0, 50, 50])],
//!     ),
//!     "two_loc_one_gt": (
//!         [(1, [0, 0, 40, 40]), (1, [200, 200, 40, 40]), (1, [400, 0, 40, 40])],
//!         [(1, 0.9, [20, 20, 40, 40]), (1, 0.8, [300, 400, 40, 40]),
//!          (1, 0.7, [20, 0, 40, 40]), (1, 0.6, [200, 200, 40, 40])],
//!     ),
//!     "cls_outranks_loc_on_one_gt": (
//!         [(1, [0, 0, 40, 40]), (1, [200, 200, 40, 40]), (2, [400, 400, 40, 40])],
//!         [(2, 0.9, [0, 0, 40, 40]), (1, 0.8, [20, 20, 40, 40]),
//!          (1, 0.6, [200, 200, 40, 40]), (2, 0.5, [400, 400, 40, 40])],
//!     ),
//! }
//!
//! for name, (gts, dets) in CASES.items():
//!     gt, pr = Data("gt"), Data("pr")
//!     for c in (1, 2):
//!         gt.add_class(c, f"c{c}"); pr.add_class(c, f"c{c}")
//!     gt.add_image(1, "i"); pr.add_image(1, "i")
//!     for c, b in gts:
//!         gt.add_ground_truth(1, c, b)
//!     for c, s, b in dets:
//!         pr.add_detection(1, c, s, b)
//!     tide = TIDE()
//!     tide.evaluate(gt, pr, mode=TIDE.BOX, pos_threshold=0.5, background_threshold=0.1)
//!     run = list(tide.runs.values())[0]
//!     me = run.fix_main_errors()
//!     print(name, "ap_base=%.6f" % (run.ap / 100),
//!           {k.short_name: round(v / 100, 6) for k, v in me.items()},
//!           {k.short_name: len(v) for k, v in run.error_dict.items()})
//! ```
//!
//! Every category in these cases holds ground truth on purpose: tidecv averages
//! a GT-less category that has detections in as AP 0, hotcoco (like COCO) leaves
//! it out of the mean, and that separate, pre-existing difference is not what
//! these tests are about.

#![allow(clippy::unwrap_used)]

use hotcoco::params::IouType;
use hotcoco::{COCO, COCOeval, TideErrors};

use crate::support::{AnnExt, ann, cat, dataset, det, fixtures_dir, img};

// ============================================================
// tide_errors tests
// ============================================================

/// Run evaluate() and return tide_errors at the default thresholds.
fn run_tide(coco_gt: COCO, coco_dt: COCO) -> hotcoco::TideErrors {
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    ev.tide_errors(0.5, 0.1).expect("tide_errors failed")
}

const TOL: f64 = 1e-6;

/// Build one image-per-id scene over categories `1..=cats` and run TIDE at the
/// default thresholds. `gts`: `(image, cat, box)`; `dets`: `(image, cat, score,
/// box)`. Ground-truth ids run from 1 and detection ids from 101, in list order,
/// which is also tidecv's insertion order.
fn scene(
    cats: u64,
    gts: &[(u64, u64, [f64; 4])],
    dets: &[(u64, u64, f64, [f64; 4])],
) -> TideErrors {
    let n_img = gts
        .iter()
        .map(|g| g.0)
        .chain(dets.iter().map(|d| d.0))
        .max()
        .unwrap_or(1);
    let images: Vec<_> = (1..=n_img).map(img).collect();
    let categories: Vec<_> = (1..=cats).map(|c| cat(c, &format!("c{c}"))).collect();
    let gt = gts
        .iter()
        .enumerate()
        .map(|(i, &(im, c, b))| ann(i as u64 + 1, b).in_img(im).in_cat(c))
        .collect();
    let dt = dets
        .iter()
        .enumerate()
        .map(|(i, &(im, c, s, b))| det(i as u64 + 101, b, s).in_img(im).in_cat(c))
        .collect();
    run_tide(
        COCO::from_dataset(dataset(images.clone(), categories.clone(), gt)),
        COCO::from_dataset(dataset(images, categories, dt)),
    )
}

/// The tidecv cases below: one image, categories 1 and 2. `gts`: `(cat, box)`;
/// `dets`: `(cat, score, box)`.
fn tide(gts: &[(u64, [f64; 4])], dets: &[(u64, f64, [f64; 4])]) -> TideErrors {
    let gts: Vec<_> = gts.iter().map(|&(c, b)| (1, c, b)).collect();
    let dets: Vec<_> = dets.iter().map(|&(c, s, b)| (1, c, s, b)).collect();
    scene(2, &gts, &dets)
}

/// All DTs are perfect TPs → all ΔAP = 0, all counts = 0.
#[test]
fn test_tide_all_correct() {
    let te = scene(
        1,
        &[(1, 1, [0.0, 0.0, 50.0, 50.0])],
        &[(1, 1, 0.9, [0.0, 0.0, 50.0, 50.0])],
    );

    for (key, &val) in &te.delta_ap {
        assert!(
            val.abs() < 1e-6,
            "delta_ap[{key}] should be 0 for perfect detections, got {val}"
        );
    }
    for (key, &val) in &te.counts {
        assert_eq!(val, 0, "counts[{key}] should be 0 for perfect detections");
    }
    assert!(
        te.ap_base > 0.99,
        "ap_base should be ~1.0, got {}",
        te.ap_base
    );
}

/// One scene per error type, and the priority between types when a detection
/// qualifies for two. Each row lists every count it checks, and the type whose
/// fix must raise AP, if any.
#[test]
fn each_error_type_is_counted_where_it_belongs() {
    struct Case {
        name: &'static str,
        cats: u64,
        gts: &'static [(u64, u64, [f64; 4])],
        dets: &'static [(u64, u64, f64, [f64; 4])],
        counts: &'static [(&'static str, u64)],
        /// Fixing this type must raise AP.
        fix_helps: Option<&'static str>,
    }
    const CASES: &[Case] = &[
        // Right location, wrong class: the dog detection overlaps no dog GT, and
        // its IoU with the cat GT is 1.0 ≥ pos_thr. Fixing it credits the cat GT
        // (tidecv credits the GT's class): cat AP 0 → 1, dog stays 0.
        Case {
            name: "cls",
            cats: 2,
            gts: &[
                (1, 1, [0.0, 0.0, 50.0, 50.0]),
                (1, 2, [60.0, 0.0, 50.0, 50.0]),
            ],
            dets: &[(1, 2, 0.9, [0.0, 0.0, 50.0, 50.0])],
            counts: &[("Cls", 1), ("Loc", 0), ("Bkg", 0)],
            fix_helps: Some("Cls"),
        },
        // Right class, IoU 1250/3750 = 1/3: ≥ bg_thr 0.1, < pos_thr 0.5.
        Case {
            name: "loc",
            cats: 1,
            gts: &[(1, 1, [0.0, 0.0, 50.0, 50.0])],
            dets: &[(1, 1, 0.9, [25.0, 0.0, 50.0, 50.0])],
            counts: &[("Loc", 1), ("Cls", 0), ("Bkg", 0)],
            fix_helps: Some("Loc"),
        },
        // Wrong class and IoU 1/3 with the other class's GT: not Cls (IoU <
        // pos_thr), not Loc (different class).
        Case {
            name: "both",
            cats: 2,
            gts: &[(1, 1, [0.0, 0.0, 50.0, 50.0])],
            dets: &[(1, 2, 0.9, [25.0, 0.0, 50.0, 50.0])],
            counts: &[("Both", 1), ("Cls", 0), ("Loc", 0)],
            fix_helps: None,
        },
        // Two detections on one GT: the first is the TP, the second a Dupe.
        Case {
            name: "dupe",
            cats: 1,
            gts: &[(1, 1, [0.0, 0.0, 50.0, 50.0])],
            dets: &[
                (1, 1, 0.9, [0.0, 0.0, 50.0, 50.0]),
                (1, 1, 0.7, [0.0, 0.0, 50.0, 50.0]),
            ],
            counts: &[("Dupe", 1), ("Bkg", 0), ("Cls", 0)],
            fix_helps: None,
        },
        // No overlap with any GT: IoU 0 < bg_thr.
        Case {
            name: "bkg",
            cats: 1,
            gts: &[(1, 1, [0.0, 0.0, 10.0, 10.0])],
            dets: &[(1, 1, 0.9, [90.0, 90.0, 10.0, 10.0])],
            counts: &[("Bkg", 1), ("Loc", 0), ("Cls", 0)],
            fix_helps: None,
        },
        // Same-class IoU 900/2500 = 0.36 ∈ [bg_thr, pos_thr] with the small cat
        // GT in image 2, and cross-class IoU 1.0 with the dog GT there. Loc fires
        // first (tidecv: BoxError before ClassError). Image 1 holds a plain TP.
        Case {
            name: "loc over cls",
            cats: 2,
            gts: &[
                (1, 1, [0.0, 0.0, 50.0, 50.0]),
                (2, 1, [0.0, 0.0, 30.0, 30.0]),
                (2, 2, [0.0, 0.0, 50.0, 50.0]),
            ],
            dets: &[
                (1, 1, 0.95, [0.0, 0.0, 50.0, 50.0]),
                (2, 1, 0.9, [0.0, 0.0, 50.0, 50.0]),
            ],
            counts: &[("Loc", 1), ("Cls", 0)],
            fix_helps: None,
        },
        // Same-class IoU 1/3 ≥ bg_thr → Loc; the dog GT at [60, 0] does not
        // overlap the detection, so it cannot be Both.
        Case {
            name: "loc over both",
            cats: 2,
            gts: &[
                (1, 1, [0.0, 0.0, 50.0, 50.0]),
                (1, 2, [60.0, 0.0, 50.0, 50.0]),
            ],
            dets: &[(1, 1, 0.9, [25.0, 0.0, 50.0, 50.0])],
            counts: &[("Loc", 1), ("Both", 0)],
            fix_helps: None,
        },
    ];

    for c in CASES {
        let te = scene(c.cats, c.gts, c.dets);
        for &(key, want) in c.counts {
            assert_eq!(te.counts[key], want, "{}: counts[{key}]", c.name);
        }
        if let Some(key) = c.fix_helps {
            assert!(
                te.delta_ap[key] > 0.0,
                "{}: fixing {key} should improve AP, got {}",
                c.name,
                te.delta_ap[key]
            );
        }
    }
}

/// ΔAP["FP"] ≥ every *suppressing* FP ΔAP (Both, Dupe, Bkg).
///
/// Not Cls or Loc: their fixes can turn an error into a TP for a GT that was
/// otherwise missed, adding recall the FP oracle cannot. tidecv 1.0.1 on this
/// scene: Cls 0.25, FalsePos 0.0 — the Cls fix credits the dog GT.
#[test]
fn test_tide_delta_ap_fp_ge_individuals() {
    // Multiple FP error types in one scene
    let te = scene(
        2,
        &[
            (1, 1, [0.0, 0.0, 50.0, 50.0]),
            (1, 2, [60.0, 0.0, 50.0, 50.0]),
        ],
        &[
            // DT1 cat: matches cat GT (TP)
            (1, 1, 0.95, [0.0, 0.0, 50.0, 50.0]),
            // DT2 dog: far away → Bkg
            (1, 2, 0.8, [150.0, 150.0, 10.0, 10.0]),
            // DT3 cat: wrong class vs dog GT at [60,0,50,50] → cross-IoU=1.0 → Cls
            (1, 1, 0.7, [60.0, 0.0, 50.0, 50.0]),
        ],
    );

    let fp_delta = te.delta_ap["FP"];
    let max_individual = te.delta_ap["Both"]
        .max(te.delta_ap["Dupe"])
        .max(te.delta_ap["Bkg"]);

    assert!(
        fp_delta >= max_individual - 1e-9,
        "ΔAP[FP]={fp_delta:.4} should be ≥ max suppressing individual={max_individual:.4}"
    );
    assert!((fp_delta - 0.0).abs() < 1e-9, "ΔAP[FP]={fp_delta}");
    assert!(
        (te.delta_ap["Cls"] - 0.25).abs() < 1e-9,
        "ΔAP[Cls]={}",
        te.delta_ap["Cls"]
    );
}

/// A category with GTs but zero DTs → only Miss errors, no NaN in ΔAP.
#[test]
fn test_tide_empty_category() {
    // cat(1): 1 GT, 0 DTs → Miss=1, all ΔAP values finite
    let te = scene(1, &[(1, 1, [0.0, 0.0, 50.0, 50.0])], &[]);

    assert_eq!(te.counts["Miss"], 1, "one missed GT");
    assert_eq!(te.counts["Bkg"], 0);

    for (key, &val) in &te.delta_ap {
        assert!(
            val.is_finite(),
            "delta_ap[{key}] should be finite, got {val}"
        );
        assert!(
            val >= 0.0,
            "delta_ap[{key}] should be non-negative, got {val}"
        );
    }
    // Fixing Miss drops the only GT from the denominator, leaving a vacuous
    // AP 0.0 → delta 0.0 (tidecv divides by zero on this scene).
    assert!(
        te.delta_ap["Miss"].abs() < 1e-9,
        "delta_ap[Miss] should be 0.0, got {}",
        te.delta_ap["Miss"]
    );
}

/// `tide_errors` must be independent of the rayon thread count, bitwise, even
/// with tied detection scores spanning multiple images and categories.
///
/// This guards the ordering invariant `tide.rs`'s `Classified::merge` and
/// `classify_detections` doc comments describe: rayon's fold/reduce always
/// merges a `self` covering the earlier contiguous range of `cells` with an
/// `other` covering the later range, which is what keeps
/// `CatData::rank_by_score_desc`'s stable sort tie-breaking equal to a
/// sequential pass no matter how many threads did the work. Every detection
/// below shares its score with another detection in the same category (0.5
/// within category 1, 0.7 within category 2), and the tied detections
/// disagree on match outcome (TP vs. the background FP at image 3 / image 4)
/// — so a tie-break that silently reordered under a different thread count
/// would move a TP relative to an FP and change the resulting AP outright,
/// not just perturb its last bit by chance. Category 1 also carries an
/// uncovered ground truth (image 7 has none of the tied detections, so it is
/// a genuine Miss), which exercises the `ApScratch` buffers the Miss fix
/// reuses.
#[test]
fn tide_errors_is_deterministic_across_thread_counts_with_tied_scores() {
    fn build_gt() -> COCO {
        COCO::from_dataset(dataset(
            (1..=7).map(img).collect(),
            vec![cat(1, "cat1"), cat(2, "cat2")],
            vec![
                ann(1, [0.0, 0.0, 50.0, 50.0]).in_img(1).in_cat(1),
                ann(2, [0.0, 0.0, 50.0, 50.0]).in_img(3).in_cat(1),
                ann(3, [0.0, 0.0, 50.0, 50.0]).in_img(5).in_cat(1),
                // No detection lands in image 7 at all — a genuine Miss.
                ann(4, [0.0, 0.0, 50.0, 50.0]).in_img(7).in_cat(1),
                ann(5, [0.0, 0.0, 50.0, 50.0]).in_img(2).in_cat(2),
                ann(6, [0.0, 0.0, 50.0, 50.0]).in_img(4).in_cat(2),
                ann(7, [0.0, 0.0, 50.0, 50.0]).in_img(6).in_cat(2),
            ],
        ))
    }

    fn build_dt() -> COCO {
        COCO::from_dataset(dataset(
            (1..=7).map(img).collect(),
            vec![cat(1, "cat1"), cat(2, "cat2")],
            vec![
                // Category 1, all tied at score 0.5: TP, FP (background), TP.
                det(101, [0.0, 0.0, 50.0, 50.0], 0.5).in_img(1).in_cat(1),
                det(102, [200.0, 200.0, 10.0, 10.0], 0.5)
                    .in_img(3)
                    .in_cat(1),
                det(103, [0.0, 0.0, 50.0, 50.0], 0.5).in_img(5).in_cat(1),
                // Category 2, all tied at score 0.7: TP, FP (background), TP.
                det(104, [0.0, 0.0, 50.0, 50.0], 0.7).in_img(2).in_cat(2),
                det(105, [300.0, 300.0, 10.0, 10.0], 0.7)
                    .in_img(4)
                    .in_cat(2),
                det(106, [0.0, 0.0, 50.0, 50.0], 0.7).in_img(6).in_cat(2),
            ],
        ))
    }

    fn tide_on(threads: usize) -> hotcoco::TideErrors {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        pool.install(|| {
            let mut ev = COCOeval::new(build_gt(), build_dt(), IouType::Bbox);
            ev.evaluate().expect("evaluable inputs");
            ev.tide_errors(0.5, 0.1).expect("tide_errors failed")
        })
    }

    let baseline = tide_on(1);
    for threads in [2usize, 4] {
        let many = tide_on(threads);

        assert_eq!(
            baseline.ap_base.to_bits(),
            many.ap_base.to_bits(),
            "ap_base differs between 1 thread ({}) and {threads} threads ({})",
            baseline.ap_base,
            many.ap_base
        );

        assert_eq!(
            baseline.delta_ap.keys().collect::<Vec<_>>(),
            many.delta_ap.keys().collect::<Vec<_>>(),
            "delta_ap keys differ between 1 thread and {threads} threads"
        );
        for (key, &a) in &baseline.delta_ap {
            let b = many.delta_ap[key];
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "delta_ap[{key}] differs between 1 thread ({a}) and {threads} threads ({b})"
            );
        }

        assert_eq!(
            baseline.counts, many.counts,
            "counts differ between 1 thread and {threads} threads"
        );
    }
}

/// The five FP error types partition every unmatched, non-ignored detection.
///
/// `classify_fp` is total — it returns one of Cls/Loc/Both/Dupe/Bkg for every
/// false positive — so their counts must sum to exactly the number of FPs, and
/// `counts` must hold no sixth key. That second half matters because `counts` is a
/// `HashMap<String, u64>` keyed by a stringified enum: a typo'd or renamed key
/// would silently create a new bucket rather than fail to compile, and every
/// existing test asserts individual counts, which cannot see an extra one.
#[test]
fn tide_fp_types_partition_the_false_positives() {
    const FP_TYPES: [&str; 5] = ["Cls", "Loc", "Both", "Dupe", "Bkg"];

    let gt = COCO::new(&fixtures_dir().join("edge_gt.json")).unwrap();
    let dt = gt.load_res(&fixtures_dir().join("edge_dt.json")).unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Bbox);
    ev.evaluate().expect("evaluable inputs");
    let te = ev.tide_errors(0.5, 0.1).expect("tide_errors");

    // No key outside the documented set. `Miss` is a false *negative* and is
    // counted separately, so it is allowed but not part of the FP partition.
    const ALL_KEYS: [&str; 6] = ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"];
    for key in te.counts.keys() {
        assert!(
            ALL_KEYS.contains(&key.as_str()),
            "unexpected error-type key {key:?} in counts; the enum and the map have drifted"
        );
    }

    // Count the detections that are genuinely false positives at this threshold:
    // not matched, not ignored. OID's group-of absorption and LVIS's
    // not-exhaustive rule both work by setting `dt_ignore`, so this stays correct
    // for those modes too.
    let t_idx = ev
        .params
        .iou_thr_idx(0.5)
        .expect("0.5 is in the default grid");
    let target_area = ev.params.area_ranges[ev.params.all_area_idx()].range;

    let mut expected_fps = 0u64;
    for e in ev.eval_imgs().iter().flatten() {
        if e.area_rng != target_area {
            continue;
        }
        for d in 0..e.dt_ids.len() {
            if !e.dt_matched[(t_idx, d)] && !e.dt_ignore[(t_idx, d)] {
                expected_fps += 1;
            }
        }
    }

    let classified: u64 = FP_TYPES
        .iter()
        .map(|k| te.counts.get(*k).copied().unwrap_or(0))
        .sum();

    assert_eq!(
        classified, expected_fps,
        "FP types sum to {classified} but there are {expected_fps} unmatched, \
         non-ignored detections; counts = {:?}",
        te.counts
    );

    // `FP` and `FN` are tidecv's special oracles. Both are pure improvements —
    // suppressing FPs can only raise precision, shrinking the denominator can
    // only raise recall — so neither delta may be negative. And since `FP`
    // suppresses *every* false positive, it dominates each per-type fix that is
    // itself a pure suppression (Bkg/Both/Dupe; not Loc/Cls, whose fixes gain
    // recall by flipping to TP).
    let fp = te.delta_ap["FP"];
    let fnv = te.delta_ap["FN"];
    assert!(fp >= 0.0, "FP oracle must not lower AP, got {fp}");
    assert!(fnv >= 0.0, "FN oracle must not lower AP, got {fnv}");
    for k in ["Bkg", "Both", "Dupe"] {
        let per_type = te.delta_ap[k];
        assert!(
            fp >= per_type - 1e-12,
            "suppressing all FPs must dominate suppressing only {k}: {fp} < {per_type}"
        );
    }
}

/// tidecv's `BestGTMatch` rule on the four scenes the module doc's script runs,
/// one row per scene under the script's own name. Every number is tidecv
/// 1.0.1's output.
#[test]
fn tidecv_best_gt_match_cases() {
    struct Case {
        name: &'static str,
        gts: &'static [(u64, [f64; 4])],
        dets: &'static [(u64, f64, [f64; 4])],
        counts: &'static [(&'static str, u64)],
        ap_base: f64,
        delta_ap: &'static [(&'static str, f64)],
    }
    const CASES: &[Case] = &[
        // The reviewer's reproducer. The `Loc` error targets a ground truth an
        // earlier detection already matched, so tidecv suppresses it rather
        // than promoting it; promoting it gave three TPs against two GTs (dAP
        // 0.2475).
        Case {
            name: "reviewer_loc",
            gts: &[
                (1, [10.0, 10.0, 40.0, 40.0]),
                (1, [120.0, 120.0, 40.0, 40.0]),
            ],
            dets: &[
                (1, 0.9, [10.0, 10.0, 40.0, 40.0]),
                (1, 0.8, [30.0, 30.0, 40.0, 40.0]), // IoU 1/7 with GT 1, which is taken
                (1, 0.7, [300.0, 300.0, 40.0, 40.0]),
                (1, 0.6, [120.0, 120.0, 40.0, 40.0]),
            ],
            counts: &[("Loc", 1), ("Bkg", 1)],
            ap_base: 0.752475,
            delta_ap: &[("Loc", 0.082508), ("Bkg", 0.082508), ("Miss", 0.0)],
        },
        // A fixed `Cls` error becomes a TP for the ground truth's category (1),
        // and leaves the detection's own category (2) without its false
        // positive. Crediting it to category 2 instead gave dAP 0.25: category
        // 2 went 0.5 → 1.0 while category 1 stayed at 0.
        Case {
            name: "cls_lands_in_gt_cat",
            gts: &[(1, [0.0, 0.0, 50.0, 50.0]), (2, [100.0, 0.0, 50.0, 50.0])],
            dets: &[
                (2, 0.9, [0.0, 0.0, 50.0, 50.0]), // IoU 1.0 with the category-1 GT
                (2, 0.5, [100.0, 0.0, 50.0, 50.0]),
            ],
            counts: &[("Cls", 1)],
            ap_base: 0.25,
            delta_ap: &[("Cls", 0.75)],
        },
        // Two `Loc` errors target the same unmatched GT; only the higher-scoring
        // one (0.9) becomes a TP and the other (0.7) is dropped. Promoting both
        // inflated the curve with a third TP for a GT that can be recovered
        // once. tidecv fixes a Miss by dropping the GT from the denominator
        // (`MissedError.fix()` returns `(class, -1)`); injecting a top-scoring
        // TP instead read 0.383168 here.
        Case {
            name: "two_loc_one_gt",
            gts: &[
                (1, [0.0, 0.0, 40.0, 40.0]),
                (1, [200.0, 200.0, 40.0, 40.0]),
                (1, [400.0, 0.0, 40.0, 40.0]),
            ],
            dets: &[
                (1, 0.9, [20.0, 20.0, 40.0, 40.0]), // IoU 1/7 with GT 1
                (1, 0.8, [300.0, 400.0, 40.0, 40.0]),
                (1, 0.7, [20.0, 0.0, 40.0, 40.0]), // IoU 1/3 with GT 1
                (1, 0.6, [200.0, 200.0, 40.0, 40.0]),
            ],
            counts: &[("Loc", 2), ("Miss", 1)],
            ap_base: 0.084158,
            delta_ap: &[("Loc", 0.470297), ("Bkg", 0.028053), ("Miss", 0.042079)],
        },
        // The per-GT winner is chosen across `Loc` and `Cls` together. A `Cls`
        // error (0.9) outranks a `Loc` error (0.8) on the same GT, so fixing
        // `Loc` alone suppresses the `Loc` error rather than promoting it, and
        // fixing `Cls` adds the TP to category 1 while the `Loc` error stays a
        // false positive there.
        Case {
            name: "cls_outranks_loc_on_one_gt",
            gts: &[
                (1, [0.0, 0.0, 40.0, 40.0]),
                (1, [200.0, 200.0, 40.0, 40.0]),
                (2, [400.0, 400.0, 40.0, 40.0]),
            ],
            dets: &[
                (2, 0.9, [0.0, 0.0, 40.0, 40.0]),   // Cls on GT 1
                (1, 0.8, [20.0, 20.0, 40.0, 40.0]), // Loc on GT 1
                (1, 0.6, [200.0, 200.0, 40.0, 40.0]),
                (2, 0.5, [400.0, 400.0, 40.0, 40.0]),
            ],
            counts: &[("Cls", 1), ("Loc", 1)],
            ap_base: 0.376238,
            delta_ap: &[("Loc", 0.126238), ("Cls", 0.541254), ("Miss", 0.0)],
        },
    ];

    for c in CASES {
        let te = tide(c.gts, c.dets);
        for &(key, want) in c.counts {
            assert_eq!(te.counts[key], want, "{}: counts[{key}]", c.name);
        }
        assert!(
            (te.ap_base - c.ap_base).abs() < TOL,
            "{}: ap_base = {}, tidecv = {}",
            c.name,
            te.ap_base,
            c.ap_base
        );
        for &(key, want) in c.delta_ap {
            let got = te.delta_ap[key];
            assert!(
                (got - want).abs() < TOL,
                "{}: dAP[{key}] = {got:.6}, tidecv = {want:.6}",
                c.name
            );
        }
    }
}
