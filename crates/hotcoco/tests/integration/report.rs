//! What a finished run reports: `results()`, `report()`, provenance, and the
//! self-explaining parameter archive.
//!
//! Custom parameters, oriented boxes, and Open Images make a run
//! `Provenance::Extension`; a float32 copy of the reference grids does not.

#![allow(clippy::unwrap_used)]

use hotcoco::params::IouType;
use hotcoco::report::Provenance;
use hotcoco::{COCO, COCOeval, Hierarchy};

use crate::support::{fixture_eval, fixtures_dir};

// ---------------------------------------------------------------------------
// EvalReport
// ---------------------------------------------------------------------------

/// The standard bbox fixture pair, loaded but not evaluated.
///
/// Left unrun because the provenance tests below adjust `params` first, which
/// only means anything before `run()`. Callers that just want the numbers use
/// [`bbox_eval_on_fixtures`].
fn load_bbox_fixtures() -> COCOeval {
    let coco_gt = COCO::new(&fixtures_dir().join("gt.json")).expect("Failed to load GT");
    let coco_dt = coco_gt
        .load_res(&fixtures_dir().join("dt.json"))
        .expect("Failed to load DT");
    COCOeval::new(coco_gt, coco_dt, IouType::Bbox)
}

/// [`load_bbox_fixtures`] run to completion.
fn bbox_eval_on_fixtures() -> COCOeval {
    let mut ev = load_bbox_fixtures();
    ev.run().expect("evaluable inputs");
    ev
}

// ---------------------------------------------------------------------------
// Comparability predicate
//
// `reference_deviations()` is the single fact behind both the summarize()
// warnings and `Provenance`. Only its OBB branch had a test; the rest were
// unverified, which is exactly the shape of defect this repo keeps producing —
// a guard that looks green and checks nothing. One test per branch, each
// asserting that a run which *should* be downgraded actually is.
// ---------------------------------------------------------------------------

/// Run to completion and report whether `report()` calls the result comparable.
fn provenance_of(mut ev: COCOeval) -> Provenance {
    ev.run().expect("evaluable inputs");
    ev.report().expect("report() succeeds").provenance
}

// ---------------------------------------------------------------------------
// F — a float32-rounded threshold grid is evaluated as given
// ---------------------------------------------------------------------------

/// The default grid as `torch.linspace` builds it, read back as `f64`.
fn through_f32(grid: &[f64]) -> Vec<f64> {
    grid.iter().map(|&x| f64::from(x as f32)).collect()
}

// ─── results export ──────────────────────────────────────────────────

#[test]
fn test_results_returns_metrics() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.run().expect("evaluable inputs");

    // Without per-class
    let results = ev
        .results(false)
        .expect("results() should succeed after run()");
    assert_eq!(results.metrics.len(), 12);
    assert!(results.per_class.is_none());
    assert_eq!(results.params.iou_thresholds.len(), 10);
    assert_eq!(results.params.max_dets, vec![1, 10, 100]);
    assert_eq!(results.params.eval_mode, "coco");

    // With per-class
    let results = ev.results(true).expect("results() should succeed");
    assert!(results.per_class.is_some());
    assert!(!results.per_class.as_ref().unwrap().is_empty());
}

#[test]
fn test_results_errors_before_summarize() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    assert!(ev.results(false).is_err());
}

#[test]
fn test_results_save_roundtrip() {
    let gt_path = fixtures_dir().join("gt.json");
    let dt_path = fixtures_dir().join("dt.json");
    let coco_gt = COCO::new(&gt_path).expect("Failed to load GT");
    let coco_dt = coco_gt.load_res(&dt_path).expect("Failed to load DT");

    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.run().expect("evaluable inputs");

    let results = ev.results(true).unwrap();
    let json = results.to_json().unwrap();

    // Verify it's valid JSON with expected structure
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(parsed["params"]["iou_type"].is_string());
    assert!(parsed["metrics"]["AP"].is_number());
    assert!(parsed["per_class"].is_object());

    // Save to file and verify roundtrip
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("results.json");
    results.save(&path).unwrap();
    let contents = std::fs::read_to_string(&path).unwrap();
    let file_parsed: serde_json::Value = serde_json::from_str(&contents).unwrap();
    assert_eq!(parsed, file_parsed);
}

// ---------------------------------------------------------------------------
// Public API surface
// ---------------------------------------------------------------------------

/// The crate-root API surface 1.0 commits to.
///
/// Naming each type *is* the assertion — this file stops compiling if a path
/// stops resolving. These are the paths real code uses, and unlike the module
/// paths they are stable from 1.0 onward.
///
/// 1.0 renamed `eval` to `detection` and moved `hierarchy`, `healthcheck`, the
/// statistics DTOs, and `counts` — with **no compatibility aliases**. 0.x is
/// pre-release under SemVer, so the old module paths carried no stability
/// promise; carrying them through 1.x would have meant a multi-year obligation
/// for a surface nothing depended on. The crate-root re-exports below absorbed
/// every one of those moves, so most code needed no edit at all.
///
/// `cargo-semver-checks` (`just semver`) covers the same ground mechanically
/// against the published release; this catches it without needing the network.
#[test]
fn crate_root_api_surface_resolves() {
    let gt_path = fixtures_dir().join("gt.json");
    let coco = COCO::new(&gt_path).expect("Failed to load GT");
    let hierarchy = Hierarchy::from_categories(&coco.dataset.categories);
    let _expanded = hotcoco::detection::expand::expand_annotations(&coco, &hierarchy);

    let _: Option<hotcoco::COCOeval> = None;
    let _: Option<hotcoco::EvalImg> = None;
    let _: Option<hotcoco::AccumulatedEval> = None;
    let _: Option<hotcoco::EvalShape> = None;
    let _: Option<hotcoco::EvalMode> = None;
    let _: Option<hotcoco::EvalParams> = None;
    let _: Option<hotcoco::EvalResults> = None;
    let _: Option<hotcoco::ConfusionMatrix> = None;
    let _: Option<hotcoco::TideErrors> = None;
    let _: Option<hotcoco::SliceResult> = None;
    let _: Option<hotcoco::ComparisonResult> = None;
    let _: Option<hotcoco::BootstrapCI> = None;
    let _: Option<hotcoco::CalibrationBin> = None;
    let _: Option<hotcoco::Hierarchy> = None;
    let _: Option<hotcoco::HealthReport> = None;
    let _: Option<hotcoco::Finding> = None;
    let _: Option<hotcoco::Layer> = None;
    let _: Option<hotcoco::DatasetSummary> = None;
    let _: Option<hotcoco::SummaryStats> = None;
    let _: Option<hotcoco::CategoryStats> = None;
    let _: Option<hotcoco::DatasetStats> = None;
    let _: Option<hotcoco::EvalReport> = None;
    let _: Option<hotcoco::Provenance> = None;

    // The functional layer is reachable by its own path, not only through a driver.
    let ap = hotcoco::metrics::counts::average_precision(&[0.9], &[true], None, 1, &[0.0, 1.0]);
    assert!(ap.is_finite());
    let bins = hotcoco::metrics::calibration::calibration_curve(&[0.9], &[true], 4);
    assert_eq!(bins.len(), 4);
    let cm = hotcoco::metrics::confusion::confusion_matrix(&[Some(0)], &[Some(0)], 2);
    assert_eq!(cm.len(), 9);
    let (rows, _) = hotcoco::primitives::assign::lsap(&[1.0, 2.0, 3.0, 4.0], 2, 2, false);
    assert_eq!(rows.len(), 2);
}

/// `results()` is a projection of `report()`, so the two can never disagree
/// about a metric. Asserting it here is what makes the projection worth having.
#[test]
fn test_report_and_results_agree_on_metrics() {
    let ev = bbox_eval_on_fixtures();
    let report = ev.report().expect("report");
    let results = ev.results(true).expect("results");

    assert_eq!(report.metrics.len(), results.metrics.len());
    for (key, value) in &results.metrics {
        assert_eq!(
            hotcoco::metrics::or_missing(report.metrics[key]),
            *value,
            "metric {key} differs between report() and results()"
        );
    }

    let per_class = results.per_class.expect("per_class requested");
    assert_eq!(per_class.len(), report.per_class.len());
    for (name, ap) in &per_class {
        assert_eq!(report.per_class[name]["AP"], *ap, "per-class AP for {name}");
    }
}

/// The serialized shape of `EvalResults` is a compatibility contract — users
/// parse saved result files — so re-basing it on `EvalReport` must not move it.
#[test]
fn test_eval_results_json_shape_is_stable() {
    let ev = bbox_eval_on_fixtures();
    let parsed: serde_json::Value =
        serde_json::from_str(&ev.results(true).expect("results").to_json().expect("json"))
            .expect("valid json");

    let obj = parsed.as_object().expect("top level is an object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "hotcoco_version",
            "metrics",
            "params",
            "per_class",
            "provenance",
            "reference_deviations"
        ],
        "EvalResults gained or lost a top-level key"
    );

    // Provenance has to survive into the archived artifact, not just the live
    // process: this is the file users keep, diff, and come back to.
    assert_eq!(
        parsed["provenance"], "parity_verified",
        "default bbox params on the standard fixture are reference-comparable"
    );

    let mut param_keys: Vec<&str> = parsed["params"]
        .as_object()
        .expect("params object")
        .keys()
        .map(String::as_str)
        .collect();
    param_keys.sort_unstable();
    assert_eq!(
        param_keys,
        [
            "area_ranges",
            "eval_mode",
            "iou_thresholds",
            "iou_type",
            "kpt_oks_sigmas",
            "max_dets",
            "recall_thresholds",
            "reference_deviations",
            "use_cats"
        ],
        "EvalParams gained or lost a key"
    );

    // A parity-verified run archives an *empty* deviation list — present, so a
    // reader can tell "no deviations" from "not recorded".
    assert_eq!(
        parsed["params"]["reference_deviations"],
        serde_json::json!([]),
        "default bbox params must archive an empty deviation list"
    );

    // `per_class: None` must stay absent rather than serialize as null.
    let without: serde_json::Value =
        serde_json::from_str(&ev.results(false).expect("results").to_json().expect("json"))
            .expect("valid json");
    assert!(
        without
            .as_object()
            .expect("object")
            .get("per_class")
            .is_none(),
        "per_class must be omitted, not null, when not requested"
    );
}

/// bbox/segm/keypoints are checked against pycocotools; oriented boxes have no
/// reference implementation, so they must not claim to be benchmark-standard.
#[test]
fn test_report_provenance_marks_obb_as_extension() {
    let ev = bbox_eval_on_fixtures();
    let report = ev.report().expect("report");
    assert_eq!(report.task, "detection");
    assert_eq!(report.provenance, hotcoco::Provenance::ParityVerified);
    assert!(report.provenance.is_benchmark_standard());

    let coco_gt = COCO::new(&fixtures_dir().join("gt.json")).expect("GT");
    let coco_dt = coco_gt
        .load_res(&fixtures_dir().join("dt.json"))
        .expect("DT");
    let mut obb = COCOeval::new(coco_gt, coco_dt, IouType::Obb);
    obb.run().expect("evaluable inputs");
    let obb_report = obb.report().expect("report");
    assert_eq!(obb_report.provenance, hotcoco::Provenance::Extension);
    assert!(
        !obb_report.provenance.is_benchmark_standard(),
        "OBB has no reference implementation and must not read as leaderboard-comparable"
    );
}

/// Curves carry the aggregate slice a chart draws — one PR curve per IoU
/// threshold plus the shared x-axis — not the full T*R*K*A*M tensor.
#[test]
fn test_report_curves_are_the_aggregate_slice() {
    let ev = bbox_eval_on_fixtures();
    let report = ev.report().expect("report");
    let acc = ev.accumulated().expect("accumulated");

    assert_eq!(
        report.curves.len(),
        ev.params.iou_thrs.len() + 1,
        "one curve per IoU threshold, plus rec_thrs"
    );
    let rec_thrs = &report.curves["rec_thrs"];
    assert_eq!(rec_thrs.len(), acc.shape.r);
    for thr in &ev.params.iou_thrs {
        let curve = &report.curves[&format!("pr@{thr:.2}")];
        assert_eq!(
            curve.len(),
            acc.shape.r,
            "curve is indexed by recall threshold"
        );
    }

    // Precision is a fraction or the -1 "no data" sentinel — never anything else.
    for (name, curve) in &report.curves {
        if name == "rec_thrs" {
            continue;
        }
        for &v in curve {
            assert!((0.0..=1.0).contains(&v) || v == -1.0, "{name} has {v}");
        }
    }
}

#[test]
fn test_report_requires_summarize() {
    let coco_gt = COCO::new(&fixtures_dir().join("gt.json")).expect("GT");
    let coco_dt = coco_gt
        .load_res(&fixtures_dir().join("dt.json"))
        .expect("DT");
    let ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    assert!(
        ev.report().is_err(),
        "report() before summarize() must error"
    );
}

#[test]
fn default_params_are_parity_verified() {
    // The control. Without this, every assertion below could pass because
    // `report()` downgrades unconditionally.
    assert_eq!(
        provenance_of(load_bbox_fixtures()),
        Provenance::ParityVerified
    );
}

/// `provenance()` is the accessor renderers read; `report()` is what everything
/// else reads. They must be the same bit.
///
/// Worth its own test because the failure is silent and asymmetric: renderers
/// never build a report, so a drift would put a parity-verified badge on an
/// extension run with every assertion above still green.
#[test]
fn provenance_accessor_agrees_with_report() {
    let mut verified = load_bbox_fixtures();
    verified.run().expect("evaluable inputs");
    assert_eq!(
        verified.provenance(),
        verified.report().expect("report() succeeds").provenance,
        "accessor and report disagree on a default run"
    );
    assert_eq!(verified.provenance(), Provenance::ParityVerified);

    let mut extension = load_bbox_fixtures();
    extension.params.iou_thrs = vec![0.5, 0.75];
    extension.run().expect("evaluable inputs");
    assert_eq!(
        extension.provenance(),
        extension.report().expect("report() succeeds").provenance,
        "accessor and report disagree on a custom-parameter run"
    );
    // The sharp case: still `IouType::Bbox` in plain COCO mode. A renderer that
    // derived provenance from the eval mode or geometry would call this verified.
    assert_eq!(extension.provenance(), Provenance::Extension);
}

#[test]
fn custom_iou_thrs_downgrade_to_extension() {
    let mut ev = load_bbox_fixtures();
    ev.params.iou_thrs = vec![0.5, 0.75];
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn custom_max_dets_downgrade_to_extension() {
    let mut ev = load_bbox_fixtures();
    ev.params.max_dets = vec![1, 10, 50];
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn custom_area_range_labels_downgrade_to_extension() {
    let mut ev = load_bbox_fixtures();
    for (i, ar) in ev.params.area_ranges.iter_mut().enumerate() {
        ar.label = format!("bucket{i}");
    }
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

/// The gap the audit found: the Python `areaRng` setter preserves labels, so a
/// user redefining "small" changed APs/APm/APl while the label-only check saw
/// nothing and the run still claimed parity.
#[test]
fn custom_area_range_bounds_downgrade_even_with_default_labels() {
    let mut ev = load_bbox_fixtures();
    let labels_before: Vec<String> = ev
        .params
        .area_ranges
        .iter()
        .map(|ar| ar.label.clone())
        .collect();

    for ar in &mut ev.params.area_ranges {
        if ar.label == "small" {
            ar.range = [0.0, 100.0];
        }
    }

    let labels_after: Vec<String> = ev
        .params
        .area_ranges
        .iter()
        .map(|ar| ar.label.clone())
        .collect();
    assert_eq!(
        labels_before, labels_after,
        "the point of this test is that labels are unchanged"
    );

    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn custom_rec_thrs_downgrade_to_extension() {
    let mut ev = load_bbox_fixtures();
    // The 11-point VOC grid instead of COCO's 101 points.
    ev.params.rec_thrs = (0..=10).map(|i| f64::from(i) / 10.0).collect();
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn class_agnostic_pooling_downgrades_to_extension() {
    let mut ev = load_bbox_fixtures();
    ev.params.use_cats = false;
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn custom_kpt_oks_sigmas_downgrade_to_extension() {
    // The bbox fixture is fine here: the guard is `iou_type == Keypoints &&
    // sigmas != default`, which does not consult the annotations.
    let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
    let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
    let mut ev = COCOeval::new(gt, dt, IouType::Keypoints);
    ev.params.kpt_oks_sigmas = vec![0.05; ev.params.kpt_oks_sigmas.len()];
    assert_eq!(provenance_of(ev), Provenance::Extension);
}

#[test]
fn open_images_downgrades_to_extension() {
    let gt = COCO::new(&fixtures_dir().join("gt.json")).unwrap();
    let dt = gt.load_res(&fixtures_dir().join("dt.json")).unwrap();
    assert_eq!(
        provenance_of(COCOeval::new_oid(gt, dt, None)),
        Provenance::Extension
    );
}

// ---------------------------------------------------------------------------
// E — EvalParams archives the whole configuration, deviations included
// ---------------------------------------------------------------------------

/// A saved `Extension` run must carry its own explanation: the archive holds
/// the recall grid, `use_cats`, the OKS sigmas, and the deviation strings that
/// drove the provenance bit.
#[test]
fn eval_params_archive_is_self_explaining() {
    let mut ev = fixture_eval();
    ev.params.iou_thrs = vec![0.25, 0.75]; // a deliberate deviation
    ev.run().expect("evaluable inputs");

    let results = ev.results(false).unwrap();
    assert_eq!(results.params.recall_thresholds, ev.params.rec_thrs);
    assert!(results.params.use_cats);
    assert_eq!(results.params.kpt_oks_sigmas, ev.params.kpt_oks_sigmas);
    assert!(
        !results.params.reference_deviations.is_empty(),
        "custom iou_thrs is a deviation and the archive must say so"
    );
    assert!(
        results
            .params
            .reference_deviations
            .iter()
            .any(|d| d.contains("iou_thrs")),
        "the deviation names the parameter: {:?}",
        results.params.reference_deviations
    );

    // And the archived strings are the same ones the live predicate returns.
    assert_eq!(
        results.params.reference_deviations,
        ev.reference_deviations()
    );
}

/// torchmetrics hands every COCO backend `f32` grids, and pycocotools evaluates
/// them as given (`tests/test_parity.py`, bit for bit). The grid stays as set
/// and the run is not a deviation, so it stays `ParityVerified`.
#[test]
fn float32_grids_are_kept_and_not_a_deviation() {
    let mut ev = fixture_eval();
    let iou = through_f32(&ev.params.iou_thrs);
    let rec = through_f32(&ev.params.rec_thrs);
    assert_ne!(iou, ev.params.iou_thrs, "fixture must drift");
    ev.params.iou_thrs = iou.clone();
    ev.params.rec_thrs = rec.clone();
    ev.run().expect("evaluable inputs");

    assert_eq!(ev.params.iou_thrs, iou);
    assert_eq!(ev.params.rec_thrs, rec);
    let deviations = ev.reference_deviations();
    assert!(deviations.is_empty(), "{deviations:?}");
    assert_eq!(ev.provenance(), hotcoco::Provenance::ParityVerified);
    let stats = ev.stats().unwrap();
    assert!(
        stats[1] >= 0.0 && stats[2] >= 0.0,
        "AP50/AP75 found: {stats:?}"
    );
}

/// One grid rounded alone is still the default: the two grids are judged
/// independently.
#[test]
fn a_single_rounded_grid_is_not_a_deviation() {
    let mut ev = fixture_eval();
    ev.params.rec_thrs = through_f32(&ev.params.rec_thrs);
    let deviations = ev.reference_deviations();
    assert!(deviations.is_empty(), "{deviations:?}");
}

/// A grid within the rounding allowance but off at a headline threshold is
/// flagged: `AP50` would print -1.000, and the message says so.
#[test]
fn a_rounded_grid_that_loses_ap50_is_still_flagged() {
    let mut ev = fixture_eval();
    ev.params.iou_thrs[0] += 5e-7; // inside 1e-6, outside `iou_thr_idx`'s 1e-9
    let deviations = ev.reference_deviations();
    assert_eq!(deviations.len(), 1, "{deviations:?}");
    assert!(
        deviations[0].starts_with("iou_thrs differ from default"),
        "{deviations:?}"
    );
    ev.run().expect("evaluable inputs");
    assert_eq!(
        ev.stats().unwrap()[1],
        -1.0,
        "AP50 is not found on this grid"
    );
}

/// A grid off by more than rounding keeps the generic message.
#[test]
fn a_grid_off_by_more_than_rounding_is_still_flagged() {
    let mut ev = fixture_eval();
    ev.params.iou_thrs[3] += 2e-6;
    let deviations = ev.reference_deviations();
    assert_eq!(deviations.len(), 1, "{deviations:?}");
    assert!(
        deviations[0].starts_with("iou_thrs differ from default"),
        "{deviations:?}"
    );
}
