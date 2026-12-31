//! Tracking behavior Python does not check: the Rust API's error messages
//! and readers, the MOTChallenge text parser's edge cases, and the stated
//! deviation for zero-confidence ground truth.
//!
//! Parity against TrackEval (every field, the inputs it refuses, merging,
//! folders, the report) is `tests/test_parity_tracking.py`, through the
//! bindings; the error kinds per input path are `tests/test_input_errors.py`.

use hotcoco::error::Error;
use hotcoco::tracking::{Benchmark, TrackingEval};

#[test]
fn a_malformed_text_file_is_bad_input_naming_the_line() {
    let dir = tempfile::tempdir().expect("temp dir");
    let seq = dir.path().join("gt").join("s1");
    std::fs::create_dir_all(seq.join("gt")).expect("dirs");
    std::fs::write(seq.join("seqinfo.ini"), "[Sequence]\nseqLength=2\n").expect("ini");
    std::fs::write(seq.join("gt").join("gt.txt"), "1,1,0,0,5,5,1,1,1\n").expect("gt");
    let pred_root = dir.path().join("pred");
    std::fs::create_dir_all(&pred_root).expect("pred dir");
    for (body, needle) in [
        ("1,1,0,0,5,5,1\n2,1,0,0,5\n", "line 2: 5 fields"),
        ("1,1,0,0,five,5,1\n", "\"five\" is not a number"),
    ] {
        std::fs::write(pred_root.join("s1.txt"), body).expect("pred");
        let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5).expect("new");
        match ev.update_folders(&dir.path().join("gt"), &pred_root, None) {
            Err(Error::InvalidInput(m)) => assert!(m.contains(needle), "{m}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
    // Spaces after commas, a trailing comma, and blank lines are read.
    std::fs::write(
        pred_root.join("s1.txt"),
        "1, 1, 0, 0, 5, 5, 0.9,\n\n2 1 0 0 5 5 0.9\n",
    )
    .expect("pred");
    let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5).expect("new");
    ev.update_folders(&dir.path().join("gt"), &pred_root, None)
        .expect("lenient layout");
    assert_eq!(ev.results().expect("run").count.dets, 2);
    // No seqLength.
    std::fs::write(seq.join("seqinfo.ini"), "[Sequence]\nname=s1\n").expect("ini");
    let mut ev = TrackingEval::new(None, 0.5, 0.5).expect("new");
    assert!(matches!(
        ev.update_folders(&dir.path().join("gt"), &pred_root, None),
        Err(Error::InvalidInput(m)) if m.contains("seqLength")
    ));
}

// --- The proposal's error table, row by row, as far as the core raises it.

/// `frame, id, x, y, w, h, conf, class, visibility`.
fn row(frame: f64, id: f64, conf: f64, class: f64) -> [f64; 9] {
    [frame, id, 10.0, 10.0, 20.0, 40.0, conf, class, 1.0]
}

fn one(
    benchmark: Option<Benchmark>,
    gt: &[[f64; 9]],
    pred: &[[f64; 9]],
) -> hotcoco::error::Result<()> {
    let mut ev = TrackingEval::new(benchmark, 0.5, 0.5).expect("new");
    let g: Vec<f64> = gt.iter().flatten().copied().collect();
    let p: Vec<f64> = pred.iter().flatten().copied().collect();
    ev.update("seq-x", &g, 9, &p, 9, 3)
}

fn invalid(r: hotcoco::error::Result<()>) -> String {
    match r {
        Err(Error::InvalidInput(m)) => m,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn the_same_id_twice_in_a_frame_names_sequence_frame_and_ids() {
    let m = invalid(one(
        None,
        &[row(1.0, 1.0, 1.0, 1.0)],
        &[row(2.0, 4.0, 1.0, 1.0), row(2.0, 4.0, 1.0, 1.0)],
    ));
    assert_eq!(
        m,
        "sequence seq-x, frame 2: prediction track id(s) 4 appear more than once"
    );
}

#[test]
fn a_frame_outside_the_sequence_is_bad_input() {
    for frame in [0.0, 4.0] {
        let m = invalid(one(None, &[row(frame, 1.0, 1.0, 1.0)], &[]));
        assert!(m.contains("seq-x") && m.contains("frame"), "{m}");
    }
}

#[test]
fn a_class_outside_the_benchmark_is_bad_input() {
    let b = Some(Benchmark::Mot17);
    assert!(
        invalid(one(
            b,
            &[row(1.0, 1.0, 1.0, 14.0)],
            &[row(1.0, 1.0, 1.0, 1.0)]
        ))
        .contains("class 14")
    );
    assert!(invalid(one(b, &[], &[row(1.0, 1.0, 1.0, 2.0)])).contains("prediction class 2"));
    assert!(one(None, &[], &[row(1.0, 1.0, 1.0, 2.0)]).is_ok());
}

#[test]
fn nan_in_a_box_or_confidence_is_bad_input() {
    let mut nan_box = row(1.0, 1.0, 1.0, 1.0);
    nan_box[3] = f64::NAN;
    assert!(invalid(one(None, &[], &[nan_box])).contains("box value NaN"));
    assert!(invalid(one(None, &[row(1.0, 1.0, f64::NAN, 1.0)], &[])).contains("confidence NaN"));
}

#[test]
fn too_few_columns_or_a_partial_row_is_bad_input() {
    let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5).expect("new");
    let seven = [1.0, 1.0, 0.0, 0.0, 5.0, 5.0, 1.0];
    assert!(invalid(ev.update("s", &seven, 7, &[], 6, 1)).contains("at least 8 columns"));
    assert!(invalid(ev.update("s", &[], 9, &seven[..5], 5, 1)).contains("at least 6 columns"));
    assert!(invalid(ev.update("s", &[], 9, &seven, 6, 1)).contains("not a whole number"));
    assert!(ev.sequence_results().is_empty(), "nothing kept on an error");
}

#[test]
fn an_unknown_benchmark_is_bad_input() {
    for name in ["MOT99", "", "mot17x"] {
        assert!(
            matches!(name.parse::<Benchmark>(), Err(Error::InvalidInput(_))),
            "{name}"
        );
    }
    assert_eq!(
        "mot17".parse::<Benchmark>().expect("any case"),
        Benchmark::Mot17
    );
    for b in [
        Benchmark::Mot15,
        Benchmark::Mot16,
        Benchmark::Mot17,
        Benchmark::Mot20,
    ] {
        assert_eq!(b.as_str().parse::<Benchmark>().expect("round trip"), b);
    }
}

#[test]
fn the_same_sequence_twice_is_bad_input() {
    let mut ev = TrackingEval::new(None, 0.5, 0.5).expect("new");
    let g = row(1.0, 1.0, 1.0, 1.0);
    ev.update("s", &g, 9, &g, 9, 1).expect("first");
    let m = invalid(ev.update("s", &g, 9, &g, 9, 1));
    assert!(m.contains("sequence s"), "{m}");
}

#[test]
fn results_before_any_update_is_invalid_state() {
    let ev = TrackingEval::new(None, 0.5, 0.5).expect("new");
    assert!(matches!(ev.results(), Err(Error::InvalidState(_))));
    assert!(matches!(ev.stats(), Err(Error::InvalidState(_))));
    assert!(matches!(ev.curves(), Err(Error::InvalidState(_))));
    assert!(matches!(ev.report(), Err(Error::InvalidState(_))));
    assert_eq!(ev.summarize_lines(), Vec::<String>::new());
}

#[test]
fn a_threshold_outside_0_to_1_is_bad_input() {
    for (clear, identity) in [(1.5, 0.5), (0.5, -0.1), (f64::NAN, 0.5)] {
        assert!(matches!(
            TrackingEval::new(None, clear, identity),
            Err(Error::InvalidInput(_))
        ));
    }
}

/// With no benchmark, a ground-truth row whose confidence is 0 is evaluated,
/// where TrackEval drops it in every mode: the one way a run departs from the
/// reference, and it says so.
#[test]
fn keeping_a_zero_confidence_row_is_a_stated_deviation() -> Result<(), Error> {
    let pred = [1.0, 5.0, 10.0, 10.0, 20.0, 20.0, 0.9];
    for (conf, deviates) in [(1.0, false), (0.0, true), (0.5, true)] {
        let gt = [1.0, 1.0, 10.0, 10.0, 20.0, 20.0, conf, 1.0];
        let mut ev = TrackingEval::new(None, 0.5, 0.5)?;
        ev.update("s", &gt, 8, &pred, 7, 1)?;
        assert_eq!(
            !ev.reference_deviations().is_empty(),
            deviates,
            "conf {conf}"
        );
        assert_eq!(ev.results()?.count.gt_dets, 1, "the row is kept");

        // A benchmark drops the row, as TrackEval does: nothing to state.
        let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5)?;
        ev.update("s", &gt, 8, &pred, 7, 1)?;
        assert!(ev.reference_deviations().is_empty(), "conf {conf}");
    }
    // Six-column ground truth has no confidence to read.
    let mut ev = TrackingEval::new(None, 0.5, 0.5)?;
    ev.update("s", &[1.0, 1.0, 10.0, 10.0, 20.0, 20.0], 6, &pred, 7, 1)?;
    assert_eq!(ev.reference_deviations(), Vec::<String>::new());

    // And a shard that has one carries it through a merge.
    let mut clean = TrackingEval::new(None, 0.5, 0.5)?;
    clean.update(
        "a",
        &[1.0, 1.0, 10.0, 10.0, 20.0, 20.0, 1.0, 1.0],
        8,
        &pred,
        7,
        1,
    )?;
    let mut marked = TrackingEval::new(None, 0.5, 0.5)?;
    marked.update(
        "b",
        &[1.0, 1.0, 10.0, 10.0, 20.0, 20.0, 0.0, 1.0],
        8,
        &pred,
        7,
        1,
    )?;
    clean.merge(&marked)?;
    assert_eq!(clean.reference_deviations().len(), 1);
    Ok(())
}

// --- M3: MOTS oracle parity, update_sequence, update_dataset, multi-class ---

fn write_mots_folders(
    root: &std::path::Path,
    seq_lengths: &serde_json::Map<String, serde_json::Value>,
    gt_rows: &serde_json::Map<String, serde_json::Value>,
    pred_rows: &serde_json::Map<String, serde_json::Value>,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let gt_root = root.join("gt");
    let pred_root = root.join("pred");
    std::fs::create_dir_all(&pred_root).expect("pred dir");
    for (seq, len_val) in seq_lengths {
        let seq_len = len_val.as_u64().expect("seq_len");
        let seq_dir = gt_root.join(seq);
        std::fs::create_dir_all(seq_dir.join("gt")).expect("seq gt dir");
        std::fs::write(
            seq_dir.join("seqinfo.ini"),
            format!("[Sequence]\nname={seq}\nseqLength={seq_len}\n"),
        )
        .expect("seqinfo");
        let g_lines: Vec<&str> = gt_rows[seq]
            .as_array()
            .expect("gt_rows")
            .iter()
            .map(|v| v.as_str().expect("str"))
            .collect();
        let g_text = if g_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", g_lines.join("\n"))
        };
        std::fs::write(seq_dir.join("gt").join("gt.txt"), g_text).expect("gt.txt");

        let p_lines: Vec<&str> = pred_rows[seq]
            .as_array()
            .expect("pred_rows")
            .iter()
            .map(|v| v.as_str().expect("str"))
            .collect();
        let p_text = if p_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", p_lines.join("\n"))
        };
        std::fs::write(pred_root.join(format!("{seq}.txt")), p_text).expect("pred.txt");
    }
    (gt_root, pred_root)
}

fn assert_report_matches_mots_expected(
    case_name: &str,
    report: &hotcoco::EvalReport,
    ev: &TrackingEval,
    expected_case: &serde_json::Value,
) {
    let combined_exp = expected_case["combined"].as_object().expect("combined");
    for (field, exp_val) in combined_exp {
        if let Some(arr) = exp_val.as_array() {
            let got = &report.curves[field];
            assert_eq!(got.len(), arr.len(), "{case_name} combined curve {field}");
            for (i, (g, e)) in got.iter().zip(arr).enumerate() {
                let ef = e.as_f64().expect("curve float");
                assert!(
                    (*g - ef).abs() <= 1e-12,
                    "{case_name} combined {field}[{i}]: got {g}, expected {ef}"
                );
            }
        } else {
            let ef = exp_val.as_f64().expect("scalar float");
            let gf = report.metrics[field].expect("metric present");
            assert!(
                (gf - ef).abs() <= 1e-12,
                "{case_name} combined {field}: got {gf}, expected {ef}"
            );
        }
    }

    let seqs_exp = expected_case["sequences"].as_object().expect("sequences");
    assert_eq!(
        report.per_group.len(),
        seqs_exp.len(),
        "{case_name} seq count"
    );
    for (seq_name, seq_exp_val) in seqs_exp {
        let seq_exp = seq_exp_val.as_object().expect("seq map");
        let got_group = &report.per_group[seq_name];
        let got_curves = ev
            .sequence_curves(seq_name)
            .expect("sequence_curves")
            .expect("sequence present");
        for (field, exp_val) in seq_exp {
            if let Some(arr) = exp_val.as_array() {
                let got = &got_curves[field];
                assert_eq!(got.len(), arr.len(), "{case_name} {seq_name} {field}");
                for (i, (g, e)) in got.iter().zip(arr).enumerate() {
                    let ef = e.as_f64().expect("curve float");
                    assert!(
                        (*g - ef).abs() <= 1e-12,
                        "{case_name} {seq_name} {field}[{i}]: got {g}, expected {ef}"
                    );
                }
            } else {
                let ef = exp_val.as_f64().expect("scalar float");
                let gf = got_group[field];
                assert!(
                    (gf - ef).abs() <= 1e-12,
                    "{case_name} {seq_name} {field}: got {gf}, expected {ef}"
                );
            }
        }
    }
}

#[test]
fn mots_oracle_cases_match_trackeval_via_folders_and_dataset() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/mots_expected.json");
    let text = std::fs::read_to_string(&fixture_path).expect("read mots_expected.json");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("parse fixture");
    let cases = fixture["cases"].as_object().expect("cases object");
    assert!(cases.len() >= 8);

    for (name, case_val) in cases {
        let dir = tempfile::tempdir().expect("tempdir");
        let (gt_root, pred_root) = write_mots_folders(
            dir.path(),
            case_val["seq_lengths"].as_object().expect("seq_lengths"),
            case_val["gt_rows"].as_object().expect("gt_rows"),
            case_val["pred_rows"].as_object().expect("pred_rows"),
        );

        let mut ev_folders = TrackingEval::new(Some(Benchmark::Mots), 0.5, 0.5).expect("new");
        assert_eq!(
            ev_folders.geometry(),
            hotcoco::tracking::TrackingGeometry::Mask
        );
        let n_seq = ev_folders
            .update_folders(&gt_root, &pred_root, None)
            .unwrap_or_else(|e| panic!("case {name} update_folders failed: {e}"));
        assert_eq!(
            n_seq,
            case_val["seq_lengths"].as_object().expect("map").len()
        );
        assert_eq!(
            ev_folders.provenance(),
            hotcoco::Provenance::ParityVerified,
            "case {name}"
        );
        let r_folders = ev_folders.report().expect("report");
        assert_report_matches_mots_expected(name, &r_folders, &ev_folders, case_val);

        // Also run via io::load_mots + io::load_mots_predictions + update_dataset
        let gt_ds = hotcoco::io::load_mots(&gt_root, None).expect("load_mots");
        let pred_ds = hotcoco::io::load_mots_predictions(&pred_root, None, Some(&gt_ds))
            .expect("load_mots_pred");
        let mut ev_ds = TrackingEval::new(Some(Benchmark::Mots), 0.5, 0.5).expect("new");
        ev_ds
            .update_dataset(&gt_ds, &pred_ds)
            .unwrap_or_else(|e| panic!("case {name} update_dataset failed: {e}"));
        let r_ds = ev_ds.report().expect("report");
        assert_report_matches_mots_expected(name, &r_ds, &ev_ds, case_val);
        assert_eq!(r_folders.metrics, r_ds.metrics, "case {name}");
        assert_eq!(r_folders.per_class, r_ds.per_class, "case {name}");
    }
}

#[test]
fn mots_oracle_error_cases_and_validation_fail_with_invalid_input() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/mots_expected.json");
    let text = std::fs::read_to_string(&fixture_path).expect("read mots_expected.json");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("parse fixture");
    let error_cases = fixture["error_cases"].as_array().expect("error_cases");
    assert!(error_cases.len() >= 8);

    for ec in error_cases {
        let name = ec["name"].as_str().expect("name");
        let dir = tempfile::tempdir().expect("tempdir");
        let (gt_root, pred_root) = write_mots_folders(
            dir.path(),
            ec["seq_lengths"].as_object().expect("seq_lengths"),
            ec["gt_rows"].as_object().expect("gt_rows"),
            ec["pred_rows"].as_object().expect("pred_rows"),
        );
        let mut ev = TrackingEval::new(Some(Benchmark::Mots), 0.5, 0.5).expect("new");
        let res = ev.update_folders(&gt_root, &pred_root, None);
        assert!(
            matches!(res, Err(Error::InvalidInput(_))),
            "error case {name} expected InvalidInput, got {res:?}"
        );
        assert!(ev.sequence_results().is_empty(), "{name} atomic");
    }

    // Deliberate malformed RLE & dimension mismatch tests
    let dir = tempfile::tempdir().expect("tempdir");
    let gt_dir = dir.path().join("gt").join("s1");
    let pred_dir = dir.path().join("pred");
    std::fs::create_dir_all(gt_dir.join("gt")).expect("dirs");
    std::fs::create_dir_all(&pred_dir).expect("pred dir");
    std::fs::write(gt_dir.join("seqinfo.ini"), "[Sequence]\nseqLength=1\n").expect("ini");
    std::fs::write(pred_dir.join("s1.txt"), "").expect("pred");

    // Malformed RLE
    std::fs::write(
        gt_dir.join("gt").join("gt.txt"),
        "1 1 2 4 4 not_a_valid_rle\n",
    )
    .expect("gt");
    let mut ev = TrackingEval::new(Some(Benchmark::Mots), 0.5, 0.5).expect("new");
    assert!(matches!(
        ev.update_folders(&dir.path().join("gt"), &pred_dir, None),
        Err(Error::InvalidInput(_))
    ));

    // Same-frame mask dimension mismatch (4x4 vs 5x5)
    let rle_4 =
        hotcoco::mask::rle_to_string(&hotcoco::mask::encode(&[1u8; 16], 4, 4).expect("encode 4x4"));
    let rle_5 =
        hotcoco::mask::rle_to_string(&hotcoco::mask::encode(&[1u8; 25], 5, 5).expect("encode 5x5"));
    std::fs::write(
        gt_dir.join("gt").join("gt.txt"),
        format!("1 1 2 4 4 {rle_4}\n1 2 2 5 5 {rle_5}\n"),
    )
    .expect("gt");
    assert!(matches!(
        ev.update_folders(&dir.path().join("gt"), &pred_dir, None),
        Err(Error::InvalidInput(m)) if m.contains("dimensions")
    ));
}

#[test]
fn mots_with_box_geometry_and_folder_mask_constraints() {
    use hotcoco::tracking::TrackingGeometry;

    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/mots_expected.json");
    let text = std::fs::read_to_string(&fixture_path).expect("read mots_expected.json");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("parse fixture");
    let case_val = &fixture["cases"]["perfect_match"];

    let dir = tempfile::tempdir().expect("tempdir");
    let (gt_root, pred_root) = write_mots_folders(
        dir.path(),
        case_val["seq_lengths"].as_object().expect("seq_lengths"),
        case_val["gt_rows"].as_object().expect("gt_rows"),
        case_val["pred_rows"].as_object().expect("pred_rows"),
    );

    let mut ev_box =
        TrackingEval::with_geometry(Some(Benchmark::Mots), TrackingGeometry::Box, 0.5, 0.5)
            .expect("with_geometry");
    ev_box
        .update_folders(&gt_root, &pred_root, None)
        .expect("update_folders box on MOTS");
    assert_eq!(ev_box.provenance(), hotcoco::Provenance::Extension);
    assert_ne!(ev_box.reference_deviations(), Vec::<String>::new());
    assert_eq!(ev_box.results().expect("results").clear.mota, 1.0);

    // MOT17 with Mask on update_folders is rejected
    let mut ev_mot17_mask =
        TrackingEval::with_geometry(Some(Benchmark::Mot17), TrackingGeometry::Mask, 0.5, 0.5)
            .expect("with_geometry");
    assert!(matches!(
        ev_mot17_mask.update_folders(&gt_root, &pred_root, None),
        Err(Error::InvalidInput(_))
    ));

    // TrackingGeometry::Mask on update() is rejected
    let mut ev_mask =
        TrackingEval::with_geometry(None, TrackingGeometry::Mask, 0.5, 0.5).expect("new");
    assert!(matches!(
        ev_mask.update("s", &[], 6, &[], 6, 1),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn update_sequence_and_dataset_routing_and_atomic_errors() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, Dataset, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "pedestrian".to_owned(),
        ..Default::default()
    }])
    .expect("classes");

    let make_seq = |name: &str, boxes: Vec<[f64; 4]>, fids: Vec<u64>, tids: Vec<u64>| {
        let n = boxes.len();
        let anns = Annotations::from_columns(
            ObjectColumns::new(vec![1; n])
                .boxes(boxes, BoxFormat::Xywh)
                .frame_ids(fids)
                .track_ids(tids),
        )
        .expect("anns");
        Sequence::new(name, 2, anns)
            .expect("seq")
            .with_classes(classes.clone())
    };

    let s_b = make_seq("seq-b", vec![[0.0, 0.0, 10.0, 10.0]], vec![1], vec![1]);
    let s_a = make_seq("seq-a", vec![[0.0, 0.0, 10.0, 10.0]], vec![1], vec![1]);
    let ds = Dataset::from_sequences(classes.clone(), vec![s_b.clone(), s_a.clone()]).expect("ds");

    // 1. Routing by (sequence_name, frame_id) ignores unknown sequence names
    let pred_seq = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1, 1])
            .boxes(
                vec![
                    [0.0, 0.0, 10.0, 10.0],
                    [0.0, 0.0, 10.0, 10.0],
                    [0.0, 0.0, 10.0, 10.0],
                ],
                BoxFormat::Xywh,
            )
            .scores(vec![0.9, 0.9, 0.9])
            .track_ids(vec![10, 20, 30])
            .frame_ids(vec![1, 1, 1])
            .sequence_names(vec![
                "seq-a".to_owned(),
                "seq-b".to_owned(),
                "seq-extra".to_owned(),
            ]),
    )
    .expect("pred");
    let mut ev1 = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev1.update_dataset(&ds, &pred_seq).expect("update_dataset");
    assert_eq!(ev1.results().expect("results").clear.counts.tp, 2);
    assert_eq!(ev1.results().expect("results").clear.counts.fp, 0);

    // 2. Routing by image_id only
    let img_a1 = ds.sequence("seq-a").expect("seq-a").frames()[0].id();
    let img_b1 = ds.sequence("seq-b").expect("seq-b").frames()[0].id();
    let pred_img = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]],
                BoxFormat::Xywh,
            )
            .scores(vec![0.9, 0.9])
            .track_ids(vec![10, 20])
            .image_ids(vec![img_a1, img_b1]),
    )
    .expect("pred");
    let mut ev2 = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev2.update_dataset(&ds, &pred_img).expect("update_dataset");
    assert_eq!(ev1.results().expect("r1"), ev2.results().expect("r2"));

    // 3. Unknown image_id errors
    let bad_img = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .track_ids(vec![1])
            .image_ids(vec![9999]),
    )
    .expect("bad_img");
    let mut ev_err = TrackingEval::new(None, 0.5, 0.5).expect("new");
    assert!(matches!(
        ev_err.update_dataset(&ds, &bad_img),
        Err(Error::InvalidInput(m)) if m.contains("9999")
    ));

    // 4. Conflicting frame_id and image_id errors
    let conflict = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .track_ids(vec![1])
            .frame_ids(vec![2])
            .image_ids(vec![img_a1]),
    )
    .expect("conflict");
    assert!(matches!(
        ev_err.update_sequence(&s_a, &conflict),
        Err(Error::InvalidInput(_))
    ));

    // 5. Atomic multi-sequence error reports first failing sequence in sorted name order ("seq-a")
    let bad_b = make_seq(
        "seq-b",
        vec![[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]],
        vec![1, 1],
        vec![5, 5],
    );
    let bad_a = make_seq(
        "seq-a",
        vec![[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]],
        vec![1, 1],
        vec![7, 7],
    );
    let bad_ds = Dataset::from_sequences(classes, vec![bad_b, bad_a]).expect("bad_ds");
    let empty_pred = Predictions::from_columns(ObjectColumns::new(Vec::new())).expect("empty");
    let err = ev_err
        .update_dataset(&bad_ds, &empty_pred)
        .expect_err("duplicate id");
    assert!(
        matches!(&err, Error::InvalidInput(m) if m.contains("seq-a")),
        "expected seq-a error deterministically first, got {err:?}"
    );
    assert!(
        matches!(ev_err.results(), Err(Error::InvalidState(_))),
        "atomic update_dataset committed nothing on error"
    );
}

#[test]
fn multi_class_tracking_aggregation_merge_and_duplicate_names() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, Dataset, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    // Two classes, with duplicate names tested separately below.
    let classes = Classes::from_categories(vec![
        Category {
            id: 1,
            name: "car".to_owned(),
            ..Default::default()
        },
        Category {
            id: 2,
            name: "pedestrian".to_owned(),
            ..Default::default()
        },
    ])
    .expect("classes");

    // seq-1: car (1) perfect match; pedestrian (2) absent
    let s1 = Sequence::new(
        "seq-1",
        2,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns1"),
    )
    .expect("s1")
    .with_classes(classes.clone());
    let p1 = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![10])
            .sequence_names(vec!["seq-1".to_owned()]),
    )
    .expect("p1");

    // seq-2: pedestrian (2) has 1 FN (unmatched); car (1) absent
    let s2 = Sequence::new(
        "seq-2",
        3,
        Annotations::from_columns(
            ObjectColumns::new(vec![2])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![2]),
        )
        .expect("anns2"),
    )
    .expect("s2")
    .with_classes(classes.clone());
    let p2 = Predictions::from_columns(ObjectColumns::new(Vec::new())).expect("p2");

    let full_ds = Dataset::from_sequences(classes, vec![s1.clone(), s2.clone()]).expect("ds");
    let mut ev_full = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_full.update_dataset(&full_ds, &p1).expect("full");

    // results()/stats()/curves() error with InvalidState on multi-class runs
    assert!(matches!(ev_full.results(), Err(Error::InvalidState(_))));
    assert!(matches!(ev_full.stats(), Err(Error::InvalidState(_))));
    assert!(matches!(ev_full.curves(), Err(Error::InvalidState(_))));

    let per_cls = ev_full.per_class_results();
    assert_eq!(per_cls.len(), 2);
    assert_eq!(per_cls[&1].0, "car");
    assert_eq!(per_cls[&1].1.clear.mota, 1.0);
    assert_eq!(per_cls[&2].0, "pedestrian");
    assert_eq!(per_cls[&2].1.clear.counts.fn_, 1);

    let report = ev_full.report().expect("report");
    assert_eq!(report.provenance, hotcoco::Provenance::Extension);
    // Macro-averaged HOTA: (1.0 + 0.0) / 2 = 0.5
    assert!((report.metrics["HOTA"].expect("HOTA") - 0.5).abs() < 1e-12);
    // Summed object counts: TP = 1, FN = 1, GT_Dets = 2, Dets = 1
    assert_eq!(report.metrics["CLR_TP"], Some(1.0));
    assert_eq!(report.metrics["CLR_FN"], Some(1.0));
    assert_eq!(report.metrics["GT_Dets"], Some(2.0));
    assert_eq!(report.metrics["Dets"], Some(1.0));
    // per_class populated
    assert_eq!(report.per_class["car"]["MOTA"], 1.0);
    assert_eq!(report.per_class["pedestrian"]["CLR_FN"], 1.0);
    // summary has [car] and [pedestrian] blocks
    let summary_text = report.summary.join("\n");
    assert!(summary_text.contains("[car]"));
    assert!(summary_text.contains("[pedestrian]"));

    // Cross-shard merge where shard 1 only sees class 1 (s1) and shard 2 only sees class 2 (s2)
    let c1 = Classes::from_categories(vec![Category {
        id: 1,
        name: "car".to_owned(),
        ..Default::default()
    }])
    .expect("c1");
    let c2 = Classes::from_categories(vec![Category {
        id: 2,
        name: "pedestrian".to_owned(),
        ..Default::default()
    }])
    .expect("c2");
    let s1_only = Sequence::new("seq-1", 2, s1.annotations().clone())
        .expect("s1")
        .with_classes(c1);
    let s2_only = Sequence::new("seq-2", 3, s2.annotations().clone())
        .expect("s2")
        .with_classes(c2);
    let mut shard1 = TrackingEval::new(None, 0.5, 0.5).expect("s1");
    shard1.update_sequence(&s1_only, &p1).expect("u1");
    let mut shard2 = TrackingEval::new(None, 0.5, 0.5).expect("s2");
    shard2.update_sequence(&s2_only, &p2).expect("u2");
    shard1.merge(&shard2).expect("merge shards");

    let merged_report = shard1.report().expect("merged report");
    assert_eq!(merged_report.metrics, report.metrics);
    assert_eq!(merged_report.per_class, report.per_class);
    assert_eq!(merged_report.per_group, report.per_group);
    assert_eq!(
        ev_full.sequence_curves("seq-1").expect("sc1"),
        shard1.sequence_curves("seq-1").expect("sc1m")
    );

    // Duplicate class names disambiguated as "{name} (id={id})"
    let dup_classes = Classes::from_categories(vec![
        Category {
            id: 1,
            name: "thing".to_owned(),
            ..Default::default()
        },
        Category {
            id: 2,
            name: "thing".to_owned(),
            ..Default::default()
        },
    ])
    .expect("dup");
    let s_dup = Sequence::new(
        "seq-dup",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1, 2])
                .boxes(
                    vec![[0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 5.0, 5.0]],
                    BoxFormat::Xywh,
                )
                .frame_ids(vec![1, 1])
                .track_ids(vec![1, 2]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(dup_classes);
    let mut ev_dup = TrackingEval::new(None, 0.5, 0.5).expect("dup");
    ev_dup.update_sequence(&s_dup, &p2).expect("update");
    assert!(ev_dup.has_duplicate_class_names());
    let dup_report = ev_dup.report().expect("dup report");
    assert!(dup_report.per_class.contains_key("thing (id=1)"));
    assert!(dup_report.per_class.contains_key("thing (id=2)"));
}

#[test]
fn mot17_mask_geometry_unsorted_frames_match_sorted_order() {
    use hotcoco::data::{
        Annotations, Classes, Dataset, Masks, ObjectColumns, Predictions, Sequence,
    };
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    let encode_rect = |h: u32, w: u32, x0: u32, y0: u32, x1: u32, y1: u32| {
        let mut buf = vec![0u8; (h * w) as usize];
        for x in x0..x1 {
            for y in y0..y1 {
                buf[(x * h + y) as usize] = 1;
            }
        }
        hotcoco::mask::encode(&buf, h, w).expect("encode")
    };

    // Frame 1 uses 4x4 masks; Frame 2 uses 6x6 masks, with disjoint objects per frame.
    let f1_tl = encode_rect(4, 4, 0, 0, 2, 2);
    let f1_br = encode_rect(4, 4, 2, 2, 4, 4);
    let f2_tl = encode_rect(6, 6, 0, 0, 2, 2);
    let f2_br = encode_rect(6, 6, 4, 4, 6, 6);

    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "pedestrian".to_owned(),
        ..Default::default()
    }])
    .expect("classes");

    let build_case = |gt_order: &[(u64, u64, &hotcoco::types::Rle)],
                      pred_order: &[(u64, u64, &hotcoco::types::Rle)]| {
        let gt_fids: Vec<u64> = gt_order.iter().map(|r| r.0).collect();
        let gt_tids: Vec<u64> = gt_order.iter().map(|r| r.1).collect();
        let gt_rles: Vec<hotcoco::types::Rle> = gt_order.iter().map(|r| r.2.clone()).collect();
        let anns = Annotations::from_columns(
            ObjectColumns::new(vec![1; gt_order.len()])
                .frame_ids(gt_fids)
                .track_ids(gt_tids)
                .masks(Masks::from_rles(gt_rles).expect("gt masks")),
        )
        .expect("anns");
        let seq = Sequence::new("seq-mask", 2, anns)
            .expect("seq")
            .with_classes(classes.clone());

        let pred_fids: Vec<u64> = pred_order.iter().map(|r| r.0).collect();
        let pred_tids: Vec<u64> = pred_order.iter().map(|r| r.1).collect();
        let pred_rles: Vec<hotcoco::types::Rle> = pred_order.iter().map(|r| r.2.clone()).collect();
        let pred = Predictions::from_columns(
            ObjectColumns::new(vec![1; pred_order.len()])
                .frame_ids(pred_fids)
                .track_ids(pred_tids)
                .scores(vec![0.9; pred_order.len()])
                .sequence_names(vec!["seq-mask".to_owned(); pred_order.len()])
                .masks(Masks::from_rles(pred_rles).expect("pred masks")),
        )
        .expect("pred");
        (seq, pred)
    };

    let (seq_sorted, pred_sorted) = build_case(
        &[
            (1, 1, &f1_tl),
            (1, 2, &f1_br),
            (2, 1, &f2_tl),
            (2, 2, &f2_br),
        ],
        &[
            (1, 10, &f1_tl),
            (1, 20, &f1_br),
            (2, 10, &f2_tl),
            (2, 20, &f2_br),
        ],
    );
    let (seq_unsorted, pred_unsorted) = build_case(
        &[
            (2, 1, &f2_tl),
            (1, 2, &f1_br),
            (2, 2, &f2_br),
            (1, 1, &f1_tl),
        ],
        &[
            (2, 20, &f2_br),
            (1, 10, &f1_tl),
            (2, 10, &f2_tl),
            (1, 20, &f1_br),
        ],
    );

    let mut ev_sorted =
        TrackingEval::with_geometry(Some(Benchmark::Mot17), TrackingGeometry::Mask, 0.5, 0.5)
            .expect("ev_sorted");
    ev_sorted
        .update_sequence(&seq_sorted, &pred_sorted)
        .expect("update_sequence sorted");

    let mut ev_unsorted_seq =
        TrackingEval::with_geometry(Some(Benchmark::Mot17), TrackingGeometry::Mask, 0.5, 0.5)
            .expect("ev_unsorted_seq");
    ev_unsorted_seq
        .update_sequence(&seq_unsorted, &pred_unsorted)
        .expect("update_sequence unsorted");

    let r_sorted = ev_sorted.results().expect("sorted results");
    let r_unsorted_seq = ev_unsorted_seq.results().expect("unsorted seq results");
    assert_eq!(r_sorted, r_unsorted_seq);
    assert_eq!(r_sorted.clear.counts.tp, 4);
    assert_eq!(r_sorted.clear.mota, 1.0);
    assert_eq!(r_sorted.identity.idf1, 1.0);

    let ds_unsorted =
        Dataset::from_sequences(classes.clone(), vec![seq_unsorted]).expect("ds_unsorted");
    let mut ev_unsorted_ds =
        TrackingEval::with_geometry(Some(Benchmark::Mot17), TrackingGeometry::Mask, 0.5, 0.5)
            .expect("ev_unsorted_ds");
    ev_unsorted_ds
        .update_dataset(&ds_unsorted, &pred_unsorted)
        .expect("update_dataset unsorted");
    assert_eq!(
        ev_unsorted_ds.results().expect("unsorted ds results"),
        r_sorted
    );
    assert_eq!(
        ev_unsorted_ds.report().expect("ds report").metrics,
        ev_sorted.report().expect("sorted report").metrics
    );
}

#[test]
fn mixing_legacy_update_and_update_sequence_on_non_default_class() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, Dataset, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let gt_legacy = row(1.0, 1.0, 1.0, 1.0);
    let pred_legacy = row(1.0, 10.0, 1.0, 1.0);

    let classes_2 = Classes::from_categories(vec![Category {
        id: 2,
        name: "car".to_owned(),
        ..Default::default()
    }])
    .expect("classes_2");
    let seq_typed = Sequence::new(
        "seq-typed",
        3,
        Annotations::from_columns(
            ObjectColumns::new(vec![2])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes_2.clone());
    let empty_pred = Predictions::from_columns(ObjectColumns::new(Vec::new())).expect("empty_pred");

    // Order A: legacy update() then typed update_sequence()
    let mut ev_a = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_a.update("seq-legacy", &gt_legacy, 9, &pred_legacy, 9, 2)
        .expect("legacy update");
    ev_a.update_sequence(&seq_typed, &empty_pred)
        .expect("update_sequence");

    // Order B: typed update_sequence() then legacy update()
    let mut ev_b = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_b.update_sequence(&seq_typed, &empty_pred)
        .expect("update_sequence");
    ev_b.update("seq-legacy", &gt_legacy, 9, &pred_legacy, 9, 2)
        .expect("legacy update");

    for (label, ev) in [("update_then_seq", &ev_a), ("seq_then_update", &ev_b)] {
        assert!(
            matches!(ev.results(), Err(Error::InvalidState(_))),
            "{label}"
        );
        let per_cls = ev.per_class_results();
        assert_eq!(per_cls.len(), 2, "{label}");
        assert_eq!(per_cls[&1].0, "object", "{label}");
        assert_eq!(per_cls[&1].1.clear.counts.tp, 1, "{label}");
        assert_eq!(per_cls[&1].1.clear.counts.fn_, 0, "{label}");
        assert_eq!(per_cls[&1].1.clear.counts.frames, 2, "{label}");
        assert_eq!(per_cls[&1].1.count.frames, None, "{label}");
        assert_eq!(per_cls[&2].0, "car", "{label}");
        assert_eq!(per_cls[&2].1.clear.counts.tp, 0, "{label}");
        assert_eq!(per_cls[&2].1.clear.counts.fn_, 1, "{label}");
        assert_eq!(per_cls[&2].1.clear.counts.frames, 0, "{label}");
        assert_eq!(per_cls[&2].1.count.frames, None, "{label}");
        let summary = ev.summarize_lines().join("\n");
        assert!(summary.contains("[object]"), "{label}");
        assert!(summary.contains("[car]"), "{label}");
        assert_eq!(summary.matches("seq-legacy").count(), 8, "{label}");
        assert_eq!(summary.matches("seq-typed").count(), 8, "{label}");
    }

    let rep_a = ev_a.report().expect("rep_a");
    let rep_b = ev_b.report().expect("rep_b");
    assert_eq!(rep_a.metrics, rep_b.metrics);
    assert_eq!(rep_a.per_class, rep_b.per_class);
    assert_eq!(rep_a.per_group, rep_b.per_group);
    assert!(rep_a.per_class.contains_key("object"));
    assert!(rep_a.per_class.contains_key("car"));
    assert!(rep_a.per_group.contains_key("seq-legacy"));
    assert!(rep_a.per_group.contains_key("seq-typed"));
    assert_eq!(rep_a.metrics["CLR_TP"], Some(1.0));
    assert_eq!(rep_a.metrics["CLR_FN"], Some(1.0));
    assert!((rep_a.metrics["HOTA"].expect("HOTA") - 0.5).abs() < 1e-12);

    // Order C & D: update() <-> update_dataset() and update_folders() <-> update_sequence()
    let ds_typed = Dataset::from_sequences(classes_2, vec![seq_typed.clone()]).expect("ds_typed");
    let mut ev_ds = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_ds
        .update("seq-legacy", &gt_legacy, 9, &pred_legacy, 9, 2)
        .expect("legacy update");
    ev_ds
        .update_dataset(&ds_typed, &empty_pred)
        .expect("update_dataset");
    assert_eq!(ev_ds.report().expect("rep_ds").per_class, rep_a.per_class);

    let dir = tempfile::tempdir().expect("tempdir");
    let gt_dir = dir.path().join("gt").join("seq-legacy");
    let pred_dir = dir.path().join("pred");
    std::fs::create_dir_all(gt_dir.join("gt")).expect("gt_dir");
    std::fs::create_dir_all(&pred_dir).expect("pred_dir");
    std::fs::write(gt_dir.join("seqinfo.ini"), "[Sequence]\nseqLength=2\n").expect("ini");
    std::fs::write(gt_dir.join("gt").join("gt.txt"), "1,1,10,10,20,40,1,1,1\n").expect("gt");
    std::fs::write(pred_dir.join("seq-legacy.txt"), "1,10,10,10,20,40,1,1,1\n").expect("pred");

    let mut ev_folders_then_seq = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_folders_then_seq
        .update_folders(&dir.path().join("gt"), &pred_dir, None)
        .expect("update_folders");
    ev_folders_then_seq
        .update_sequence(&seq_typed, &empty_pred)
        .expect("update_sequence");
    assert_eq!(
        ev_folders_then_seq.report().expect("rep_fs").per_class,
        rep_a.per_class
    );

    let mut ev_seq_then_folders = TrackingEval::new(None, 0.5, 0.5).expect("new");
    ev_seq_then_folders
        .update_sequence(&seq_typed, &empty_pred)
        .expect("update_sequence");
    ev_seq_then_folders
        .update_folders(&dir.path().join("gt"), &pred_dir, None)
        .expect("update_folders");
    assert_eq!(
        ev_seq_then_folders.report().expect("rep_sf").per_class,
        rep_a.per_class
    );
}

#[test]
fn update_folders_rejects_path_traversal_seqmap_entries() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gt_root = dir.path().join("gt");
    let pred_root = dir.path().join("pred");
    std::fs::create_dir_all(gt_root.join("s1").join("gt")).expect("gt_dir");
    std::fs::create_dir_all(&pred_root).expect("pred_dir");
    std::fs::write(
        gt_root.join("s1").join("seqinfo.ini"),
        "[Sequence]\nseqLength=1\n",
    )
    .expect("ini");
    std::fs::write(
        gt_root.join("s1").join("gt").join("gt.txt"),
        "1,1,0,0,5,5,1,1,1\n",
    )
    .expect("gt");
    std::fs::write(pred_root.join("s1.txt"), "1,1,0,0,5,5,1,1,1\n").expect("pred");

    for bad_name in ["../escape", "/tmp/abs", ".", "..", "sub/dir", "sub\\dir"] {
        let seqmap = dir.path().join("seqmap.txt");
        std::fs::write(&seqmap, format!("name\n{bad_name}\n")).expect("seqmap");
        let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5).expect("new");
        let res = ev.update_folders(&gt_root, &pred_root, Some(&seqmap));
        assert!(
            matches!(res, Err(Error::InvalidInput(ref m)) if m.contains("invalid sequence name")),
            "expected InvalidInput for {bad_name:?}, got {res:?}"
        );
        assert!(ev.sequence_results().is_empty(), "{bad_name:?}");
    }
}

#[test]
fn huge_num_frames_returns_invalid_input() {
    use hotcoco::data::{Annotations, Sequence};
    let anns = Annotations::default();
    let res = Sequence::new("huge", usize::MAX / 2, anns);
    assert!(matches!(res, Err(Error::InvalidInput(_))));
}

#[test]
fn multi_class_motp_sum_is_summed_across_classes() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![
        Category {
            id: 1,
            name: "car".to_owned(),
            ..Default::default()
        },
        Category {
            id: 2,
            name: "ped".to_owned(),
            ..Default::default()
        },
    ])
    .expect("classes");
    let seq = Sequence::new(
        "s1",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1, 2])
                .boxes(
                    vec![[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]],
                    BoxFormat::Xywh,
                )
                .frame_ids(vec![1, 1])
                .track_ids(vec![1, 2]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes);
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![1, 2])
            .boxes(
                vec![[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 1])
            .track_ids(vec![1, 2])
            .scores(vec![1.0, 1.0]),
    )
    .expect("pred");

    let mut ev = TrackingEval::new(None, 0.5, 0.5).expect("ev");
    ev.update_sequence(&seq, &pred).expect("update_sequence");
    let report = ev.report().expect("report");
    assert_eq!(report.metrics["CLR_TP"], Some(2.0));
    assert_eq!(report.metrics["MOTP_sum"], Some(2.0));
}

#[test]
fn typed_mot_rejects_missing_crowd_track_id_and_non_finite_pred_score() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, ObjectColumns, Predictions, Sequence};

    // Crowd row with missing track_id is allowed by Sequence::new (built via
    // io::load_mots for a class-10 ignore row with id = -1), rejected by MOT17.
    let dir = tempfile::tempdir().expect("tempdir");
    let seq_dir = dir.path().join("gt").join("m1");
    std::fs::create_dir_all(seq_dir.join("gt")).expect("mkdir");
    std::fs::write(
        seq_dir.join("seqinfo.ini"),
        "[Sequence]\nname=m1\nimWidth=4\nimHeight=4\nseqLength=1\n",
    )
    .expect("ini");
    let rle = hotcoco::mask::rle_to_string(&hotcoco::mask::encode(&[1u8; 16], 4, 4).expect("rle"));
    std::fs::write(
        seq_dir.join("gt").join("gt.txt"),
        format!("1 -1 10 4 4 {rle}\n"),
    )
    .expect("gt");
    let ds = hotcoco::io::load_mots(&dir.path().join("gt"), None).expect("load_mots");
    let seq = ds.sequences()[0].clone();
    let empty_pred = Predictions::from_columns(
        ObjectColumns::new(vec![])
            .masks(hotcoco::data::Masks::new())
            .frame_ids(vec![])
            .track_ids(vec![]),
    )
    .expect("empty pred");
    let mut ev_mask = TrackingEval::with_geometry(
        Some(Benchmark::Mot17),
        hotcoco::tracking::TrackingGeometry::Mask,
        0.5,
        0.5,
    )
    .expect("ev_mask");
    assert!(matches!(
        ev_mask.update_sequence(&seq, &empty_pred),
        Err(Error::InvalidInput(ref m)) if m.contains("missing track_id")
    ));
    let mut ev = TrackingEval::new(Some(Benchmark::Mot17), 0.5, 0.5).expect("ev");

    // Non-finite (inf) prediction score is rejected by MOT17.
    let seq_ok = Sequence::new(
        "s2",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq_ok");
    let pred_inf = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![f64::INFINITY]),
    )
    .expect("pred_inf");
    assert!(matches!(
        ev.update_sequence(&seq_ok, &pred_inf),
        Err(Error::InvalidInput(ref m)) if m.contains("not finite")
    ));
}

#[test]
fn merge_and_commit_reject_conflicting_class_names() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let make_ev = |seq_name: &str, cname: &str| {
        let classes = Classes::from_categories(vec![Category {
            id: 1,
            name: cname.to_owned(),
            ..Default::default()
        }])
        .expect("classes");
        let seq = Sequence::new(
            seq_name,
            1,
            Annotations::from_columns(
                ObjectColumns::new(vec![1])
                    .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                    .frame_ids(vec![1])
                    .track_ids(vec![1]),
            )
            .expect("anns"),
        )
        .expect("seq")
        .with_classes(classes);
        let pred = Predictions::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1])
                .scores(vec![1.0]),
        )
        .expect("pred");
        let mut ev = TrackingEval::new(None, 0.5, 0.5).expect("ev");
        ev.update_sequence(&seq, &pred).expect("update");
        (ev, seq, pred)
    };

    let (mut ev_car, _, _) = make_ev("s1", "car");
    let (ev_person, seq_person, pred_person) = make_ev("s2", "person");
    assert!(matches!(
        ev_car.merge(&ev_person),
        Err(Error::InvalidInput(ref m)) if m.contains("conflicting class names")
    ));
    assert!(matches!(
        ev_car.update_sequence(&seq_person, &pred_person),
        Err(Error::InvalidInput(ref m)) if m.contains("conflicting class names")
    ));
    assert!(!ev_car.has_sequence("s2"));
}

#[test]
fn crowd_only_declared_class_does_not_leak_onto_other_classes() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![
        Category {
            id: 1,
            name: "car".to_owned(),
            ..Default::default()
        },
        Category {
            id: 2,
            name: "pedestrian".to_owned(),
            ..Default::default()
        },
    ])
    .expect("classes");
    // Class 1 has ONLY a crowd box at [0,0,10,10]; class 2 has a normal box at [50,50,10,10].
    let seq = Sequence::new(
        "s1",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1, 2])
                .boxes(
                    vec![[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]],
                    BoxFormat::Xywh,
                )
                .crowd(vec![true, false])
                .frame_ids(vec![1, 1])
                .track_ids(vec![0, 1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes);
    // Pedestrian FP right on top of the car crowd box — must NOT be suppressed.
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![2, 2])
            .boxes(
                vec![[50.0, 50.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 1])
            .track_ids(vec![1, 2])
            .scores(vec![1.0, 0.9]),
    )
    .expect("pred");
    let mut ev = TrackingEval::new(None, 0.5, 0.5).expect("ev");
    ev.update_sequence(&seq, &pred).expect("update");
    assert_eq!(ev.report().expect("report").metrics["CLR_FP"], Some(1.0));
}

#[test]
fn custom_mask_tracking_rejects_overlapping_masks() {
    use hotcoco::data::{Annotations, Masks, ObjectColumns, Predictions, Sequence};

    let m = vec![1u8; 4 * 4];
    let mut stack = Vec::with_capacity(32);
    stack.extend_from_slice(&m);
    stack.extend_from_slice(&m);
    let seq = Sequence::new(
        "s1",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1, 1])
                .masks(Masks::from_rows(&stack, 2, 4, 4).expect("masks"))
                .frame_ids(vec![1, 1])
                .track_ids(vec![1, 2]),
        )
        .expect("anns"),
    )
    .expect("seq");
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![])
            .masks(Masks::new())
            .frame_ids(vec![])
            .track_ids(vec![]),
    )
    .expect("pred");
    let mut ev =
        TrackingEval::with_geometry(None, hotcoco::tracking::TrackingGeometry::Mask, 0.5, 0.5)
            .expect("ev");
    assert!(matches!(
        ev.update_sequence(&seq, &pred),
        Err(Error::InvalidInput(ref m)) if m.contains("overlapping masks")
    ));
}

#[test]
fn tao_fixture_all_cases_match_serde_and_merge_order() {
    use hotcoco::io::{load_tao, load_tao_predictions};
    use hotcoco::report::Provenance;
    use hotcoco::tracking::TrackingGeometry;
    use std::path::Path;

    let fixture_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tao_expected.json");
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("read fixture"))
            .expect("parse fixture");
    let cases = raw["cases"].as_object().expect("cases map");
    let dir = tempfile::tempdir().expect("tempdir");

    for (case_name, case) in cases {
        let gt_path = dir.path().join(format!("{case_name}_gt.json"));
        let pred_path = dir.path().join(format!("{case_name}_pred.json"));
        std::fs::write(
            &gt_path,
            serde_json::to_string(&case["gt"]).expect("ser gt"),
        )
        .expect("write gt");
        std::fs::write(
            &pred_path,
            serde_json::to_string(&case["pred"]).expect("ser pred"),
        )
        .expect("write pred");

        let geometry = match case["geometry"].as_str().expect("geometry") {
            "mask" => TrackingGeometry::Mask,
            "box" => TrackingGeometry::Box,
            other => panic!("unexpected geometry {other}"),
        };
        let gt = load_tao(&gt_path).expect("load_tao");
        let pred = load_tao_predictions(&pred_path, Some(&gt)).expect("load_tao_predictions");

        let mut ev = TrackingEval::with_geometry(Some(Benchmark::Tao), geometry, 0.5, 0.5)
            .expect("TrackingEval::with_geometry");
        ev.update_dataset(&gt, &pred).expect("update_dataset");
        let report = ev.report().expect("report");

        assert_eq!(report.provenance, Provenance::ParityVerified, "{case_name}");
        assert!(report.deviations.is_empty(), "{case_name}");

        let want = case["combined_cls_av"].as_object().expect("combined");
        for key in [
            "TrackAP",
            "TrackAP50",
            "TrackAP75",
            "TrackAPr",
            "TrackAPc",
            "TrackAPf",
            "CLR_Frames",
            "CLR_TP",
            "CLR_FP",
            "CLR_FN",
            "MOTP_sum",
            "MOTA",
            "IDF1",
        ] {
            if let Some(w) = want.get(key).and_then(serde_json::Value::as_f64) {
                let got = report.metrics.get(key).copied().flatten();
                assert_eq!(got, Some(w), "{case_name} metric {key}");
            } else {
                assert!(
                    !report.metrics.contains_key(key),
                    "{case_name} unexpected {key}"
                );
            }
        }

        // serde_json round-trip preserves exact report including TrackMAP state.
        let encoded = serde_json::to_vec(&ev).expect("serialize");
        let decoded: TrackingEval = serde_json::from_slice(&encoded).expect("deserialize");
        let rt_report = decoded.report().expect("rt report");
        assert_eq!(
            rt_report.metrics, report.metrics,
            "{case_name} serde metrics"
        );
        assert_eq!(
            rt_report.per_class, report.per_class,
            "{case_name} serde per_class"
        );

        // Merge in reverse sequence order produces bit-identical metrics.
        let mut merged = TrackingEval::with_geometry(Some(Benchmark::Tao), geometry, 0.5, 0.5)
            .expect("merged ev");
        let seqs = gt.sequences();
        let seq_names = pred.sequence_names().unwrap_or(&[]);
        for seq in seqs.iter().rev() {
            let keep: Vec<bool> = seq_names.iter().map(|n| n == seq.name()).collect();
            let seq_pred = if keep.iter().any(|&k| k) {
                pred.filter_rows(&keep).expect("filter pred")
            } else {
                hotcoco::data::Predictions::from_columns(match geometry {
                    TrackingGeometry::Mask => hotcoco::data::ObjectColumns::new(vec![])
                        .masks(hotcoco::data::Masks::new())
                        .frame_ids(vec![])
                        .track_ids(vec![])
                        .scores(vec![]),
                    TrackingGeometry::Box => hotcoco::data::ObjectColumns::new(vec![])
                        .boxes(vec![], hotcoco::BoxFormat::Xywh)
                        .frame_ids(vec![])
                        .track_ids(vec![])
                        .scores(vec![]),
                    other => panic!("unexpected geometry {other}"),
                })
                .expect("empty pred")
            };
            let mut shard = TrackingEval::with_geometry(Some(Benchmark::Tao), geometry, 0.5, 0.5)
                .expect("shard");
            shard
                .update_sequence(seq, &seq_pred)
                .expect("update_sequence");
            merged.merge(&shard).expect("merge");
        }
        let merged_report = merged.report().expect("merged report");
        assert_eq!(
            merged_report.metrics, report.metrics,
            "{case_name} reverse merge metrics"
        );
        assert_eq!(
            merged_report.per_class, report.per_class,
            "{case_name} reverse merge per_class"
        );
    }
}

#[test]
fn tao_rejects_update_and_update_folders() {
    let mut ev = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("new");
    assert!(matches!(
        ev.update("s1", &[], 0, &[], 0, 1),
        Err(Error::InvalidInput(_))
    ));
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(matches!(
        ev.update_folders(dir.path(), dir.path(), None),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn tao_gt_empty_frame_dropped_from_hota_but_kept_for_trackmap() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "cat".to_owned(),
        ..Default::default()
    }])
    .expect("classes");
    // 2 frames: frame 1 has GT, frame 2 has NO GT.
    let seq = Sequence::new(
        "v1",
        2,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes);
    // Track 1 matches GT on frame 1; Track 2 appears ONLY on GT-empty frame 2.
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 2])
            .track_ids(vec![1, 2])
            .scores(vec![0.9, 0.99]),
    )
    .expect("pred");

    let mut ev = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev.update_sequence(&seq, &pred).expect("update_sequence");
    let report = ev.report().expect("report");

    // In HOTA/CLEAR/Identity, Track 2 on GT-empty frame 2 is dropped: 0 FPs, HOTA=1.0.
    assert_eq!(report.metrics["CLR_FP"], Some(0.0));
    assert_eq!(report.metrics["HOTA"], Some(1.0));
    // In TrackMAP, Track 2 is retained as a higher-scoring FP before Track 1:
    // precisions = [0, 1/2], AP50 = 0.5 / (1 + eps).
    let expected_ap50 = 1.0 / (2.0 + f64::EPSILON);
    assert_eq!(report.metrics["TrackAP50"], Some(expected_ap50));
}

#[test]
fn tao_float_rounding_and_large_box_areas() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "cat".to_owned(),
        ..Default::default()
    }])
    .expect("classes");

    // Ordinary IEEE-754 rounding box: [0.1, 0.1, 0.3, 0.3] previously failed
    // `inter > union` in `report()`.
    let seq_fp = Sequence::new(
        "fp",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.1, 0.1, 0.3, 0.3]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes.clone());
    let pred_fp = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.1, 0.1, 0.3, 0.3]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");
    let mut ev_fp = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev_fp.update_sequence(&seq_fp, &pred_fp).expect("update");
    let rep_fp = ev_fp.report().expect("report must not fail on 0.1/0.3");
    assert!(rep_fp.metrics["TrackAP50"].expect("TrackAP50") > 0.99);

    // Huge identical box [0, 0, 1e154, 1e154]: area_d + area_g would overflow f64.
    let seq_big = Sequence::new(
        "big",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 1e154, 1e154]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes.clone());
    let pred_big = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 1e154, 1e154]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");
    let mut ev_big = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev_big.update_sequence(&seq_big, &pred_big).expect("update");
    let rep_big = ev_big.report().expect("report");
    assert!(rep_big.metrics["TrackAP50"].expect("TrackAP50") > 0.99);

    // [1e308, 0, 1e200, 1e200] has finite corner_area=0.0 but b[2]*b[3]=inf;
    // must be rejected upfront in update_sequence before breaking pickle/serde.
    let seq_inf = Sequence::new(
        "inf",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[1e308, 0.0, 1e200, 1e200]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes);
    let pred_inf = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 1.0, 1.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");
    let mut ev_inf = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    assert!(matches!(
        ev_inf.update_sequence(&seq_inf, &pred_inf),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn tao_rejects_normalized_key_collisions_and_conflicting_frequencies() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::types::Category;

    let make_seq = |name: &str, freq: &str| {
        let classes = Classes::from_categories(vec![Category {
            id: 1,
            name: "cat".to_owned(),
            frequency: Some(freq.to_owned()),
            ..Default::default()
        }])
        .expect("classes");
        Sequence::new(
            name,
            1,
            Annotations::from_columns(
                ObjectColumns::new(vec![1])
                    .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                    .frame_ids(vec![1])
                    .track_ids(vec![1]),
            )
            .expect("anns"),
        )
        .expect("seq")
        .with_classes(classes)
    };
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");

    // Normalized '/' -> '-' collision in update_sequence and merge().
    let mut ev = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev.update_sequence(&make_seq("a/b", "r"), &pred)
        .expect("first");
    assert!(matches!(
        ev.update_sequence(&make_seq("a-b", "r"), &pred),
        Err(Error::InvalidInput(msg)) if msg.contains("collides")
    ));
    let mut other = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("other");
    other
        .update_sequence(&make_seq("a-b", "r"), &pred)
        .expect("other seq");
    assert!(matches!(
        ev.merge(&other),
        Err(Error::InvalidInput(msg)) if msg.contains("collides")
    ));

    // Conflicting frequency bucket ("r" vs "f") rejected in update_sequence and merge().
    let mut ev_freq = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev_freq
        .update_sequence(&make_seq("v1", "r"), &pred)
        .expect("first");
    assert!(matches!(
        ev_freq.update_sequence(&make_seq("v2", "f"), &pred),
        Err(Error::InvalidInput(msg)) if msg.contains("conflicting class frequencies")
    ));
    let mut other_freq = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("other");
    other_freq
        .update_sequence(&make_seq("v2", "f"), &pred)
        .expect("other seq");
    assert!(matches!(
        ev_freq.merge(&other_freq),
        Err(Error::InvalidInput(msg)) if msg.contains("conflicting class frequencies")
    ));
}

#[test]
fn tao_validates_mask_dims_sparse_scores_and_empty_frame_duplicates() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Masks, ObjectColumns, Predictions, Sequence};
    use hotcoco::tracking::TrackingGeometry;

    // 1. Mismatched same-frame mask dims rejected upfront (evaluator stays empty).
    let m_gt = Masks::from_rows(&[1u8; 16], 1, 4, 4).expect("m_gt");
    let m_dt = Masks::from_rows(&[1u8; 25], 1, 5, 5).expect("m_dt");
    let seq_m = Sequence::new(
        "vm",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .masks(m_gt)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq");
    let pred_m = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .masks(m_dt)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");
    let mut ev_m =
        TrackingEval::with_geometry(Some(Benchmark::Tao), TrackingGeometry::Mask, 0.5, 0.5)
            .expect("ev");
    assert!(matches!(
        ev_m.update_sequence(&seq_m, &pred_m),
        Err(Error::InvalidInput(msg)) if msg.contains("same frame must share dimensions")
    ));
    assert!(!ev_m.has_sequence("vm"));

    // 2. Missing scores column rejected; non-finite score rejected; mixed
    //    records with some scores missing already refused by Predictions.
    let seq_s = Sequence::new(
        "vs",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq");
    let pred_no_score = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1]),
    )
    .expect("pred_no_score");
    let mut ev_s = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    assert!(matches!(
        ev_s.update_sequence(&seq_s, &pred_no_score),
        Err(Error::InvalidInput(msg)) if msg.contains("scores column")
    ));
    let pred_inf_score = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![f64::INFINITY]),
    )
    .expect("pred_inf_score");
    assert!(matches!(
        ev_s.update_sequence(&seq_s, &pred_inf_score),
        Err(Error::InvalidInput(msg)) if msg.contains("not finite")
    ));
    let pred_base = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 10.0, 10.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 1])
            .track_ids(vec![1, 2])
            .scores(vec![0.9, 0.5]),
    )
    .expect("pred_base");
    let mut raw = serde_json::to_value(&pred_base).expect("ser pred_base");
    raw["records"][1]
        .as_object_mut()
        .expect("record obj")
        .remove("score");
    assert!(serde_json::from_value::<Predictions>(raw).is_err());

    // 3. Duplicate (track_id, frame) on a GT-empty frame rejected for a counted class.
    let seq_d = Sequence::new(
        "vd",
        2,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq");
    let pred_d = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[50.0, 50.0, 5.0, 5.0], [60.0, 60.0, 5.0, 5.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![2, 2])
            .track_ids(vec![9, 9])
            .scores(vec![0.8, 0.7]),
    )
    .expect("pred");
    let mut ev_d = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    assert!(matches!(
        ev_d.update_sequence(&seq_d, &pred_d),
        Err(Error::InvalidInput(msg)) if msg.contains("appear more than once")
    ));
}

#[test]
fn tao_unnamed_class_name_and_empty_gt_readers() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, ObjectColumns, Predictions, Sequence};

    // Empty-GT TAO evaluator: report(), results(), and sequence_curves() all
    // return InvalidState, and per_class_results() is empty.
    let empty_seq = Sequence::new("empty", 2, Annotations::default()).expect("empty");
    let empty_pred = Predictions::default();
    let mut ev_empty = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev_empty
        .update_sequence(&empty_seq, &empty_pred)
        .expect("update empty");
    assert!(matches!(ev_empty.report(), Err(Error::InvalidState(_))));
    assert!(matches!(ev_empty.results(), Err(Error::InvalidState(_))));
    assert!(matches!(
        ev_empty.sequence_curves("empty"),
        Err(Error::InvalidState(_))
    ));
    assert!(ev_empty.per_class_results().is_empty());

    // Unnamed TAO class falls back to `cat_7`, not `"pedestrian"`.
    let seq = Sequence::new(
        "unnamed",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![7])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("anns"),
    )
    .expect("seq");
    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![7])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred");
    let mut ev = TrackingEval::new(Some(Benchmark::Tao), 0.5, 0.5).expect("ev");
    ev.update_sequence(&seq, &pred).expect("update");
    let per_cls = ev.per_class_results();
    assert_eq!(per_cls[&7].0, "cat_7");
    let rep = ev.report().expect("report");
    assert!(rep.per_class.contains_key("cat_7"));
}

#[test]
fn ytvis_benchmark_parsing_and_rejected_entry_points() {
    use hotcoco::tracking::TrackingGeometry;

    assert_eq!(Benchmark::YouTubeVis.as_str(), "YouTubeVIS");
    assert_eq!(
        Benchmark::YouTubeVis.default_geometry(),
        TrackingGeometry::Mask
    );
    for spelling in [
        "YouTubeVIS",
        "youtubevis",
        "youtube_vis",
        "youtube-vis",
        "ytvis",
        "YTVIS",
    ] {
        assert_eq!(
            spelling.parse::<Benchmark>().expect("parse"),
            Benchmark::YouTubeVis
        );
    }

    let mut ev = TrackingEval::new(Some(Benchmark::YouTubeVis), 0.5, 0.5).expect("new");
    assert_eq!(ev.geometry(), TrackingGeometry::Mask);
    assert!(matches!(
        ev.update("s1", &[], 0, &[], 0, 1),
        Err(Error::InvalidInput(ref msg)) if msg.contains("YouTubeVIS")
    ));
    let mut ev_box =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("new box");
    assert!(matches!(
        ev_box.update("s1", &[], 0, &[], 0, 1),
        Err(Error::InvalidInput(ref msg)) if msg.contains("YouTubeVIS")
    ));
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(matches!(
        ev.update_folders(dir.path(), dir.path(), None),
        Err(Error::InvalidInput(ref msg)) if msg.contains("YouTubeVIS")
    ));
    assert!(matches!(
        ev_box.update_folders(dir.path(), dir.path(), None),
        Err(Error::InvalidInput(ref msg)) if msg.contains("YouTubeVIS")
    ));
}

#[test]
fn ytvis_loaders_schema_naming_and_error_kinds() {
    use hotcoco::io::{load_ytvis, load_ytvis_predictions};
    use hotcoco::tracking::TrackingGeometry;

    let dir = tempfile::tempdir().expect("tempdir");
    let missing_path = dir.path().join("does_not_exist.json");
    assert!(matches!(
        load_ytvis(&missing_path),
        Err(Error::Io(source)) if source.kind() == std::io::ErrorKind::NotFound
    ));
    assert!(matches!(
        load_ytvis_predictions(&missing_path, None),
        Err(Error::Io(source)) if source.kind() == std::io::ErrorKind::NotFound
    ));

    // Malformed / missing top-level keys -> Error::Json.
    let bad_json = dir.path().join("bad.json");
    std::fs::write(&bad_json, r#"{"videos": [], "categories": []}"#).expect("write");
    assert!(matches!(load_ytvis(&bad_json), Err(Error::Json(_))));

    // Naming precedence + length-only video + compressed/uncompressed/polygon + sparse cols.
    let encode_rect = |h: u32, w: u32, x0: u32, y0: u32, x1: u32, y1: u32| {
        let mut buf = vec![0u8; (h * w) as usize];
        for x in x0..x1 {
            for y in y0..y1 {
                buf[(x * h + y) as usize] = 1;
            }
        }
        hotcoco::mask::encode(&buf, h, w).expect("encode")
    };
    let rle_a = encode_rect(10, 10, 0, 0, 4, 4);
    let rle_a_str = hotcoco::mask::rle_to_string(&rle_a);
    let gt_json = dir.path().join("gt.json");
    let gt_payload = serde_json::json!({
        "info": {"description": "ytvis test"},
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "dog"}
        ],
        "videos": [
            // Explicit name overrides folder prefix; video id 10 preserved.
            {"id": 10, "name": "custom/vid", "file_names": ["dup_dir/00.jpg", "dup_dir/01.jpg"], "width": 10, "height": 10},
            // Unique folder prefix "unique_clip" becomes sequence name.
            {"id": 20, "file_names": ["unique_clip/00.jpg", "unique_clip/01.jpg"], "length": 2, "width": 10, "height": 10},
            // Colliding folder prefix "shared" -> falls back to video.id ("30", "31").
            {"id": 30, "file_names": ["shared/00.jpg"], "width": 10, "height": 10},
            {"id": 31, "file_names": ["shared/01.jpg"], "width": 10, "height": 10},
            // Length without file_names works.
            {"id": 40, "length": 1, "width": 10, "height": 10}
        ],
        "annotations": [
            // Compressed RLE + bboxes + areas on video 10
            {
                "id": 101,
                "video_id": 10,
                "category_id": 1,
                "iscrowd": 0,
                "bboxes": [[0.0, 0.0, 4.0, 4.0], null],
                "areas": [16.0, null],
                "segmentations": [{"size": [10, 10], "counts": rle_a_str}, null]
            },
            // Polygon without bboxes or areas on video 20 (tests dataset-wide sparse cols)
            {
                "id": 102,
                "video_id": 20,
                "category_id": 2,
                "iscrowd": 0,
                "segmentations": [null, [[1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]]]
            },
            // Uncompressed RLE on video 30
            {
                "id": 103,
                "video_id": 30,
                "category_id": 1,
                "iscrowd": 1,
                "segmentations": [{"size": [10, 10], "counts": rle_a.counts}]
            }
        ]
    });
    std::fs::write(&gt_json, serde_json::to_string(&gt_payload).expect("ser")).expect("write");
    let ds = load_ytvis(&gt_json).expect("load_ytvis");
    assert!(ds.load_warnings().is_empty(), "no duplicate-id warnings");
    let seqs = ds.sequences();
    assert_eq!(seqs.len(), 5);
    assert_eq!(seqs[0].id(), 10);
    assert_eq!(seqs[0].name(), "custom/vid");
    assert_eq!(seqs[1].id(), 20);
    assert_eq!(seqs[1].name(), "unique_clip");
    assert_eq!(seqs[2].id(), 30);
    assert_eq!(seqs[2].name(), "30");
    assert_eq!(seqs[3].id(), 31);
    assert_eq!(seqs[3].name(), "31");
    assert_eq!(seqs[4].id(), 40);
    assert_eq!(seqs[4].name(), "40");
    // ann.id stored in TRACK_ID, unique IDs synthesized in ID
    assert_eq!(seqs[0].annotations().track_ids(), Some(&[101][..]));
    assert_eq!(ds.annotations().ids(), Some(&[1, 2, 3][..]));
    // Image ids sequential 1..=7 across all frames
    let img_ids: Vec<u64> = ds.images().iter().map(hotcoco::data::Image::id).collect();
    assert_eq!(img_ids, vec![1, 2, 3, 4, 5, 6, 7]);

    // Predictions with gt=None route via (sequence_ids, frame_ids) and ignore extra video_id 999.
    let pred_json = dir.path().join("pred.json");
    let pred_payload = serde_json::json!([
        {
            "video_id": 10,
            "category_id": 1,
            "score": 0.9,
            "segmentations": [{"size": [10, 10], "counts": rle_a_str}, null]
        },
        {
            "video_id": 999,
            "category_id": 1,
            "score": 0.8,
            "segmentations": [{"size": [10, 10], "counts": rle_a_str}]
        }
    ]);
    std::fs::write(
        &pred_json,
        serde_json::to_string(&pred_payload).expect("ser"),
    )
    .expect("write");
    let pred_no_gt = load_ytvis_predictions(&pred_json, None).expect("pred without gt");
    assert_eq!(pred_no_gt.track_ids(), Some(&[1, 2][..]));
    assert!(pred_no_gt.sequence_names().is_none());
    assert!(pred_no_gt.image_ids().is_none());
    assert_eq!(pred_no_gt.sequence_ids(), Some(&[10, 999][..]));

    // update_dataset routes (sequence_ids, frame_ids) and preserves '/' in per_group!
    let mut ev_no_gt = TrackingEval::with_geometry(
        Some(Benchmark::YouTubeVis),
        TrackingGeometry::Mask,
        0.5,
        0.5,
    )
    .expect("ev");
    ev_no_gt
        .update_dataset(&ds, &pred_no_gt)
        .expect("update_dataset without gt");
    let rep = ev_no_gt.report().expect("report");
    assert!(rep.per_group.contains_key("custom/vid"));
    assert!(!rep.per_group.contains_key("custom-vid"));

    // update_sequence rejects pred whose sequence_id != seq.id() when sequence_names is absent.
    let mut ev_seq = TrackingEval::new(Some(Benchmark::YouTubeVis), 0.5, 0.5).expect("ev");
    assert!(matches!(
        ev_seq.update_sequence(&seqs[0], &pred_no_gt),
        Err(Error::InvalidInput(msg)) if msg.contains("sequence_id")
    ));

    // load_ytvis_predictions(..., Some(&ds)) rejects unknown video_id 999.
    assert!(matches!(
        load_ytvis_predictions(&pred_json, Some(&ds)),
        Err(Error::InvalidInput(msg)) if msg.contains("999")
    ));

    // Invalid GT cases: missing ann.id, duplicate ann.id, zero/mismatched video length, zero geometry.
    for bad_gt in [
        serde_json::json!({
            "categories": [{"id": 1, "name": "a"}],
            "videos": [{"id": 1, "length": 1}],
            "annotations": [{"video_id": 1, "category_id": 1, "bboxes": [[0,0,1,1]]}]
        }),
        serde_json::json!({
            "categories": [{"id": 1, "name": "a"}],
            "videos": [{"id": 1, "length": 1}],
            "annotations": [
                {"id": 5, "video_id": 1, "category_id": 1, "bboxes": [[0,0,1,1]]},
                {"id": 5, "video_id": 1, "category_id": 1, "bboxes": [[0,0,1,1]]}
            ]
        }),
        serde_json::json!({
            "categories": [{"id": 1, "name": "a"}],
            "videos": [{"id": 1, "file_names": ["a.jpg"], "length": 2}],
            "annotations": []
        }),
        serde_json::json!({
            "categories": [{"id": 1, "name": "a"}],
            "videos": [{"id": 1}],
            "annotations": []
        }),
        serde_json::json!({
            "categories": [{"id": 1, "name": "a"}],
            "videos": [{"id": 1, "length": 2}],
            "annotations": [{"id": 1, "video_id": 1, "category_id": 1, "bboxes": [null, null]}]
        }),
    ] {
        let p = dir.path().join("bad_gt.json");
        std::fs::write(&p, serde_json::to_string(&bad_gt).expect("ser")).expect("write");
        assert!(
            matches!(load_ytvis(&p), Err(Error::InvalidInput(_))),
            "expected InvalidInput for {bad_gt}"
        );
    }

    // Invalid pred cases: missing geom, zero non-null frames, length mismatch vs gt.
    for bad_pred in [
        serde_json::json!([{"video_id": 10, "category_id": 1, "score": 0.9}]),
        serde_json::json!([{"video_id": 10, "category_id": 1, "score": 0.9, "bboxes": [null, null]}]),
        serde_json::json!([{"video_id": 10, "category_id": 1, "score": 0.9, "bboxes": [[0,0,1,1]]}]),
    ] {
        let p = dir.path().join("bad_pred.json");
        std::fs::write(&p, serde_json::to_string(&bad_pred).expect("ser")).expect("write");
        assert!(
            matches!(
                load_ytvis_predictions(&p, Some(&ds)),
                Err(Error::InvalidInput(_))
            ),
            "expected InvalidInput for {bad_pred}"
        );
    }
}

#[test]
fn ytvis_mask_and_box_eval_crowd_caps_sparse_and_error_rules() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, Masks, ObjectColumns, Predictions, Sequence};
    use hotcoco::io::{load_ytvis, load_ytvis_predictions};
    use hotcoco::report::Provenance;
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    let dir = tempfile::tempdir().expect("tempdir");
    let gt_json = dir.path().join("gt.json");
    let pred_json = dir.path().join("pred.json");

    // 1. Multi-class box + mask with crowd 1-to-1 ignore, TrackAR1 vs TrackAR10,
    //    positive cols::AREA preference, and crowd-only class.
    // Category 1 ("cat"): 2 normal small-area tracks (gt 1 & gt 2) + 1 crowd track (gt 3).
    // Category 2 ("crowd_only"): 1 crowd track only (gt 4) + 1 matching DT.
    // Category 3 ("empty_gt"): 0 GT tracks, 1 FP DT.
    let make_rle = |x0: u32, y0: u32, w: u32, h: u32| {
        let mut buf = vec![0u8; 40 * 40];
        for x in x0..(x0 + w) {
            for y in y0..(y0 + h) {
                buf[(x * 40 + y) as usize] = 1;
            }
        }
        hotcoco::mask::rle_to_string(&hotcoco::mask::encode(&buf, 40, 40).expect("encode"))
    };
    let r_gt1 = make_rle(0, 0, 5, 5);
    let r_gt2 = make_rle(10, 10, 5, 5);
    let r_gt3 = make_rle(20, 20, 5, 5);
    let r_gt4 = make_rle(30, 30, 5, 5);

    let gt_payload = serde_json::json!({
        "categories": [
            {"id": 1, "name": "cat"},
            {"id": 2, "name": "crowd_only"},
            {"id": 3, "name": "empty_gt"}
        ],
        "videos": [
            {"id": 1, "file_names": ["v1/0.jpg", "v1/1.jpg"], "width": 40, "height": 40}
        ],
        "annotations": [
            {
                "id": 1, "video_id": 1, "category_id": 1, "iscrowd": 0,
                "bboxes": [[0.0, 0.0, 5.0, 5.0], [0.0, 0.0, 5.0, 5.0]],
                "areas": [25.0, 0.0],
                "segmentations": [{"size": [40, 40], "counts": r_gt1}, {"size": [40, 40], "counts": r_gt1}]
            },
            {
                "id": 2, "video_id": 1, "category_id": 1, "iscrowd": 0,
                "bboxes": [[10.0, 10.0, 5.0, 5.0], null],
                "areas": [25.0, null],
                "segmentations": [{"size": [40, 40], "counts": r_gt2}, null]
            },
            {
                "id": 3, "video_id": 1, "category_id": 1, "iscrowd": 1,
                "bboxes": [[20.0, 20.0, 5.0, 5.0], null],
                "areas": [25.0, null],
                "segmentations": [{"size": [40, 40], "counts": r_gt3}, null]
            },
            {
                "id": 4, "video_id": 1, "category_id": 2, "iscrowd": 1,
                "bboxes": [[30.0, 30.0, 5.0, 5.0], null],
                "areas": [25.0, null],
                "segmentations": [{"size": [40, 40], "counts": r_gt4}, null]
            }
        ]
    });
    let pred_payload = serde_json::json!([
        // Matches crowd gt 3 first (ignored 1-to-1)
        {
            "video_id": 1, "category_id": 1, "score": 0.99,
            "bboxes": [[20.0, 20.0, 5.0, 5.0], null],
            "segmentations": [{"size": [40, 40], "counts": r_gt3}, null]
        },
        // Also matches crowd gt 3 -> crowd already taken, so this is FP!
        {
            "video_id": 1, "category_id": 1, "score": 0.95,
            "bboxes": [[20.0, 20.0, 5.0, 5.0], null],
            "segmentations": [{"size": [40, 40], "counts": r_gt3}, null]
        },
        // Matches gt 1 -> TP
        {
            "video_id": 1, "category_id": 1, "score": 0.90,
            "bboxes": [[0.0, 0.0, 5.0, 5.0], [0.0, 0.0, 5.0, 5.0]],
            "segmentations": [{"size": [40, 40], "counts": r_gt1}, {"size": [40, 40], "counts": r_gt1}]
        },
        // Matches gt 2 -> TP
        {
            "video_id": 1, "category_id": 1, "score": 0.80,
            "bboxes": [[10.0, 10.0, 5.0, 5.0], null],
            "segmentations": [{"size": [40, 40], "counts": r_gt2}, null]
        },
        // Matches crowd-only gt 4
        {
            "video_id": 1, "category_id": 2, "score": 0.90,
            "bboxes": [[30.0, 30.0, 5.0, 5.0], null],
            "segmentations": [{"size": [40, 40], "counts": r_gt4}, null]
        },
        // Empty-GT category 3 FP
        {
            "video_id": 1, "category_id": 3, "score": 0.90,
            "bboxes": [[0.0, 0.0, 5.0, 5.0], null],
            "segmentations": [{"size": [40, 40], "counts": r_gt1}, null]
        }
    ]);
    std::fs::write(&gt_json, serde_json::to_string(&gt_payload).expect("ser")).expect("write");
    std::fs::write(
        &pred_json,
        serde_json::to_string(&pred_payload).expect("ser"),
    )
    .expect("write");

    let gt = load_ytvis(&gt_json).expect("gt");
    let pred = load_ytvis_predictions(&pred_json, Some(&gt)).expect("pred");

    for geom in [TrackingGeometry::Mask, TrackingGeometry::Box] {
        let mut ev =
            TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), geom, 0.5, 0.5).expect("ev");
        ev.update_dataset(&gt, &pred).expect("update");
        let rep = ev.report().expect("report");
        assert_eq!(rep.provenance, Provenance::ParityVerified);
        assert_eq!(rep.deviations, Vec::<String>::new());
        assert_eq!(rep.params["geometry"], geom.as_str());
        // Only category 1 ("cat") has non-crowd GT tracks, so combined TrackAP equals cat's TrackAP.
        // In cat: sorted DTs = [crowd-ignored, FP, TP, TP].
        // Cumulative precision at TP1 = 1 / (1 + 1) = 0.5, at TP2 = 2 / (1 + 2) = 2/3.
        // Right-to-left envelope = [2/3, 2/3], so AP = 2 / 3 (within eps).
        let expected_ap = (2.0 / (3.0 + f64::EPSILON)) * 1.0;
        let got_ap = rep.metrics["TrackAP"].expect("TrackAP");
        assert!(
            (got_ap - expected_ap).abs() < 1e-12,
            "{geom:?}: got {got_ap}, expected {expected_ap}"
        );
        // TrackAR1: cap=1 takes only score=0.99 (crowd-ignored) -> 0 TPs -> TrackAR1 = 0.0!
        assert_eq!(rep.metrics["TrackAR1"], Some(0.0));
        // TrackAR10: all DTs considered -> both gt 1 & gt 2 matched -> TrackAR10 = 1.0!
        assert_eq!(rep.metrics["TrackAR10"], Some(1.0));
        // Only area_s is populated; area_m and area_l are None in Report.metrics and omitted from per_class.
        assert_eq!(rep.metrics["TrackAPm"], None);
        assert_eq!(rep.metrics["TrackAPl"], None);
        assert!(!rep.per_class["cat"].contains_key("TrackAPm"));
        assert!(!rep.per_class["cat"].contains_key("TrackAPl"));
        // Crowd-only and empty-GT categories are evaluated and omit uncomputed TrackMAP keys in per_class.
        assert!(rep.per_class.contains_key("crowd_only"));
        assert!(rep.per_class.contains_key("empty_gt"));
        assert!(!rep.per_class["crowd_only"].contains_key("TrackAP"));
        assert!(!rep.per_class["empty_gt"].contains_key("TrackAP"));
        // Report summary includes the TrackMAP table.
        assert!(rep.summary.iter().any(|l| l == "TrackMAP"));

        // Serde round-trip preserves exact report.
        let bytes = serde_json::to_vec(&ev).expect("ser");
        let rt: TrackingEval = serde_json::from_slice(&bytes).expect("de");
        assert_eq!(rt.report().expect("rt").metrics, rep.metrics);
    }

    // 2. Single-class YouTubeVIS report also attaches TrackAP* metrics and params["geometry"].
    let classes_1 = Classes::from_categories(vec![Category {
        id: 1,
        name: "cat".to_owned(),
        ..Default::default()
    }])
    .expect("c1");
    let seq_1 = Sequence::new(
        "s1",
        2,
        Annotations::from_columns(
            ObjectColumns::new(vec![1, 1])
                .boxes(
                    vec![[0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 5.0, 5.0]],
                    BoxFormat::Xywh,
                )
                .frame_ids(vec![1, 2])
                .track_ids(vec![1, 1])
                .areas(vec![2000.0, 2000.0]),
        )
        .expect("anns"),
    )
    .expect("seq")
    .with_classes(classes_1);
    let pred_1 = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 5.0, 5.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 2])
            .track_ids(vec![1, 1])
            .scores(vec![0.9, 0.9]),
    )
    .expect("pred");
    let mut ev_1 =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev_1");
    ev_1.update_sequence(&seq_1, &pred_1).expect("u1");
    let rep_1 = ev_1.report().expect("rep_1");
    assert_eq!(rep_1.params["geometry"], "box");
    assert!(rep_1.metrics["TrackAP"].expect("TrackAP") > 0.99);
    assert_eq!(rep_1.metrics["TrackAPs"], None);
    assert!(rep_1.metrics["TrackAPm"].expect("TrackAPm") > 0.99);
    assert_eq!(rep_1.metrics["TrackAR1"], Some(1.0));
    assert_eq!(rep_1.metrics["TrackAR10"], Some(1.0));

    // 3. Sparse active geometry skipping vs error when zero active rows or bbox absent under Box.
    // Track 1 has mask on frame 1 and bbox-only on frame 2 -> Mask skips frame 2 and succeeds;
    // Box skips frame 1 and succeeds.
    let sparse_gt = dir.path().join("sparse_gt.json");
    let sparse_pred = dir.path().join("sparse_pred.json");
    std::fs::write(
        &sparse_gt,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [{"id": 1, "length": 2, "width": 40, "height": 40}],
            "annotations": [{
                "id": 1, "video_id": 1, "category_id": 1,
                "bboxes": [null, [0.0, 0.0, 5.0, 5.0]],
                "segmentations": [{"size": [40, 40], "counts": r_gt1}, null]
            }]
        }))
        .expect("ser"),
    )
    .expect("write");
    std::fs::write(
        &sparse_pred,
        serde_json::to_string(&serde_json::json!([{
            "video_id": 1, "category_id": 1, "score": 0.9,
            "bboxes": [null, [0.0, 0.0, 5.0, 5.0]],
            "segmentations": [{"size": [40, 40], "counts": r_gt1}, null]
        }]))
        .expect("ser"),
    )
    .expect("write");
    let s_gt = load_ytvis(&sparse_gt).expect("sparse gt");
    let s_pred = load_ytvis_predictions(&sparse_pred, Some(&s_gt)).expect("sparse pred");
    for geom in [TrackingGeometry::Mask, TrackingGeometry::Box] {
        let mut ev_s =
            TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), geom, 0.5, 0.5).expect("ev");
        ev_s.update_dataset(&s_gt, &s_pred).expect("sparse eval");
        assert!(ev_s.report().expect("rep").metrics["TrackAP"].expect("ap") > 0.99);
    }

    // Mask-only dataset evaluated under Box errors (never silently derives boxes from masks).
    let mask_only_gt = dir.path().join("mask_only_gt.json");
    std::fs::write(
        &mask_only_gt,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [{"id": 1, "length": 1, "width": 40, "height": 40}],
            "annotations": [{
                "id": 1, "video_id": 1, "category_id": 1,
                "segmentations": [{"size": [40, 40], "counts": r_gt1}]
            }]
        }))
        .expect("ser"),
    )
    .expect("write");
    let mo_gt = load_ytvis(&mask_only_gt).expect("mask only gt");
    let mask_only_pred = dir.path().join("mask_only_pred.json");
    std::fs::write(
        &mask_only_pred,
        serde_json::to_string(&serde_json::json!([{
            "video_id": 1, "category_id": 1, "score": 0.9,
            "segmentations": [{"size": [40, 40], "counts": r_gt1}]
        }]))
        .expect("ser"),
    )
    .expect("write");
    let mo_pred = load_ytvis_predictions(&mask_only_pred, Some(&mo_gt)).expect("mask only pred");
    let mut ev_mo =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev");
    assert!(matches!(
        ev_mo.update_dataset(&mo_gt, &mo_pred),
        Err(Error::InvalidInput(msg)) if msg.contains("no boxes")
    ));

    // Track with zero active rows for active geometry errors.
    let zero_active_gt = dir.path().join("zero_active_gt.json");
    std::fs::write(
        &zero_active_gt,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [{"id": 1, "length": 2, "width": 40, "height": 40}],
            "annotations": [
                {
                    "id": 1, "video_id": 1, "category_id": 1,
                    "bboxes": [[0.0, 0.0, 5.0, 5.0], null],
                    "segmentations": [{"size": [40, 40], "counts": r_gt1}, null]
                },
                {
                    "id": 2, "video_id": 1, "category_id": 1,
                    "bboxes": [[10.0, 10.0, 5.0, 5.0], null],
                    "segmentations": [null, null]
                }
            ]
        }))
        .expect("ser"),
    )
    .expect("write");
    let za_gt = load_ytvis(&zero_active_gt).expect("za gt");
    let mut ev_za = TrackingEval::with_geometry(
        Some(Benchmark::YouTubeVis),
        TrackingGeometry::Mask,
        0.5,
        0.5,
    )
    .expect("ev");
    assert!(matches!(
        ev_za.update_dataset(&za_gt, &s_pred),
        Err(Error::InvalidInput(msg)) if msg.contains("zero active mask rows")
    ));

    // Manually constructed Sequence with crowd=true and missing track_id is rejected.
    let dir_mots = dir.path().join("mots_seq");
    let seq_dir = dir_mots.join("m1");
    std::fs::create_dir_all(seq_dir.join("gt")).expect("mkdir");
    std::fs::write(
        seq_dir.join("seqinfo.ini"),
        "[Sequence]\nname=m1\nimWidth=4\nimHeight=4\nseqLength=1\n",
    )
    .expect("ini");
    let rle_4 =
        hotcoco::mask::rle_to_string(&hotcoco::mask::encode(&[1u8; 16], 4, 4).expect("rle"));
    std::fs::write(
        seq_dir.join("gt").join("gt.txt"),
        format!("1 -1 10 4 4 {rle_4}\n"),
    )
    .expect("gt");
    let mots_ds = hotcoco::io::load_mots(&dir_mots, None).expect("load_mots");
    let mots_seq = &mots_ds.sequences()[0];
    let empty_mask_pred = Predictions::from_columns(
        ObjectColumns::new(vec![])
            .masks(Masks::new())
            .frame_ids(vec![])
            .track_ids(vec![])
            .scores(vec![]),
    )
    .expect("empty");
    let mut ev_crowd_tid = TrackingEval::new(Some(Benchmark::YouTubeVis), 0.5, 0.5).expect("ev");
    assert!(matches!(
        ev_crowd_tid.update_sequence(mots_seq, &empty_mask_pred),
        Err(Error::InvalidInput(msg)) if msg.contains("missing track_id")
    ));
}

#[test]
fn ytvis_positive_area_excludes_zero_frames() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    // GT without an `areas` column and DT both have one frame of area 2000 (medium)
    // and one frame of area 0. Averaging the zero would give 1000 (small).
    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "obj".to_owned(),
        ..Default::default()
    }])
    .expect("classes");
    let gt_anns = Annotations::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 40.0, 50.0], [0.0, 0.0, 0.0, 0.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 2])
            .track_ids(vec![1, 1]),
    )
    .expect("gt_anns");
    let seq = Sequence::new("v1", 2, gt_anns)
        .expect("seq")
        .with_classes(classes.clone());

    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 40.0, 50.0], [0.0, 0.0, 0.0, 0.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 2])
            .track_ids(vec![10, 10])
            .scores(vec![0.9, 0.9]),
    )
    .expect("pred");

    let mut ev =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev");
    ev.update_sequence(&seq, &pred).expect("update");
    let rep = ev.report().expect("report");
    assert_eq!(rep.metrics["TrackAPs"], None);
    assert!(rep.metrics["TrackAPm"].expect("TrackAPm") > 0.99);
    assert_eq!(rep.metrics["TrackAPl"], None);

    // Also verify DT-side zero-area frame exclusion against a medium-area GT track.
    let gt_med_only = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 40.0, 50.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1]),
    )
    .expect("gt_med_only");
    let seq_med = Sequence::new("v1", 2, gt_med_only)
        .expect("seq_med")
        .with_classes(classes);
    let pred_dt_zero = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 40.0, 50.0], [10.0, 10.0, 0.0, 0.0]],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 2])
            .track_ids(vec![10, 10])
            .scores(vec![0.9, 0.9]),
    )
    .expect("pred_dt_zero");
    let mut ev_dt =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev_dt");
    ev_dt
        .update_sequence(&seq_med, &pred_dt_zero)
        .expect("update");
    let rep_dt = ev_dt.report().expect("report");
    assert_eq!(rep_dt.metrics["TrackAPs"], None);
    assert!(rep_dt.metrics["TrackAPm"].expect("TrackAPm") > 0.99);
}

#[test]
fn ytvis_constant_repeated_scores_preserve_exact_tie_break() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    // (0.1 + 0.1 + 0.1) / 3.0 == 0.10000000000000002 > 0.1 in IEEE-754.
    // Preserving the constant score verbatim keeps TP (track 1, len 1) ahead of
    // FP (track 2, len 3) in stable insertion order.
    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "obj".to_owned(),
        ..Default::default()
    }])
    .expect("classes");
    let gt_anns = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 20.0, 20.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1]),
    )
    .expect("gt_anns");
    let seq = Sequence::new("v1", 3, gt_anns)
        .expect("seq")
        .with_classes(classes);

    let pred = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1, 1, 1])
            .boxes(
                vec![
                    [0.0, 0.0, 20.0, 20.0],
                    [100.0, 100.0, 10.0, 10.0],
                    [100.0, 100.0, 10.0, 10.0],
                    [100.0, 100.0, 10.0, 10.0],
                ],
                BoxFormat::Xywh,
            )
            .frame_ids(vec![1, 1, 2, 3])
            .track_ids(vec![1, 2, 2, 2])
            .scores(vec![0.1, 0.1, 0.1, 0.1]),
    )
    .expect("pred");

    let mut ev =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev");
    ev.update_sequence(&seq, &pred).expect("update");
    let rep = ev.report().expect("report");
    assert!(rep.metrics["TrackAP50"].expect("TrackAP50") > 0.99);
    assert_eq!(rep.metrics["TrackAR1"], Some(1.0));
}

#[test]
fn ytvis_predicted_only_class_survives_merge_both_orders() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, ObjectColumns, Predictions, Sequence};
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    // Sequence 1 has no listed classes and no GT, only a cat=2 FP prediction.
    let seq1 = Sequence::new(
        "v1",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![])
                .boxes(vec![], BoxFormat::Xywh)
                .frame_ids(vec![])
                .track_ids(vec![]),
        )
        .expect("empty_gt"),
    )
    .expect("seq1");
    let pred1 = Predictions::from_columns(
        ObjectColumns::new(vec![2])
            .boxes(vec![[10.0, 10.0, 20.0, 20.0]], BoxFormat::Xywh)
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.8]),
    )
    .expect("pred1");

    // Sequence 2 has GT cat=2 and no predictions.
    let classes2 = Classes::from_categories(vec![Category {
        id: 2,
        name: "cat".to_owned(),
        ..Default::default()
    }])
    .expect("classes");
    let seq2 = Sequence::new(
        "v2",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![2])
                .boxes(vec![[0.0, 0.0, 20.0, 20.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("gt2"),
    )
    .expect("seq2")
    .with_classes(classes2);
    let pred2 = Predictions::from_columns(
        ObjectColumns::new(vec![])
            .boxes(vec![], BoxFormat::Xywh)
            .frame_ids(vec![])
            .track_ids(vec![])
            .scores(vec![]),
    )
    .expect("pred2");

    let mut ev1 =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev1");
    ev1.update_sequence(&seq1, &pred1).expect("u1");
    let mut ev2 =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev2");
    ev2.update_sequence(&seq2, &pred2).expect("u2");

    let mut merged_12 = ev1.clone();
    merged_12.merge(&ev2).expect("merge 1<-2");
    let mut merged_21 = ev2.clone();
    merged_21.merge(&ev1).expect("merge 2<-1");

    let rep_12 = merged_12.report().expect("rep_12");
    let rep_21 = merged_21.report().expect("rep_21");
    assert_eq!(rep_12.metrics["CLR_FP"], Some(1.0));
    assert_eq!(rep_12.metrics["Dets"], Some(1.0));
    assert_eq!(rep_12.metrics["CLR_FP"], rep_21.metrics["CLR_FP"]);
    assert_eq!(rep_12.metrics["Dets"], rep_21.metrics["Dets"]);
    assert_eq!(rep_12.metrics["TrackAP"], rep_21.metrics["TrackAP"]);
}

#[test]
fn load_ytvis_sequence_name_collisions() {
    use hotcoco::data::Sequence;
    use hotcoco::io::load_ytvis;

    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Duplicate explicit video.name is rejected.
    let dup_explicit = dir.path().join("dup_explicit.json");
    std::fs::write(
        &dup_explicit,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [
                {"id": 1, "name": "same", "length": 1, "width": 10, "height": 10},
                {"id": 2, "name": "same", "length": 1, "width": 10, "height": 10}
            ],
            "annotations": []
        }))
        .expect("ser"),
    )
    .expect("write");
    assert!(matches!(
        load_ytvis(&dup_explicit),
        Err(Error::InvalidInput(msg)) if msg.contains("duplicate video name")
    ));

    // 2. Folder prefix colliding with another video's fallback id.
    let folder_vs_id = dir.path().join("folder_vs_id.json");
    std::fs::write(
        &folder_vs_id,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [
                {"id": 1, "file_names": ["2/000.jpg"], "width": 10, "height": 10},
                {"id": 2, "file_names": ["000.jpg"], "width": 10, "height": 10}
            ],
            "annotations": []
        }))
        .expect("ser"),
    )
    .expect("write");
    let ds2 = load_ytvis(&folder_vs_id).expect("folder_vs_id");
    let names2: Vec<&str> = ds2.sequences().iter().map(Sequence::name).collect();
    assert_eq!(names2.len(), 2);
    assert_ne!(names2[0], names2[1]);
    assert!(names2.contains(&"2"));

    // 3. Explicit name colliding with another video's folder prefix.
    let explicit_vs_folder = dir.path().join("explicit_vs_folder.json");
    std::fs::write(
        &explicit_vs_folder,
        serde_json::to_string(&serde_json::json!({
            "categories": [{"id": 1, "name": "cat"}],
            "videos": [
                {"id": 1, "name": "2", "length": 1, "width": 10, "height": 10},
                {"id": 2, "file_names": ["2/000.jpg"], "width": 10, "height": 10}
            ],
            "annotations": []
        }))
        .expect("ser"),
    )
    .expect("write");
    let ds3 = load_ytvis(&explicit_vs_folder).expect("explicit_vs_folder");
    let names3: Vec<&str> = ds3.sequences().iter().map(Sequence::name).collect();
    assert_eq!(names3, vec!["2", "video_2"]);
}

#[test]
fn sequence_id_cross_checked_alongside_sequence_name_and_image_id() {
    use hotcoco::BoxFormat;
    use hotcoco::data::{Annotations, Classes, Dataset, ObjectColumns, Predictions, Sequence};
    use hotcoco::tracking::TrackingGeometry;
    use hotcoco::types::Category;

    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "obj".to_owned(),
        ..Default::default()
    }])
    .expect("classes");
    let seq = Sequence::new(
        "v7",
        1,
        Annotations::from_columns(
            ObjectColumns::new(vec![1])
                .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
                .frame_ids(vec![1])
                .track_ids(vec![1]),
        )
        .expect("gt"),
    )
    .expect("seq")
    .with_classes(classes.clone());
    let ds = Dataset::from_sequences(classes, vec![seq.clone()]).expect("ds");
    let img_id = ds.sequences()[0].frames()[0].id();

    // 1. update_sequence with matching sequence_names AND mismatched sequence_ids.
    let pred_seq = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .sequence_names(vec!["v7".into()])
            .sequence_ids(vec![999])
            .frame_ids(vec![1])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred_seq");
    let mut ev =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev");
    assert!(matches!(
        ev.update_sequence(&seq, &pred_seq),
        Err(Error::InvalidInput(msg)) if msg.contains("sequence_id")
    ));

    // 2. update_dataset branch 1: matching sequence_names + frame_ids AND mismatched sequence_ids.
    assert!(matches!(
        ev.update_dataset(&ds, &pred_seq),
        Err(Error::InvalidInput(msg)) if msg.contains("sequence_id")
    ));

    // 3. update_dataset branch 2: matching image_ids AND mismatched sequence_ids.
    let pred_img = Predictions::from_columns(
        ObjectColumns::new(vec![1])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh)
            .image_ids(vec![img_id])
            .sequence_ids(vec![999])
            .track_ids(vec![1])
            .scores(vec![0.9]),
    )
    .expect("pred_img");
    assert!(matches!(
        ev.update_dataset(&ds, &pred_img),
        Err(Error::InvalidInput(msg)) if msg.contains("sequence_id")
    ));
}

#[test]
fn polygon_without_canvas_size_errors_in_tao_and_ytvis() {
    use hotcoco::io::{load_tao, load_tao_predictions, load_ytvis, load_ytvis_predictions};

    let dir = tempfile::tempdir().expect("tempdir");
    let poly = serde_json::json!([[0, 0, 10, 0, 10, 10, 0, 10]]);

    let yt_gt = dir.path().join("yt_gt.json");
    std::fs::write(
        &yt_gt,
        serde_json::to_string(&serde_json::json!({
            "videos": [{"id": 1, "length": 1}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [{"id": 1, "video_id": 1, "category_id": 1, "segmentations": [poly]}]
        }))
        .expect("ser"),
    )
    .expect("write");
    assert!(matches!(
        load_ytvis(&yt_gt),
        Err(Error::InvalidInput(msg)) if msg.contains("width and height")
    ));

    let yt_pred = dir.path().join("yt_pred.json");
    std::fs::write(
        &yt_pred,
        serde_json::to_string(&serde_json::json!([
            {"video_id": 1, "category_id": 1, "score": 0.9, "segmentations": [poly]}
        ]))
        .expect("ser"),
    )
    .expect("write");
    assert!(matches!(
        load_ytvis_predictions(&yt_pred, None),
        Err(Error::InvalidInput(msg)) if msg.contains("width and height")
    ));

    let tao_gt = dir.path().join("tao_gt.json");
    std::fs::write(
        &tao_gt,
        serde_json::to_string(&serde_json::json!({
            "videos": [{"id": 1, "name": "v1"}],
            "images": [{"id": 1, "video_id": 1, "frame_index": 0}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "track_id": 1, "segmentation": poly}]
        }))
        .expect("ser"),
    )
    .expect("write");
    assert!(matches!(
        load_tao(&tao_gt),
        Err(Error::InvalidInput(msg)) if msg.contains("width and height")
    ));

    let tao_pred = dir.path().join("tao_pred.json");
    std::fs::write(
        &tao_pred,
        serde_json::to_string(&serde_json::json!([
            {"image_id": 1, "category_id": 1, "track_id": 1, "score": 0.9, "segmentation": poly}
        ]))
        .expect("ser"),
    )
    .expect("write");
    assert!(matches!(
        load_tao_predictions(&tao_pred, None),
        Err(Error::InvalidInput(msg)) if msg.contains("width and height")
    ));
}

#[test]
fn ytvis_empty_polygon_segmentation_skipped_like_null() {
    use hotcoco::io::{load_ytvis, load_ytvis_predictions};
    use hotcoco::tracking::TrackingGeometry;

    let dir = tempfile::tempdir().expect("tempdir");
    let poly = serde_json::json!([[0, 0, 10, 0, 10, 10, 0, 10]]);

    // 1. Mask-only track with [poly, []] skips frame 2 completely.
    let gt1 = dir.path().join("gt1.json");
    let pred1 = dir.path().join("pred1.json");
    std::fs::write(
        &gt1,
        serde_json::to_string(&serde_json::json!({
            "videos": [{"id": 1, "width": 20, "height": 20, "length": 2}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [{"id": 1, "video_id": 1, "category_id": 1, "segmentations": [poly, []]}]
        }))
        .expect("ser"),
    )
    .expect("write");
    std::fs::write(
        &pred1,
        serde_json::to_string(&serde_json::json!([
            {"video_id": 1, "category_id": 1, "score": 0.9, "segmentations": [poly, []]}
        ]))
        .expect("ser"),
    )
    .expect("write");
    let ds1 = load_ytvis(&gt1).expect("gt1");
    let p1 = load_ytvis_predictions(&pred1, Some(&ds1)).expect("pred1");
    let mut ev1 = TrackingEval::with_geometry(
        Some(Benchmark::YouTubeVis),
        TrackingGeometry::Mask,
        0.5,
        0.5,
    )
    .expect("ev1");
    ev1.update_dataset(&ds1, &p1).expect("update1");
    let rep1 = ev1.report().expect("rep1");
    assert_eq!(rep1.metrics["HOTA"], Some(1.0));
    let expected_ap = 1.0 / (1.0 + f64::EPSILON);
    assert!(
        (rep1.metrics["TrackAP50"].expect("TrackAP50") - expected_ap).abs() < 1e-15,
        "TrackAP50: {:?}, expected ~{expected_ap}",
        rep1.metrics["TrackAP50"]
    );
    assert_eq!(rep1.metrics["CLR_FP"], Some(0.0));
    assert_eq!(rep1.metrics["Dets"], Some(1.0));
    assert_eq!(rep1.metrics["GT_Dets"], Some(1.0));

    // 2. Dual-geometry track with segmentations: [poly, []] and bboxes: [b1, b2]
    //    keeps frame 2 for Box (Dets=2) and skips it for Mask (Dets=1).
    let gt2 = dir.path().join("gt2.json");
    let pred2 = dir.path().join("pred2.json");
    std::fs::write(
        &gt2,
        serde_json::to_string(&serde_json::json!({
            "videos": [{"id": 1, "width": 20, "height": 20, "length": 2}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [{
                "id": 1, "video_id": 1, "category_id": 1,
                "bboxes": [[0, 0, 10, 10], [2, 2, 10, 10]],
                "segmentations": [poly, []]
            }]
        }))
        .expect("ser"),
    )
    .expect("write");
    std::fs::write(
        &pred2,
        serde_json::to_string(&serde_json::json!([{
            "video_id": 1, "category_id": 1, "score": 0.9,
            "bboxes": [[0, 0, 10, 10], [2, 2, 10, 10]],
            "segmentations": [poly, []]
        }]))
        .expect("ser"),
    )
    .expect("write");
    let ds2 = load_ytvis(&gt2).expect("gt2");
    let p2 = load_ytvis_predictions(&pred2, Some(&ds2)).expect("pred2");

    let mut ev_mask = TrackingEval::with_geometry(
        Some(Benchmark::YouTubeVis),
        TrackingGeometry::Mask,
        0.5,
        0.5,
    )
    .expect("ev_mask");
    ev_mask.update_dataset(&ds2, &p2).expect("u_mask");
    assert_eq!(ev_mask.report().expect("rm").metrics["Dets"], Some(1.0));

    let mut ev_box =
        TrackingEval::with_geometry(Some(Benchmark::YouTubeVis), TrackingGeometry::Box, 0.5, 0.5)
            .expect("ev_box");
    ev_box.update_dataset(&ds2, &p2).expect("u_box");
    assert_eq!(ev_box.report().expect("rb").metrics["Dets"], Some(2.0));
}
