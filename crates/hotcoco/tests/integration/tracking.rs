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
