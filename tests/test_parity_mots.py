"""MOTS tracking parity: hotcoco vs TrackEval MOTSChallenge, through the Python API.

The fixture (`fixtures/mots_expected.json`) holds synthetic MOTS sequences
(6-column space-delimited COCO compressed RLE masks, class-10 ignore regions,
multi-class raw rows) and what TrackEval `12c8791` (`MOTSChallenge`) computed
for them under numpy 1.23.5, scipy 1.15.3, and pycocotools 2.0.11;
`scripts/gen_mots_fixtures.py` regenerates it (`just gen-mots-fixtures`).

Every case is verified through both Python MOTS input paths:

- `TrackingEval("MOTS").update_folders(gt_dir, pred_dir)`
- `hotcoco.io.load_mots(gt_dir)` / `hotcoco.io.load_mots_predictions(pred_dir, gt=gt)`
  -> `TrackingEval("MOTS").update_dataset(gt, pred)`

Both paths are held to exact agreement on all 44 scalars, all 12 per-threshold
curves, per-sequence `Frames`, `provenance == "parity_verified"`, and
`per_class["pedestrian"]`.

    uv run pytest tests/test_parity_mots.py -v
"""

from __future__ import annotations

import json
import sys

import hotcoco
import numpy as np
import pytest
from helpers import FIXTURES_DIR
from hotcoco.tracking import TrackingEval

FIXTURE = json.loads((FIXTURES_DIR / "mots_expected.json").read_text())
CASES = FIXTURE["cases"]
CASE_NAMES = list(CASES)
ERROR_CASES = FIXTURE["error_cases"]

CURVE_MEAN_FIELDS = ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA", "OWTA")
EXPECTED_CASES = {
    "perfect_match",
    "partial_overlap_and_idsw",
    "ignore_region_boundary",
    "ignore_suppresses_entire_track_id",
    "multi_class_raw_checks_and_filter",
    "non_empty_raw_empty_after_class_filter",
    "empty_and_zero_det_sequences",
    "multi_sequence_combined",
}
EXPECTED_ERROR_CASES = {
    "gt_overlapping_masks",
    "gt_overlapping_masks_cross_class",
    "gt_overlapping_ignore_region",
    "pred_overlapping_masks",
    "duplicate_gt_id_cross_class",
    "duplicate_pred_id_same_frame",
    "frame_zero",
    "frame_exceeds_seq_length",
}


def write_mots_benchmark(root, seq_lengths, gt_rows, pred_rows):
    """Write a case in TrackEval's MOTS folder layout: ``gt/<seq>/gt/gt.txt``,
    ``gt/<seq>/seqinfo.ini``, and ``pred/<seq>.txt``."""
    gt_root, pred_root = root / "gt", root / "pred"
    pred_root.mkdir(parents=True, exist_ok=True)
    for seq, length in seq_lengths.items():
        (gt_root / seq / "gt").mkdir(parents=True, exist_ok=True)
        (gt_root / seq / "seqinfo.ini").write_text(f"[Sequence]\nname={seq}\nseqLength={length}\n")
        gt_lines = gt_rows[seq]
        (gt_root / seq / "gt" / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""))
        pred_lines = pred_rows[seq]
        (pred_root / f"{seq}.txt").write_text("\n".join(pred_lines) + ("\n" if pred_lines else ""))
    return gt_root, pred_root


def _eval_case(tmp_path, case, feed):
    gt_root, pred_root = write_mots_benchmark(tmp_path, case["seq_lengths"], case["gt_rows"], case["pred_rows"])
    ev = TrackingEval("MOTS")
    if feed == "folders":
        n_seqs = ev.update_folders(gt_root, pred_root)
        assert n_seqs == len(case["seq_lengths"])
    elif feed == "dataset":
        gt = hotcoco.io.load_mots(gt_root)
        pred = hotcoco.io.load_mots_predictions(pred_root, gt=gt)
        ev.update_dataset(gt, pred)
    else:
        raise ValueError(f"unknown feed path: {feed}")
    return ev


def _to_curve_lists(curves):
    return {name: np.asarray(values, dtype=float).tolist() for name, values in curves.items()}


def mismatches(at, scalars, curves, want):
    """Return every field of ``want`` that ``scalars`` or ``curves`` does not
    hold exactly, and every extra field TrackEval does not report."""
    found = []
    for field, w in want.items():
        if isinstance(w, list):
            g = curves.get(field)
            same = g is not None and len(g) == len(w) and all(a == b for a, b in zip(g, w))
            if not same:
                found.append(f"{at} curve {field}: {g!r}, expected {w!r}")
            if field in CURVE_MEAN_FIELDS:
                s = scalars.get(field)
                expected_mean = float(np.mean(w))
                if not (isinstance(s, float) and s == expected_mean):
                    found.append(f"{at} scalar {field}: {s!r}, expected {expected_mean!r}")
        else:
            g = scalars.get(field)
            same = isinstance(g, (int, float)) and not isinstance(g, bool) and g == w
            if not same:
                found.append(f"{at} {field}: {g!r}, expected {w!r}")
    ours = (set(scalars) | set(curves)) - {"alphas", "Frames"}
    found += [f"{at}: {field} is not a field TrackEval reports" for field in sorted(ours - set(want))]
    return found


def _scalars_and_curves_from_want(want):
    """Construct exact matching scalar and curve dicts from a fixture entry."""
    scalars = {}
    curves = {"alphas": list(FIXTURE["alphas"])}
    for field, value in want.items():
        if isinstance(value, list):
            curves[field] = list(value)
            if field in CURVE_MEAN_FIELDS:
                scalars[field] = float(np.mean(value))
        else:
            scalars[field] = float(value)
    return scalars, curves


@pytest.mark.parametrize("feed", ["folders", "dataset"])
@pytest.mark.parametrize("case_name", CASE_NAMES)
def test_matches_trackeval_mots_on_every_field(tmp_path, case_name, feed):
    case = CASES[case_name]
    ev = _eval_case(tmp_path, case, feed)
    report = ev.compute()

    assert report.task == "tracking"
    assert report.provenance == "parity_verified"
    assert report.deviations == []
    assert list(report.per_class) == ["pedestrian"]

    combined_scalars = dict(report.metrics)
    combined_curves = _to_curve_lists(report.curves)
    assert combined_curves["alphas"] == FIXTURE["alphas"]

    found = mismatches("combined", combined_scalars, combined_curves, case["combined"])
    found += mismatches(
        "per_class['pedestrian']", dict(report.per_class["pedestrian"]), combined_curves, case["combined"]
    )

    assert sorted(report.per_group) == sorted(case["sequences"])
    for seq, want in case["sequences"].items():
        seq_curves = _to_curve_lists(ev.sequence_curves(seq))
        assert seq_curves["alphas"] == FIXTURE["alphas"], seq
        found += mismatches(seq, dict(report.per_group[seq]), seq_curves, want)
        assert report.per_group[seq]["Frames"] == want["Frames"], seq

    assert not found, "\n".join(found)


def test_mismatches_catches_ioa_boundary_and_smota_violations():
    """The gate must fail on an IoA == 0.5 boundary regression, an sMOTA
    perturbation, an integer count off by 1, a curve off by 1 ulp, or an extra
    field."""
    want = CASES["ignore_region_boundary"]["combined"]
    scalars, curves = _scalars_and_curves_from_want(want)
    assert mismatches("c", scalars, curves, want) == []

    # 1. Simulate IoA >= 0.5 suppression removing the IoA == 0.5 FP in ignore_region_boundary:
    # CLR_FP drops from 2 to 1, Dets drops from 3 to 2, sMOTA and MOTA shift from -1.428.../ -1.0 to 0.0.
    ioa_regressed = {**scalars, "CLR_FP": 1.0, "Dets": 2.0, "sMOTA": 0.0, "MOTA": 0.0}
    ioa_failures = mismatches("c", ioa_regressed, curves, want)
    assert any("sMOTA" in msg for msg in ioa_failures), ioa_failures
    assert any("CLR_FP" in msg for msg in ioa_failures), ioa_failures
    assert any("Dets" in msg for msg in ioa_failures), ioa_failures

    # 2. sMOTA off by 1 ulp.
    smota_bumped = {**scalars, "sMOTA": float(np.nextafter(scalars["sMOTA"], 2.0))}
    assert any("sMOTA" in msg for msg in mismatches("c", smota_bumped, curves, want))

    # 3. Count off by 1.
    assert mismatches("c", {**scalars, "IDSW": scalars["IDSW"] + 1.0}, curves, want)

    # 4. Curve off by 1 ulp.
    hota_bumped = {**curves, "HOTA": [*curves["HOTA"][:-1], float(np.nextafter(curves["HOTA"][-1], 2.0))]}
    assert any("HOTA" in msg for msg in mismatches("c", scalars, hota_bumped, want))

    # 5. Extra unexpected field.
    assert mismatches("c", {**scalars, "extra": 1.0}, curves, want)


def test_the_fixture_is_whole_and_trackevals():
    """A truncated or regenerated fixture from another commit would fail here."""
    assert FIXTURE["trackeval_commit"].startswith("12c8791")
    assert FIXTURE["benchmark"] == "MOTS"
    assert FIXTURE["eps"] == sys.float_info.epsilon
    assert len(FIXTURE["alphas"]) == 19
    assert set(CASES) == EXPECTED_CASES
    assert {c["name"] for c in ERROR_CASES} == EXPECTED_ERROR_CASES


@pytest.mark.parametrize("feed", ["folders", "dataset"])
@pytest.mark.parametrize("case", ERROR_CASES, ids=lambda c: c["name"])
def test_refuses_what_trackeval_refuses(tmp_path, case, feed):
    gt_root, pred_root = write_mots_benchmark(tmp_path, case["seq_lengths"], case["gt_rows"], case["pred_rows"])
    with pytest.raises(ValueError):
        if feed == "folders":
            TrackingEval("MOTS").update_folders(gt_root, pred_root)
        else:
            gt = hotcoco.io.load_mots(gt_root)
            pred = hotcoco.io.load_mots_predictions(pred_root, gt=gt)
            TrackingEval("MOTS").update_dataset(gt, pred)


def test_rejects_bad_rle_dim_mismatch_and_missing_files(tmp_path):
    """hotcoco enforces upfront RLE validation and same-frame dimension matching
    (deliberate improvements over TrackEval), plus FileNotFoundError on missing
    MOTS files."""
    valid_rle = CASES["perfect_match"]["gt_rows"]["seq-a"][0].split()[-1]

    # 1. Malformed RLE string (even when alone in a frame).
    bad_rle_dir = tmp_path / "bad_rle"
    gt_root, pred_root = write_mots_benchmark(
        bad_rle_dir, {"seq1": 1}, {"seq1": ["1 1 2 16 16 not_a_valid_rle"]}, {"seq1": [f"1 1 2 16 16 {valid_rle}"]}
    )
    with pytest.raises(ValueError):
        TrackingEval("MOTS").update_folders(gt_root, pred_root)
    with pytest.raises(ValueError):
        hotcoco.io.load_mots(gt_root)

    # 2. Same-frame mask dimension mismatch.
    dim_dir = tmp_path / "dim_mismatch"
    gt_root2, pred_root2 = write_mots_benchmark(
        dim_dir,
        {"seq1": 1},
        {"seq1": [f"1 1 2 16 16 {valid_rle}"]},
        {"seq1": [f"1 1 2 10 10 {CASES['empty_and_zero_det_sequences']['gt_rows']['seq-normal'][0].split()[-1]}"]},
    )
    with pytest.raises(ValueError):
        TrackingEval("MOTS").update_folders(gt_root2, pred_root2)

    # 3. Missing gt.txt, seqinfo.ini, or tracker file -> FileNotFoundError.
    missing_dir = tmp_path / "missing"
    gt_root3, pred_root3 = write_mots_benchmark(
        missing_dir, {"seq1": 1}, {"seq1": [f"1 1 2 16 16 {valid_rle}"]}, {"seq1": [f"1 1 2 16 16 {valid_rle}"]}
    )
    gt_mots = hotcoco.io.load_mots(gt_root3)
    (pred_root3 / "seq1.txt").unlink()
    with pytest.raises(FileNotFoundError):
        TrackingEval("MOTS").update_folders(gt_root3, pred_root3)
    with pytest.raises(FileNotFoundError):
        hotcoco.io.load_mots_predictions(pred_root3, gt=gt_mots)
    with pytest.raises(FileNotFoundError):
        hotcoco.io.load_mots_predictions(missing_dir / "nonexistent")

    (gt_root3 / "seq1" / "gt" / "gt.txt").unlink()
    with pytest.raises(FileNotFoundError):
        hotcoco.io.load_mots(gt_root3)

    missing_ini_dir = tmp_path / "missing_ini"
    gt_root4, _ = write_mots_benchmark(
        missing_ini_dir, {"seq1": 1}, {"seq1": [f"1 1 2 16 16 {valid_rle}"]}, {"seq1": [f"1 1 2 16 16 {valid_rle}"]}
    )
    (gt_root4 / "seq1" / "seqinfo.ini").unlink()
    with pytest.raises(FileNotFoundError):
        hotcoco.io.load_mots(gt_root4)
