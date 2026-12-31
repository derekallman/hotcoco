"""TAO and BURST tracking parity: hotcoco vs TrackEval TAO & TrackMAP.

The fixture (`fixtures/tao_expected.json`) holds synthetic TAO (box) and BURST
(RLE mask) sequences and what TrackEval `12c8791` computed for them under
numpy 1.23.5, scipy 1.15.3, and pycocotools 2.0.11; `scripts/gen_tao_fixtures.py`
regenerates it (`just gen-tao-fixtures`). See `plans/TAO-ORACLE-NOTES.md` for
why `burst_mask_3d_iou` uses `pycocotools.mask` + TrackEval's metric classes
directly and for every discrepancy flagged against the Slice 5B contract.

Every case is verified through both Python TAO input paths:

- `io.load_tao(gt_json)` / `io.load_tao_predictions(pred_json, gt=gt)`
  -> `TrackingEval("TAO", geometry=...).update_dataset(gt, pred)`
- Per-sequence `TrackingEval("TAO", geometry=...).update_sequence(seq, seq_pred)`
  combined via `.merge()`.

    uv run pytest tests/test_parity_tao.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hotcoco import Predictions, io
from hotcoco.tracking import TrackingEval

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURE = json.loads((FIXTURES_DIR / "tao_expected.json").read_text())
CASES = FIXTURE["cases"]
CASE_NAMES = list(CASES)
ERROR_CASES = FIXTURE["error_cases"]

CURVE_MEAN_FIELDS = ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA", "OWTA")
CURVE_FIELDS = (*CURVE_MEAN_FIELDS, "HOTA_TP", "HOTA_FN", "HOTA_FP")
TRACKMAP_SUMMARY_KEYS = ("TrackAP", "TrackAP50", "TrackAP75")
FREQ_KEYS = ("TrackAPr", "TrackAPc", "TrackAPf")

EXPECTED_CASES = {
    "perfect_multi_class_box",
    "federated_neg_categories",
    "not_exhaustive_categories",
    "partial_overlap_idsw_and_trackmap",
    "frequency_buckets_rcf",
    "max_detections_and_score_ranking",
    "burst_mask_3d_iou",
    "empty_pred_and_multi_video_merge",
}
EXPECTED_ERROR_CASES = {
    "dup_pred_id_same_frame",
    "dup_gt_id_same_frame",
    "missing_neg_category_ids",
    "invalid_class_to_eval",
    "empty_gt_annotations",
    "pred_missing_score",
}


def _write_tao_case(tmp_path, case):
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    gt_path.write_text(json.dumps(case["gt"]))
    pred_path.write_text(json.dumps(case["pred"]))
    return gt_path, pred_path


def _empty_predictions(geometry: str) -> Predictions:
    if geometry == "mask":
        return Predictions(labels=[], masks=[], track_ids=[], frame_ids=[], scores=[])
    return Predictions(labels=[], xywh=[], track_ids=[], frame_ids=[], scores=[])


def _eval_case(tmp_path, case, feed):
    gt_path, pred_path = _write_tao_case(tmp_path, case)
    geometry = case["geometry"]
    gt = io.load_tao(gt_path)
    pred = io.load_tao_predictions(pred_path, gt=gt)

    if feed == "dataset":
        ev = TrackingEval("TAO", geometry=geometry)
        ev.update_dataset(gt, pred)
        return ev

    if feed == "sequence_merge":
        ev = TrackingEval("TAO", geometry=geometry)
        seq_names = pred.sequence_names or []
        for seq in gt.sequences:
            mask = [name == seq.name for name in seq_names]
            seq_pred = pred.filter(mask) if any(mask) else _empty_predictions(geometry)
            shard = TrackingEval("TAO", geometry=geometry)
            shard.update_sequence(seq, seq_pred)
            ev.merge(shard)
        return ev

    raise ValueError(f"unknown feed path: {feed}")


def _to_curve_lists(curves):
    return {name: np.asarray(values, dtype=float).tolist() for name, values in curves.items()}


def _tracking_mismatches(at, scalars, curves, want, *, include_track_ap: bool):
    """Compare hotcoco scalars/curves against TrackEval's flattened oracle dict."""
    found = []
    for field, w in want.items():
        if field.startswith(("AP_", "AR_")):
            # TrackMAP's per-threshold area/time range arrays are optional extra outputs.
            continue
        if field in (*TRACKMAP_SUMMARY_KEYS, *FREQ_KEYS) and not include_track_ap:
            continue
        if isinstance(w, list):
            g = curves.get(field)
            if g is None or len(g) != len(w) or not all(a == b for a, b in zip(g, w)):
                found.append(f"{at} curve {field}: {g!r}, expected {w!r}")
            if field in CURVE_MEAN_FIELDS:
                s = scalars.get(field)
                expected_mean = float(np.mean(w))
                if not (isinstance(s, float) and s == expected_mean):
                    found.append(f"{at} scalar {field}: {s!r}, expected {expected_mean!r}")
        else:
            g = scalars.get(field)
            if not (isinstance(g, (int, float)) and not isinstance(g, bool) and g == w):
                found.append(f"{at} {field}: {g!r}, expected {w!r}")
    return found


@pytest.mark.parametrize("feed", ["dataset", "sequence_merge"])
@pytest.mark.parametrize("case_name", CASE_NAMES)
def test_matches_trackeval_tao_on_every_field(tmp_path, case_name, feed):
    case = CASES[case_name]
    ev = _eval_case(tmp_path, case, feed)
    report = ev.compute()

    assert report.task == "tracking"
    assert report.provenance == "parity_verified"
    assert report.deviations == []
    assert sorted(report.per_class) == sorted(case["per_class"])

    combined_scalars = dict(report.metrics)
    combined_curves = _to_curve_lists(report.curves)
    assert combined_curves["alphas"] == FIXTURE["alphas"]

    found = _tracking_mismatches(
        "combined", combined_scalars, combined_curves, case["combined_cls_av"], include_track_ap=True
    )

    for key in FREQ_KEYS:
        if key in case["combined_cls_av"]:
            assert key in combined_scalars, f"missing expected frequency bucket {key}"
        else:
            assert key not in combined_scalars, f"unexpected frequency bucket {key}"

    for cls_name, want_cls in case["per_class"].items():
        got_cls = dict(report.per_class[cls_name])
        for field in (*TRACKMAP_SUMMARY_KEYS,):
            g = got_cls.get(field)
            w = want_cls[field]
            if not (isinstance(g, (int, float)) and not isinstance(g, bool) and g == w):
                found.append(f"per_class[{cls_name!r}] {field}: {g!r}, expected {w!r}")
        for field, w in want_cls.items():
            if isinstance(w, list) or field.startswith(("AP_", "AR_")) or field in TRACKMAP_SUMMARY_KEYS:
                continue
            g = got_cls.get(field)
            if not (isinstance(g, (int, float)) and not isinstance(g, bool) and g == w):
                found.append(f"per_class[{cls_name!r}] {field}: {g!r}, expected {w!r}")

    assert sorted(report.per_group) == sorted(case["per_sequence"])
    for seq_name, per_cls_seq in case["per_sequence"].items():
        expected_frames = max(v["Frames"] for v in per_cls_seq.values())
        assert report.per_group[seq_name]["Frames"] == expected_frames, seq_name

    assert not found, "\n".join(found)


def test_tracking_mismatches_can_fail():
    """Guard check: the comparator must flag TrackAP, FP, curve, and missing-key regressions."""
    want = CASES["federated_neg_categories"]["combined_cls_av"]
    scalars = {}
    curves = {"alphas": list(FIXTURE["alphas"])}
    for k, v in want.items():
        if k.startswith(("AP_", "AR_")):
            continue
        if isinstance(v, list):
            curves[k] = list(v)
            if k in CURVE_MEAN_FIELDS:
                scalars[k] = float(np.mean(v))
        else:
            scalars[k] = float(v)
    assert _tracking_mismatches("c", scalars, curves, want, include_track_ap=True) == []

    # 1. TrackAP50 off by 1 ulp.
    bumped_ap = {**scalars, "TrackAP50": float(np.nextafter(scalars["TrackAP50"], 2.0))}
    assert any("TrackAP50" in m for m in _tracking_mismatches("c", bumped_ap, curves, want, include_track_ap=True))

    # 2. Neg-category FP dropped (CLR_FP off by 1).
    dropped_fp = {**scalars, "CLR_FP": scalars["CLR_FP"] - 1.0}
    assert any("CLR_FP" in m for m in _tracking_mismatches("c", dropped_fp, curves, want, include_track_ap=True))

    # 3. HOTA curve off by 1 ulp.
    bumped_hota = {**curves, "HOTA": [*curves["HOTA"][:-1], float(np.nextafter(curves["HOTA"][-1], 2.0))]}
    assert any("HOTA" in m for m in _tracking_mismatches("c", scalars, bumped_hota, want, include_track_ap=True))


def test_tao_update_and_update_folders_refused(tmp_path):
    """Approved Slice 5B contract: update() and update_folders() raise ValueError for TAO."""
    ev = TrackingEval("TAO")
    with pytest.raises(ValueError):
        ev.update("seq", np.empty((0, 9)), np.empty((0, 7)), num_frames=1)
    with pytest.raises(ValueError):
        ev.update_folders(tmp_path, tmp_path)


def test_the_fixture_is_whole_and_trackevals():
    """Verify pinned TrackEval commit, shapes, and case registry."""
    assert FIXTURE["trackeval_commit"].startswith("12c8791")
    assert FIXTURE["benchmark"] == "TAO"
    assert FIXTURE["eps"] == sys.float_info.epsilon
    assert len(FIXTURE["alphas"]) == 19
    assert len(FIXTURE["trackmap_iou_thresholds"]) == 10
    assert set(CASES) == EXPECTED_CASES
    assert {c["name"] for c in ERROR_CASES} == EXPECTED_ERROR_CASES
    assert CASES["burst_mask_3d_iou"]["geometry"] == "mask"
    assert CASES["burst_mask_3d_iou"]["oracle_source"] == "trackeval_metrics_pycocotools_mask"


@pytest.mark.parametrize(
    "case",
    [
        c
        for c in ERROR_CASES
        # `invalid_class_to_eval` tests TrackEval's CLASSES_TO_EVAL config option;
        # `missing_neg_category_ids` intentionally defaults to [] under the Slice 5B contract.
        if c["name"] not in ("invalid_class_to_eval", "missing_neg_category_ids")
    ],
    ids=lambda c: c["name"],
)
def test_refuses_what_trackeval_refuses(tmp_path, case):
    gt_path, pred_path = _write_tao_case(tmp_path, case)
    with pytest.raises(ValueError):
        gt = io.load_tao(gt_path)
        pred = io.load_tao_predictions(pred_path, gt=gt)
        TrackingEval("TAO").update_dataset(gt, pred)
