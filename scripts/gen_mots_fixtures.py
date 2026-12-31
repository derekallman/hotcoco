"""gen_mots_fixtures.py — freeze TrackEval's MOTSChallenge scores as a test oracle.

Builds synthetic MOTS sequences using COCO compressed RLE masks, writes them in
the folder layout TrackEval's `MOTSChallenge` reads, runs TrackEval's own
`Evaluator` with the HOTA, CLEAR, Identity, and Count metrics, and freezes the
inputs and outputs to `tests/fixtures/mots_expected.json`.

    just gen-mots-fixtures

That recipe runs this script with `.venv-trackeval/bin/python` (TrackEval
pinned to the commit below, numpy 1.23.5, scipy 1.15.3, pycocotools 2.0.11).
The script refuses to run against any other TrackEval commit.

Each case carries a check that the rule it is named for actually fired (an
ignore-boundary case must keep `IoA == 0.5` and remove `IoA == 2/3`; a
suppression case must drop the suppressed track ID from `Count.IDs`), so a case
that silently stops exercising its rule fails here, not in review.

`error_cases` records inputs TrackEval refuses, with the exception it raises.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import scipy
from pycocotools import mask as mask_utils

with contextlib.redirect_stdout(io.StringIO()):
    # TrackEval prints a notice about BURST's optional pycocotools on import.
    import trackeval

TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "mots_expected.json"
EPS = float(np.finfo(float).eps)


def _check_trackeval_commit():
    """Refuse to freeze numbers from a TrackEval other than the pinned commit."""
    direct = distribution("trackeval").read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    if commit != TRACKEVAL_COMMIT:
        sys.exit(f"TrackEval commit is {commit!r}, expected {TRACKEVAL_COMMIT}; run `just setup-trackeval`")


# ---------------------------------------------------------------------------
# RLE and row helpers
# ---------------------------------------------------------------------------


def encode_mask(binary: np.ndarray) -> str:
    """Encode a 2D 0/1 uint8 array as COCO compressed LEB128 RLE UTF-8 string."""
    rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    return rle["counts"].decode("utf-8")


def encode_rect(h: int, w: int, y0: int, x0: int, y1: int, x1: int) -> str:
    """Encode a half-open rectangle [y0:y1, x0:x1] on an (h, w) canvas."""
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    m[y0:y1, x0:x1] = 1
    return encode_mask(m)


def encode_coords(h: int, w: int, coords: list[tuple[int, int]]) -> str:
    """Encode explicit (y, x) pixels on an (h, w) canvas."""
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    for y, x in coords:
        m[y, x] = 1
    return encode_mask(m)


def row(frame: int, tid: int, cls_id: int, h: int, w: int, rle: str) -> str:
    return f"{frame} {tid} {cls_id} {h} {w} {rle}"


# ---------------------------------------------------------------------------
# Running TrackEval MOTSChallenge
# ---------------------------------------------------------------------------


with contextlib.redirect_stdout(io.StringIO()):
    _METRICS = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
        trackeval.metrics.Count(),
    ]
ALPHAS = [float(a) for a in _METRICS[0].array_labels]
INTEGER_FIELDS = {"Frames"}
for _m in _METRICS:
    INTEGER_FIELDS |= set(_m.integer_fields) | set(_m.integer_array_fields)


def run_trackeval_mots(seq_lengths: dict[str, int], gt_rows: dict[str, list[str]], pred_rows: dict[str, list[str]]):
    """Run TrackEval's MOTSChallenge + Evaluator; returns res['MOTSChallenge']['tracker']."""
    seq_names = sorted(seq_lengths)
    with tempfile.TemporaryDirectory() as tmp:
        gt_dir = os.path.join(tmp, "gt")
        trk_dir = os.path.join(tmp, "trackers")
        os.makedirs(os.path.join(trk_dir, "tracker", "data"))
        for s in seq_names:
            os.makedirs(os.path.join(gt_dir, s, "gt"))
            with open(os.path.join(gt_dir, s, "seqinfo.ini"), "w") as f:
                f.write(f"[Sequence]\nname={s}\nseqLength={seq_lengths[s]}\n")
            with open(os.path.join(gt_dir, s, "gt", "gt.txt"), "w") as f:
                lines = gt_rows[s]
                f.write("\n".join(lines) + ("\n" if lines else ""))
            with open(os.path.join(trk_dir, "tracker", "data", f"{s}.txt"), "w") as f:
                lines = pred_rows[s]
                f.write("\n".join(lines) + ("\n" if lines else ""))
        seqmap = os.path.join(tmp, "seqmap.txt")
        with open(seqmap, "w") as f:
            f.write("name\n" + "".join(f"{s}\n" for s in seq_names))

        eval_config = {
            "USE_PARALLEL": False,
            "BREAK_ON_ERROR": True,
            "RETURN_ON_ERROR": False,
            "LOG_ON_ERROR": None,
            "PRINT_RESULTS": False,
            "PRINT_ONLY_COMBINED": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "DISPLAY_LESS_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_EMPTY_CLASSES": False,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
        }
        dataset_config = {
            "GT_FOLDER": gt_dir,
            "TRACKERS_FOLDER": trk_dir,
            "OUTPUT_FOLDER": os.path.join(tmp, "output"),
            "TRACKERS_TO_EVAL": ["tracker"],
            "CLASSES_TO_EVAL": ["pedestrian"],
            "SPLIT_TO_EVAL": "train",
            "INPUT_AS_ZIP": False,
            "PRINT_CONFIG": False,
            "TRACKER_SUB_FOLDER": "data",
            "OUTPUT_SUB_FOLDER": "",
            "TRACKER_DISPLAY_NAMES": None,
            "SEQMAP_FOLDER": None,
            "SEQMAP_FILE": seqmap,
            "SEQ_INFO": None,
            "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
            "SKIP_SPLIT_FOL": True,
        }
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            evaluator = trackeval.Evaluator(eval_config)
            dataset = trackeval.datasets.MOTSChallenge(dataset_config)
            metrics = [
                trackeval.metrics.HOTA(),
                trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
                trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
            ]
            res, _ = evaluator.evaluate([dataset], metrics)
        return res["MOTSChallenge"]["tracker"]


def flatten(per_metric):
    """One sequence's (or COMBINED_SEQ's) results, flat, under TrackEval's field names."""
    out = {}
    for fields in per_metric.values():
        for field, value in fields.items():
            assert field not in out, f"field {field} appears in two metrics"
            values = np.atleast_1d(np.asarray(value, dtype=float))
            assert np.isfinite(values).all(), f"{field} is not finite: {value}"
            if field in INTEGER_FIELDS:
                assert (values == np.round(values)).all(), f"{field} is not integral: {value}"
                values = [int(v) for v in values]
            else:
                values = [float(v) for v in values]
            if np.ndim(value) == 0:
                out[field] = values[0]
            else:
                assert len(values) == len(ALPHAS), field
                out[field] = values
    return out


# ---------------------------------------------------------------------------
# Oracle cases
# ---------------------------------------------------------------------------

CASES = []


def case(name, description):
    """Register a case builder returning (seq_lengths, dims, gt_rows, pred_rows, check)."""

    def register(fn):
        CASES.append((name, description, fn))
        return fn

    return register


@case("perfect_match", "Exact pixel match across 4 frames and 2 pedestrian tracks.")
def _():
    h, w = 16, 16
    gt, pred = [], []
    for f in range(1, 5):
        r1 = encode_rect(h, w, 1 + f, 1, 5 + f, 5)
        r2 = encode_rect(h, w, 8, 8 + f, 12, 12 + f)
        gt += [row(f, 1, 2, h, w, r1), row(f, 2, 2, h, w, r2)]
        pred += [row(f, 10, 2, h, w, r1), row(f, 20, 2, h, w, r2)]

    def check(exp):
        c = exp["combined"]
        assert c["HOTA"] == [1.0] * 19, c["HOTA"]
        assert c["sMOTA"] == 1.0 and c["MOTA"] == 1.0 and c["IDF1"] == 1.0, c
        assert (c["CLR_TP"], c["CLR_FN"], c["CLR_FP"], c["IDSW"], c["Frag"]) == (8, 0, 0, 0, 0), c
        assert (c["IDs"], c["GT_IDs"]) == (2, 2), c

    return {"seq-a": 4}, {"seq-a": [h, w]}, {"seq-a": gt}, {"seq-a": pred}, check


@case(
    "partial_overlap_and_idsw",
    "Ragged mask intersections (2/7 and 0.6), missed frames, FP, ID switch, fragmentation, and MT/PT/ML.",
)
def _():
    h, w = 24, 24
    gt, pred = [], []
    # Track 1 (MT: 5/5 matched): IoU = 1.0 in f=1..3, IoU = 6/10 = 0.6 in f=4..5
    # Track 2 (PT + Frag: TTFFT over 5 frames): missed in f=3,4 (pred shifted away)
    # Track 3 (IDSW): tracked by 30 in f=1,2, then 31 in f=3..5; IoU = 4/14 = 2/7 in f=5 (FN+FP!)
    # Track 4 (ML: 0/3 matched): present in f=1..3, never matched
    m1_gt = encode_rect(h, w, 0, 0, 3, 3)  # 9 px
    m1_pred_hi = encode_rect(h, w, 0, 0, 3, 3)  # IoU 1.0
    # 6 overlap out of 10 union: gt [0:2, 0:4] (8 px) vs pred [0:2, 0:3] + [2:4, 0:1] (8 px) -> inter 6, union 10 -> 0.6
    m1_gt_60 = encode_rect(h, w, 0, 0, 2, 4)
    m1_pred_60 = encode_coords(h, w, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)])

    m2_gt = encode_rect(h, w, 6, 0, 9, 3)  # 9 px
    m2_pred_miss = encode_rect(h, w, 6, 4, 9, 7)  # disjoint -> FP + FN

    # Ragged 4/14 = 2/7 IoU:
    #   gt = 9 px [12:15, 0:3]
    #   pred = 4 px overlap ([12:14, 1:3]) + 5 px outside ([12:14, 3:5] + (14, 3)) = 9 px
    #   -> intersection 4, union 14, IoU = 4/14 = 2/7
    m3_gt = encode_rect(h, w, 12, 0, 15, 3)
    m3_pred_2_7 = encode_coords(h, w, [(12, 1), (12, 2), (13, 1), (13, 2), (12, 3), (12, 4), (13, 3), (13, 4), (14, 3)])

    m4_gt = encode_rect(h, w, 18, 0, 21, 3)

    for f in range(1, 6):
        # Track 1
        if f <= 3:
            gt.append(row(f, 1, 2, h, w, m1_gt))
            pred.append(row(f, 10, 2, h, w, m1_pred_hi))
        else:
            gt.append(row(f, 1, 2, h, w, m1_gt_60))
            pred.append(row(f, 10, 2, h, w, m1_pred_60))
        # Track 2: TTFFT
        gt.append(row(f, 2, 2, h, w, m2_gt))
        pred.append(row(f, 20, 2, h, w, m2_gt if f in (1, 2, 5) else m2_pred_miss))
        # Track 3: id 30 in f=1,2; id 31 in f=3,4 (matched); f=5 IoU=2/7 (below 0.5 -> FN+FP)
        gt.append(row(f, 3, 2, h, w, m3_gt))
        tid3 = 30 if f <= 2 else 31
        pred.append(row(f, tid3, 2, h, w, m3_gt if f <= 4 else m3_pred_2_7))
        # Track 4: f=1..3, no pred
        if f <= 3:
            gt.append(row(f, 4, 2, h, w, m4_gt))

    def check(exp):
        c = exp["combined"]
        assert c["IDSW"] >= 1 and c["Frag"] >= 1, c
        assert c["CLR_FN"] >= 1 and c["CLR_FP"] >= 1, c
        assert c["MT"] == 1 and c["PT"] == 2 and c["ML"] == 1, (c["MT"], c["PT"], c["ML"])
        assert max(c["HOTA"]) - min(c["HOTA"]) > 0.1, c["HOTA"]
        # Verify 2/7 = 0.2857... lands between alpha 0.25 (TP) and alpha 0.30 (FN/FP)
        assert abs(ALPHAS[4] - 0.25) < 1e-12 and abs(ALPHAS[5] - 0.30) < 1e-12
        assert c["HOTA_TP"][4] == c["HOTA_TP"][5] + 1, (c["HOTA_TP"][4], c["HOTA_TP"][5])

    return {"seq-a": 5}, {"seq-a": [h, w]}, {"seq-a": gt}, {"seq-a": pred}, check


@case(
    "ignore_region_boundary",
    (
        "Merged overlapping class-10 ignore masks, IoA == 0.5 kept as FP, IoA == 2/3 removed, "
        "matched pred touching ignore kept, and empty ignore frame."
    ),
)
def _():
    h, w = 12, 12
    # Frame 1: two overlapping class-10 ignore regions merged -> [0:6, 0:6]
    # (ignore rows carry id=-1 and shared id=10000).
    ign1 = encode_rect(h, w, 0, 0, 4, 6)
    ign2 = encode_rect(h, w, 2, 0, 6, 6)
    # Disjoint GT and preds in frame 1:
    #   gt 1:     [6:10, 0:4] (disjoint from ignore [0:6, 0:6])
    #   pred 1:   [3:10, 0:4] (IoU with gt 1 = 16/28 = 4/7 match; touches ignore with IoA = 12/28)
    #   pred 101: [0:2,  4:8] (4 px in ignore, 4 px outside -> exact IoA = 0.5, kept as FP)
    #   pred 102: [3:6,  4:7] (6 px in ignore, 3 px outside -> IoA = 6/9 = 2/3 > 0.5 + eps, removed)
    # Frame 2: no ignore rows (0x0 ignore mask), unmatched pred 103 [0:2, 0:2] kept as FP.
    gt = [row(1, -1, 10, h, w, ign1), row(1, 10000, 10, h, w, ign2), row(1, 1, 2, h, w, encode_rect(h, w, 6, 0, 10, 4))]
    pred = [
        row(1, 1, 2, h, w, encode_rect(h, w, 3, 0, 10, 4)),
        row(1, 101, 2, h, w, encode_rect(h, w, 0, 4, 2, 8)),
        row(1, 102, 2, h, w, encode_rect(h, w, 3, 4, 6, 7)),
        row(2, 103, 2, h, w, encode_rect(h, w, 0, 0, 2, 2)),
    ]

    def check(exp):
        c = exp["combined"]
        # pred 102 (IoA == 2/3) removed; pred 1 (TP), pred 101 (IoA == 0.5, FP), pred 103 (empty ignore, FP) kept.
        assert (c["Dets"], c["CLR_TP"], c["CLR_FP"], c["CLR_FN"]) == (3, 1, 2, 0), c
        assert c["IDs"] == 3, c["IDs"]

    return {"seq-a": 2}, {"seq-a": [h, w]}, {"seq-a": gt}, {"seq-a": pred}, check


@case(
    "ignore_suppresses_entire_track_id",
    "A tracker ID whose only detections have IoA > 0.5 against class-10 ignore is excluded from Count.IDs.",
)
def _():
    h, w = 10, 10
    gt = [
        row(1, -1, 10, h, w, encode_rect(h, w, 0, 0, 6, 6)),
        row(1, 1, 2, h, w, encode_rect(h, w, 6, 6, 10, 10)),
        row(2, 1, 2, h, w, encode_rect(h, w, 6, 6, 10, 10)),
    ]
    pred = [
        row(1, 10, 2, h, w, encode_rect(h, w, 6, 6, 10, 10)),
        row(1, 20, 2, h, w, encode_rect(h, w, 0, 0, 4, 4)),  # IoA = 1.0 -> suppressed
        row(2, 10, 2, h, w, encode_rect(h, w, 6, 6, 10, 10)),
    ]

    def check(exp):
        c = exp["combined"]
        assert c["Dets"] == 2 and c["IDs"] == 1 and c["CLR_TP"] == 2 and c["CLR_FP"] == 0, c

    return {"seq-a": 2}, {"seq-a": [h, w]}, {"seq-a": gt}, {"seq-a": pred}, check


@case(
    "multi_class_raw_checks_and_filter",
    (
        "GT and pred contain class 1 (car) and class 2 (pedestrian); "
        "MOTSChallenge runs raw checks on both then evaluates class 2 only."
    ),
)
def _():
    h, w = 16, 16
    gt, pred = [], []
    for f in range(1, 4):
        # Class 1 (car): 2 GT cars and 2 pred cars per frame (with a swap in f=3)
        gt.append(row(f, 1, 1, h, w, encode_rect(h, w, 0, 0, 4, 4)))
        gt.append(row(f, 2, 1, h, w, encode_rect(h, w, 0, 6, 4, 10)))
        pred.append(row(f, 101 if f < 3 else 102, 1, h, w, encode_rect(h, w, 0, 0, 4, 4)))
        pred.append(row(f, 102 if f < 3 else 101, 1, h, w, encode_rect(h, w, 0, 6, 4, 10)))
        # Class 2 (pedestrian): 1 GT ped and 1 pred ped (plus an FP in frame 2)
        gt.append(row(f, 3, 2, h, w, encode_rect(h, w, 8, 0, 12, 4)))
        pred.append(row(f, 201, 2, h, w, encode_rect(h, w, 8, 0, 12, 4)))
        if f == 2:
            pred.append(row(f, 202, 2, h, w, encode_rect(h, w, 8, 8, 12, 12)))
        # Class 10 (ignore) in frame 1
        if f == 1:
            gt.append(row(f, -1, 10, h, w, encode_rect(h, w, 12, 12, 16, 16)))

    def check(exp):
        c = exp["combined"]
        # Only class 2 (pedestrian) is scored: 3 GT dets, 4 pred dets, 1 FP, 0 IDSW
        assert (c["GT_Dets"], c["Dets"], c["CLR_TP"], c["CLR_FP"], c["IDSW"]) == (3, 4, 3, 1, 0), c

    return {"seq-a": 3}, {"seq-a": [h, w]}, {"seq-a": gt}, {"seq-a": pred}, check


@case(
    "non_empty_raw_empty_after_class_filter",
    "Non-empty raw class 1 (car) and class 10 (ignore) rows that become empty after filtering to class 2 (pedestrian).",
)
def _():
    h, w = 10, 10
    r_car = encode_rect(h, w, 0, 0, 4, 4)
    r_ped = encode_rect(h, w, 5, 5, 9, 9)
    r_ign = encode_rect(h, w, 0, 5, 4, 9)

    seq_lengths = {"seq-car-only": 2, "seq-ped-gt-car-pred": 2, "seq-car-gt-ped-pred": 2}
    dims = {s: [h, w] for s in seq_lengths}
    gt_rows = {
        "seq-car-only": [row(1, 1, 1, h, w, r_car), row(1, -1, 10, h, w, r_ign)],
        "seq-ped-gt-car-pred": [row(1, 1, 2, h, w, r_ped), row(2, 1, 2, h, w, r_ped)],
        "seq-car-gt-ped-pred": [row(1, 1, 1, h, w, r_car)],
    }
    pred_rows = {
        "seq-car-only": [row(1, 10, 1, h, w, r_car)],
        "seq-ped-gt-car-pred": [row(1, 10, 1, h, w, r_car)],
        "seq-car-gt-ped-pred": [row(1, 10, 2, h, w, r_ped), row(2, 10, 2, h, w, r_ped)],
    }

    def check(exp):
        s = exp["sequences"]
        a = s["seq-car-only"]
        assert a["Dets"] == 0 and a["GT_Dets"] == 0 and a["CLR_Frames"] == 0 and a["MLR"] == 1.0, a
        assert a["LocA"] == [1.0] * 19 and a["LocA(0)"] == 1.0, a
        b = s["seq-ped-gt-car-pred"]
        assert b["Dets"] == 0 and b["GT_Dets"] == 2 and b["CLR_FN"] == 2 and b["CLR_Frames"] == 0, b
        assert b["LocA"] == [1.0] * 19, b
        c_seq = s["seq-car-gt-ped-pred"]
        assert c_seq["GT_Dets"] == 0 and c_seq["Dets"] == 2 and c_seq["CLR_FP"] == 2 and c_seq["CLR_Frames"] == 0, c_seq
        assert c_seq["LocA"] == [1.0] * 19, c_seq

    return seq_lengths, dims, gt_rows, pred_rows, check


@case(
    "empty_and_zero_det_sequences",
    "One sequence with empty predictions, one with no rows on either side, and one normal sequence.",
)
def _():
    h, w = 10, 10
    r1 = encode_rect(h, w, 1, 1, 5, 5)
    seq_lengths = {"seq-empty-both": 3, "seq-empty-pred": 4, "seq-normal": 3}
    dims = {s: [h, w] for s in seq_lengths}
    gt_rows = {
        "seq-empty-both": [],
        "seq-empty-pred": [row(1, 1, 2, h, w, r1), row(3, 1, 2, h, w, r1)],
        "seq-normal": [row(f, 1, 2, h, w, r1) for f in range(1, 4)],
    }
    pred_rows = {
        "seq-empty-both": [],
        "seq-empty-pred": [],
        "seq-normal": [
            row(1, 5, 2, h, w, r1),
            row(2, 5, 2, h, w, r1),
            row(3, 9, 2, h, w, encode_rect(h, w, 6, 6, 9, 9)),
        ],
    }

    def check(exp):
        s = exp["sequences"]
        assert s["seq-empty-both"]["Dets"] == 0 and s["seq-empty-both"]["GT_Dets"] == 0
        assert s["seq-empty-both"]["CLR_Frames"] == 0 and s["seq-empty-both"]["Frames"] == 3
        assert s["seq-empty-pred"]["Dets"] == 0 and s["seq-empty-pred"]["CLR_FN"] == 2
        assert s["seq-empty-pred"]["CLR_Frames"] == 0 and s["seq-empty-pred"]["Frames"] == 4
        assert s["seq-normal"]["CLR_Frames"] == 3 and s["seq-normal"]["Frames"] == 3
        assert exp["combined"]["CLR_Frames"] == 3 and exp["combined"]["CLR_FN"] == 3, exp["combined"]

    return seq_lengths, dims, gt_rows, pred_rows, check


@case(
    "multi_sequence_combined",
    "Three sequences of different lengths and densities exercising COMBINED_SEQ weighted aggregation.",
)
def _():
    dims = {"seq-a": [16, 16], "seq-b": [12, 12], "seq-c": [10, 10]}
    seq_lengths = {"seq-a": 6, "seq-b": 4, "seq-c": 3}

    gt_a, pred_a = [], []
    for f in range(1, 7):
        gt_a.append(row(f, 1, 2, 16, 16, encode_rect(16, 16, 0, 0, 4, 4)))
        gt_a.append(row(f, 2, 2, 16, 16, encode_rect(16, 16, 8, 8, 12, 12)))
        pred_a.append(row(f, 11, 2, 16, 16, encode_rect(16, 16, 0, 0, 4, 3 + (f % 2))))
        pred_a.append(row(f, 12 if f <= 3 else 19, 2, 16, 16, encode_rect(16, 16, 8, 8, 12, 12)))

    gt_b, pred_b = [], []
    for f in range(1, 5):
        gt_b.append(row(f, 1, 2, 12, 12, encode_rect(12, 12, 1, 1, 5, 5)))
        # Alternating IDs and loose overlap (3/5 = 0.6)
        pred_b.append(row(f, 20 + (f % 2), 2, 12, 12, encode_rect(12, 12, 1, 2, 5, 6)))

    gt_c = [row(f, 1, 2, 10, 10, encode_rect(10, 10, 0, 0, 4, 4)) for f in (1, 3)]
    pred_c = [
        row(1, 30, 2, 10, 10, encode_rect(10, 10, 0, 0, 4, 3)),
        row(2, 31, 2, 10, 10, encode_rect(10, 10, 5, 5, 9, 9)),
        row(3, 30, 2, 10, 10, encode_rect(10, 10, 0, 0, 4, 4)),
    ]

    def check(exp):
        c, s = exp["combined"], exp["sequences"]
        assert "Frames" not in c
        for name, length in seq_lengths.items():
            assert s[name]["Frames"] == length
        plain = float(np.mean([s[n]["AssA"][9] for n in s]))
        assert abs(c["AssA"][9] - plain) > 1e-3, (c["AssA"][9], plain)

    return (
        seq_lengths,
        dims,
        {"seq-a": gt_a, "seq-b": gt_b, "seq-c": gt_c},
        {"seq-a": pred_a, "seq-b": pred_b, "seq-c": pred_c},
        check,
    )


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

ERROR_CASES = []


def error_case(name, seq_lengths, dims, gt_rows, pred_rows):
    ERROR_CASES.append((name, seq_lengths, dims, gt_rows, pred_rows))


def _build_errors():
    h, w = 10, 10
    r_a = encode_rect(h, w, 0, 0, 4, 4)
    r_b = encode_rect(h, w, 2, 2, 6, 6)  # overlaps r_a
    r_c = encode_rect(h, w, 6, 6, 10, 10)  # disjoint from r_a and r_b
    ok_gt = [row(1, 1, 2, h, w, r_a), row(2, 1, 2, h, w, r_a)]
    ok_pred = [row(1, 1, 2, h, w, r_a), row(2, 1, 2, h, w, r_a)]

    error_case(
        "gt_overlapping_masks",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": [row(1, 1, 2, h, w, r_a), row(1, 2, 2, h, w, r_b)]},
        {"seq1": ok_pred},
    )
    error_case(
        "gt_overlapping_masks_cross_class",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": [row(1, 1, 1, h, w, r_a), row(1, 2, 2, h, w, r_b)]},
        {"seq1": ok_pred},
    )
    error_case(
        "gt_overlapping_ignore_region",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": [row(1, 1, 2, h, w, r_a), row(1, -1, 10, h, w, r_b)]},
        {"seq1": ok_pred},
    )
    error_case(
        "pred_overlapping_masks",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": ok_gt},
        {"seq1": [row(1, 1, 2, h, w, r_a), row(1, 2, 2, h, w, r_b)]},
    )
    error_case(
        "duplicate_gt_id_cross_class",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": [row(1, 1, 1, h, w, r_a), row(1, 1, 2, h, w, r_c)]},
        {"seq1": ok_pred},
    )
    error_case(
        "duplicate_pred_id_same_frame",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": ok_gt},
        {"seq1": [row(1, 5, 2, h, w, r_a), row(1, 5, 2, h, w, r_c)]},
    )
    error_case(
        "frame_zero",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": ok_gt},
        {"seq1": [row(0, 1, 2, h, w, r_a), row(1, 1, 2, h, w, r_a)]},
    )
    error_case(
        "frame_exceeds_seq_length",
        {"seq1": 2},
        {"seq1": [h, w]},
        {"seq1": [*ok_gt, row(3, 1, 2, h, w, r_a)]},
        {"seq1": ok_pred},
    )


def run_error_case(seq_lengths, gt_rows, pred_rows):
    try:
        run_trackeval_mots(seq_lengths, gt_rows, pred_rows)
    except Exception as e:  # noqa: BLE001 - recording TrackEval's exception is the point
        return f"{type(e).__name__}: {e}"
    raise AssertionError("TrackEval accepted a MOTS input expected to fail")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _dump(obj, depth=0):
    """JSON with compact leaf lists/dicts so diffs stay readable and deterministic."""
    pad, inner = " " * depth, " " * (depth + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(k)}: {_dump(v, depth + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list) and any(isinstance(v, (dict, list)) for v in obj):
        return "[\n" + ",\n".join(inner + _dump(v, depth + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def main():
    _check_trackeval_commit()
    cases = {}
    for name, description, build in CASES:
        assert name not in cases, name
        seq_lengths, dims, gt_rows, pred_rows, check = build()
        assert sorted(seq_lengths) == sorted(dims) == sorted(gt_rows) == sorted(pred_rows), name
        res = run_trackeval_mots(seq_lengths, gt_rows, pred_rows)
        exp = {
            "sequences": {s: flatten(res[s]["pedestrian"]) for s in sorted(seq_lengths)},
            "combined": flatten(res["COMBINED_SEQ"]["pedestrian"]),
        }
        check(exp)
        cases[name] = {
            "description": description,
            "seq_lengths": {s: seq_lengths[s] for s in sorted(seq_lengths)},
            "dims": {s: dims[s] for s in sorted(dims)},
            "gt_rows": {s: gt_rows[s] for s in sorted(gt_rows)},
            "pred_rows": {s: pred_rows[s] for s in sorted(pred_rows)},
            "sequences": exp["sequences"],
            "combined": exp["combined"],
        }
        c = exp["combined"]
        n_gt = sum(len(v) for v in gt_rows.values())
        n_pred = sum(len(v) for v in pred_rows.values())
        print(
            f"{name:38s} rows {n_gt:3d}/{n_pred:3d}  "
            f"HOTA {np.mean(c['HOTA']):.4f}  sMOTA {c['sMOTA']:+.4f}  MOTA {c['MOTA']:+.4f}  "
            f"IDF1 {c['IDF1']:.4f}  IDSW {c['IDSW']:2d}  Dets {c['Dets']:2d}"
        )

    _build_errors()
    errors = []
    for name, seq_lengths, dims, gt_rows, pred_rows in ERROR_CASES:
        err = run_error_case(seq_lengths, gt_rows, pred_rows)
        errors.append(
            {
                "name": name,
                "gt_rows": gt_rows,
                "pred_rows": pred_rows,
                "seq_lengths": seq_lengths,
                "dims": dims,
                "trackeval_error": err,
            }
        )
        print(f"error {name:36s} {err[:80]}")

    payload = {
        "trackeval_commit": TRACKEVAL_COMMIT,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pycocotools_version": distribution("pycocotools").version,
        "benchmark": "MOTS",
        "alphas": ALPHAS,
        "eps": EPS,
        "cases": cases,
        "error_cases": errors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(_dump(payload) + "\n")
    print(f"wrote {len(cases)} cases and {len(errors)} error cases to {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
