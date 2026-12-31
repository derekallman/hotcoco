"""gen_ytvis_fixtures.py — freeze TrackEval's YouTubeVIS and TrackMAP scores as a test oracle.

Builds synthetic YouTube-VIS (`segm` and `bbox`) tracking datasets, runs:
- TrackEval's real `Evaluator` + `YouTubeVIS` + `HOTA`/`CLEAR`/`Identity`/`Count`/
  `TrackMAP(USE_TIME_RANGES=False, MAX_DETECTIONS=0|1|10)` for `segm`
- TrackEval's `_BaseDataset._calculate_box_ious` + `HOTA`/`CLEAR`/`Identity`/
  `Count`/`TrackMAP(iou_type='bbox', USE_TIME_RANGES=False, MAX_DETECTIONS=0|1|10)`
  for `bbox` (since TrackEval's `YouTubeVIS` class hardcodes `iou_type='mask'`)

and freezes inputs and outputs to `tests/fixtures/ytvis_expected.json`.

    just gen-ytvis-fixtures

That recipe runs this script with `.venv-trackeval/bin/python` (TrackEval
pinned to the commit below, numpy 1.23.5, scipy 1.15.3, pycocotools 2.0.11).
The script refuses to run against any other TrackEval commit.

See `plans/YTVIS-ORACLE-NOTES.md` for why TrackEval `YouTubeVIS` GT uses
uncompressed RLEs (TrackEval's `frPyObjects` call fails on compressed RLE
strings and polygon lists) and why oracle cases keep at most one overlapping
DT on prediction track 0 (`global_tid_counter = 0` double-match bug).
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
    # TrackEval prints a notice about BURST's missing optional `tabulate` on import.
    import trackeval
from trackeval.datasets._base_dataset import _BaseDataset
from trackeval.metrics import CLEAR, HOTA, Count, Identity, TrackMAP

TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ytvis_expected.json"
EPS = float(np.finfo(float).eps)


def _check_trackeval_commit():
    """Refuse to freeze numbers from a TrackEval other than the pinned commit."""
    direct = distribution("trackeval").read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    if commit != TRACKEVAL_COMMIT:
        sys.exit(f"TrackEval commit is {commit!r}, expected {TRACKEVAL_COMMIT}; run `just setup-trackeval`")


# ---------------------------------------------------------------------------
# Mask / box helpers
# ---------------------------------------------------------------------------


def binary_rect(h: int, w: int, y0: int, x0: int, y1: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    m[y0:y1, x0:x1] = 1
    return m


def binary_coords(h: int, w: int, coords: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    for y, x in coords:
        m[y, x] = 1
    return m


def encode_uncompressed_rle(binary: np.ndarray) -> dict:
    """Encode a 2D 0/1 uint8 array as COCO uncompressed RLE (column-major)."""
    h, w = binary.shape
    flat = np.asfortranarray(binary).ravel(order="F")
    counts: list[int] = []
    cur = 0
    run = 0
    for v in flat:
        if int(v) == cur:
            run += 1
        else:
            counts.append(run)
            cur = int(v)
            run = 1
    counts.append(run)
    return {"size": [int(h), int(w)], "counts": counts}


def encode_compressed_rle(binary: np.ndarray) -> dict:
    """Encode a 2D 0/1 uint8 array as COCO compressed LEB128 RLE dict."""
    rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("utf-8")}


def rle_to_pycoco(seg: dict) -> dict:
    return {"size": seg["size"], "counts": seg["counts"].encode("utf-8")}


def box_from_binary(binary: np.ndarray) -> list[float]:
    rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    return [float(v) for v in mask_utils.toBbox(rle).tolist()]


def make_base_metrics(max_detections: int = 0):
    return [
        HOTA(),
        CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        TrackMAP({"USE_TIME_RANGES": False, "MAX_DETECTIONS": max_detections, "PRINT_CONFIG": False}),
    ]


with contextlib.redirect_stdout(io.StringIO()):
    _PROBE_METRICS = [*make_base_metrics(0), Count()]
ALPHAS = [float(a) for a in _PROBE_METRICS[0].array_labels]
TRACKMAP_IOU_THRESHOLDS = [float(t) for t in _PROBE_METRICS[3].array_labels]
INTEGER_FIELDS = {"Frames"}
for _m in _PROBE_METRICS:
    INTEGER_FIELDS |= set(_m.integer_fields) | set(_m.integer_array_fields)


def flatten(
    per_metric: dict, *, ar1_res: dict | None = None, ar10_res: dict | None = None, include_trackmap: bool
) -> dict:
    """Flatten one TrackEval result dict into scalars, HOTA curves, and TrackMAP summaries."""
    out = {}
    for metric_name, fields in per_metric.items():
        if metric_name == "TrackMAP" and not include_trackmap:
            continue
        for field, value in fields.items():
            if metric_name == "TrackMAP":
                if field in ("precision", "recall"):
                    continue
                values = [float(v) for v in np.atleast_1d(np.asarray(value, dtype=float))]
                assert len(values) == len(TRACKMAP_IOU_THRESHOLDS), (field, len(values))
                assert np.isfinite(values).all(), (field, values)
                out[field] = values
                continue
            assert field not in out, f"duplicate field {field}"
            values = np.atleast_1d(np.asarray(value, dtype=float))
            assert np.isfinite(values).all(), f"{field} is not finite: {value}"
            if np.ndim(value) == 0:
                if field in INTEGER_FIELDS:
                    assert (values == np.round(values)).all(), f"{field} is not integral: {value}"
                    out[field] = int(values[0])
                else:
                    out[field] = float(values[0])
            else:
                assert len(values) == len(ALPHAS), (field, len(values))
                if field in INTEGER_FIELDS:
                    assert (values == np.round(values)).all(), f"{field} is not integral: {value}"
                    out[field] = [int(v) for v in values]
                else:
                    out[field] = [float(v) for v in values]

    if include_trackmap and "AP_all" in out:
        ap_all = out["AP_all"]
        out["TrackAP"] = float(np.mean(ap_all))
        out["TrackAP50"] = float(ap_all[0])
        out["TrackAP75"] = float(ap_all[5])
        out["TrackAPs"] = float(np.mean(out["AP_area_s"]))
        out["TrackAPm"] = float(np.mean(out["AP_area_m"]))
        out["TrackAPl"] = float(np.mean(out["AP_area_l"]))
        if ar1_res is not None:
            ar1 = [float(v) for v in np.atleast_1d(np.asarray(ar1_res["AR_all"], dtype=float))]
            out["TrackAR1"] = float(np.mean(ar1))
        if ar10_res is not None:
            ar10 = [float(v) for v in np.atleast_1d(np.asarray(ar10_res["AR_all"], dtype=float))]
            out["TrackAR10"] = float(np.mean(ar10))
    return out


# ---------------------------------------------------------------------------
# TrackEval YouTubeVIS runner (segm)
# ---------------------------------------------------------------------------


def _eval_trackeval_ytvis(gt_json: dict, pred_json: list[dict], metrics_factory):
    with tempfile.TemporaryDirectory() as tmp:
        gt_dir = os.path.join(tmp, "gt", "youtube_vis_train")
        trk_dir = os.path.join(tmp, "trackers", "youtube_vis_train", "tracker", "data")
        os.makedirs(gt_dir)
        os.makedirs(trk_dir)
        with open(os.path.join(gt_dir, "gt.json"), "w") as f:
            json.dump(gt_json, f)
        with open(os.path.join(trk_dir, "pred.json"), "w") as f:
            json.dump(pred_json, f)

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
            "GT_FOLDER": os.path.join(tmp, "gt") + "/",
            "TRACKERS_FOLDER": os.path.join(tmp, "trackers") + "/",
            "OUTPUT_FOLDER": os.path.join(tmp, "output"),
            "TRACKERS_TO_EVAL": ["tracker"],
            "CLASSES_TO_EVAL": None,
            "SPLIT_TO_EVAL": "train",
            "PRINT_CONFIG": False,
        }
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            evaluator = trackeval.Evaluator(eval_config)
            dataset = trackeval.datasets.YouTubeVIS(dataset_config)
            res, _ = evaluator.evaluate([dataset], metrics_factory())
        return res["YouTubeVIS"]["tracker"], list(dataset.class_list), list(dataset.seq_list)


def run_trackeval_ytvis(gt_json: dict, pred_json: list[dict]):
    """Run TrackEval's real YouTubeVIS dataset + Evaluator for AP (maxDet=0) and AR@1 / AR@10."""
    res, class_list, seq_list = _eval_trackeval_ytvis(gt_json, pred_json, lambda: make_base_metrics(0))
    res_ar1, _, _ = _eval_trackeval_ytvis(
        gt_json, pred_json, lambda: [TrackMAP({"USE_TIME_RANGES": False, "MAX_DETECTIONS": 1, "PRINT_CONFIG": False})]
    )
    res_ar10, _, _ = _eval_trackeval_ytvis(
        gt_json, pred_json, lambda: [TrackMAP({"USE_TIME_RANGES": False, "MAX_DETECTIONS": 10, "PRINT_CONFIG": False})]
    )
    return res, res_ar1, res_ar10, class_list, seq_list


# ---------------------------------------------------------------------------
# Box YouTubeVIS oracle (TrackEval _calculate_box_ious + TrackEval metrics)
# ---------------------------------------------------------------------------


def run_ytvis_box_oracle(gt_json: dict, pred_json: list[dict]):
    """Evaluate box-mode YouTube-VIS using TrackEval's own metric classes and box IoU.

    TrackEval's `YouTubeVIS` dataset class hardcodes `iou_type='mask'`. This
    mirrors `YouTubeVIS` preprocessing with `bboxes` (`xywh`) and delegates
    every similarity and metric calculation to TrackEval's
    `_BaseDataset._calculate_box_ious`, `HOTA`, `CLEAR`, `Identity`, `Count`,
    and `TrackMAP(iou_type='bbox', USE_TIME_RANGES=False)`.
    """
    class_list = [c["name"] for c in gt_json["categories"]]
    cls_id_by_name = {c["name"]: c["id"] for c in gt_json["categories"]}

    seq_name_by_id = {}
    seq_lengths = {}
    for vid in gt_json["videos"]:
        sname = vid.get("name") or (vid["file_names"][0].split("/")[0] if vid.get("file_names") else str(vid["id"]))
        seq_name_by_id[vid["id"]] = sname
        seq_lengths[vid["id"]] = len(vid["file_names"]) if vid.get("file_names") else int(vid["length"])
    seq_id_by_name = {v: k for k, v in seq_name_by_id.items()}
    seq_list = [seq_name_by_id[vid["id"]] for vid in gt_json["videos"]]

    # Assign 1-based global prediction track IDs in file order
    pred_with_ids = []
    for idx, p in enumerate(pred_json, start=1):
        boxes = p["bboxes"]
        areas = [b[2] * b[3] for b in boxes if b is not None]
        area = float(np.mean([a for a in areas if a])) if any(areas) else 0.0
        pred_with_ids.append({**p, "id": idx, "area": area})

    gt_prepared = []
    for g in gt_json["annotations"]:
        if "areas" in g:
            pos = [float(a) for a in g["areas"] if a]
            area = float(np.mean(pos)) if pos else 0.0
        else:
            pos = [float(b[2] * b[3]) for b in g["bboxes"] if b is not None]
            area = float(np.mean([a for a in pos if a])) if any(pos) else 0.0
        gt_prepared.append({**g, "iscrowd": int(g.get("iscrowd", 0)), "area": area})

    metrics_base = [*make_base_metrics(0), Count()]
    metric_names = [m.get_name() for m in metrics_base]
    tm_ar1 = TrackMAP({"USE_TIME_RANGES": False, "MAX_DETECTIONS": 1, "PRINT_CONFIG": False})
    tm_ar10 = TrackMAP({"USE_TIME_RANGES": False, "MAX_DETECTIONS": 10, "PRINT_CONFIG": False})

    res: dict = {}
    res_ar1: dict = {}
    res_ar10: dict = {}
    for seq_name in sorted(seq_list):
        vid = seq_id_by_name[seq_name]
        n_t = seq_lengths[vid]
        gt_tracks_seq = [g for g in gt_prepared if g["video_id"] == vid]
        dt_tracks_seq = [d for d in pred_with_ids if d["video_id"] == vid]

        gt_dets_t = []
        gt_ids_t = []
        gt_cls_t = []
        dt_dets_t = []
        dt_ids_t = []
        dt_cls_t = []
        dt_conf_t = []
        sims_t = []
        for t in range(n_t):
            g_active = [tr for tr in gt_tracks_seq if tr["bboxes"][t] is not None]
            d_active = [tr for tr in dt_tracks_seq if tr["bboxes"][t] is not None]
            g_boxes = np.array([tr["bboxes"][t] for tr in g_active], dtype=float).reshape(-1, 4)
            d_boxes = np.array([tr["bboxes"][t] for tr in d_active], dtype=float).reshape(-1, 4)
            gt_dets_t.append(g_boxes)
            gt_ids_t.append(np.array([tr["id"] for tr in g_active], dtype=int))
            gt_cls_t.append(np.array([tr["category_id"] for tr in g_active], dtype=int))
            dt_dets_t.append(d_boxes)
            dt_ids_t.append(np.array([tr["id"] for tr in d_active], dtype=int))
            dt_cls_t.append(np.array([tr["category_id"] for tr in d_active], dtype=int))
            dt_conf_t.append(np.array([tr["score"] for tr in d_active], dtype=float))
            if len(g_boxes) > 0 and len(d_boxes) > 0:
                sims_t.append(_BaseDataset._calculate_box_ious(g_boxes, d_boxes, box_format="xywh", do_ioa=False))
            else:
                sims_t.append(np.empty((len(g_boxes), len(d_boxes)), dtype=float))

        res[seq_name] = {}
        res_ar1[seq_name] = {}
        res_ar10[seq_name] = {}
        for cls_name in class_list:
            cid = cls_id_by_name[cls_name]
            p_gt_ids, p_dt_ids, p_sims = [None] * n_t, [None] * n_t, [None] * n_t
            p_gt_dets, p_dt_dets = [None] * n_t, [None] * n_t
            u_gt, u_dt = [], []
            n_gt_d = n_dt_d = 0
            for t in range(n_t):
                gm = gt_cls_t[t] == cid
                dm = dt_cls_t[t] == cid
                p_gt_ids[t] = gt_ids_t[t][gm]
                p_dt_ids[t] = dt_ids_t[t][dm]
                p_gt_dets[t] = gt_dets_t[t][gm]
                p_dt_dets[t] = dt_dets_t[t][dm]
                p_sims[t] = sims_t[t][gm, :][:, dm]
                u_gt += list(np.unique(p_gt_ids[t]))
                u_dt += list(np.unique(p_dt_ids[t]))
                n_gt_d += len(p_gt_ids[t])
                n_dt_d += len(p_dt_ids[t])

            if u_gt:
                uniq = np.unique(u_gt)
                mp = np.full(int(uniq.max()) + 1, -1, dtype=int)
                mp[uniq] = np.arange(len(uniq))
                p_gt_ids = [mp[arr] if len(arr) else arr for arr in p_gt_ids]
                u_gt = uniq.tolist()
            if u_dt:
                uniq = np.unique(u_dt)
                mp = np.full(int(uniq.max()) + 1, -1, dtype=int)
                mp[uniq] = np.arange(len(uniq))
                p_dt_ids = [mp[arr] if len(arr) else arr for arr in p_dt_ids]
                u_dt = uniq.tolist()

            c_gt_tr = [tr for tr in gt_tracks_seq if tr["category_id"] == cid]
            c_dt_tr = [tr for tr in dt_tracks_seq if tr["category_id"] == cid]
            dt_scores = np.array([tr["score"] for tr in c_dt_tr], dtype=float)
            order = np.argsort(-dt_scores, kind="mergesort") if c_dt_tr else []

            data = {
                "gt_ids": p_gt_ids,
                "tracker_ids": p_dt_ids,
                "gt_dets": p_gt_dets,
                "tracker_dets": p_dt_dets,
                "similarity_scores": p_sims,
                "num_tracker_dets": n_dt_d,
                "num_gt_dets": n_gt_d,
                "num_tracker_ids": len(u_dt),
                "num_gt_ids": len(u_gt),
                "num_timesteps": n_t,
                "seq": seq_name,
                "gt_tracks": [
                    {i: tr["bboxes"][i] for i in range(n_t) if tr["bboxes"][i] is not None} for tr in c_gt_tr
                ],
                "gt_track_ids": [tr["id"] for tr in c_gt_tr],
                "gt_track_areas": [tr["area"] for tr in c_gt_tr],
                "gt_track_iscrowd": [tr["iscrowd"] for tr in c_gt_tr],
                "dt_tracks": [
                    {i: c_dt_tr[k]["bboxes"][i] for i in range(n_t) if c_dt_tr[k]["bboxes"][i] is not None}
                    for k in order
                ],
                "dt_track_ids": [c_dt_tr[k]["id"] for k in order],
                "dt_track_areas": [c_dt_tr[k]["area"] for k in order],
                "dt_track_scores": [float(dt_scores[k]) for k in order],
                "iou_type": "bbox",
                "boxformat": "xywh",
            }
            res[seq_name][cls_name] = {m_name: m.eval_sequence(data) for m, m_name in zip(metrics_base, metric_names)}
            res_ar1[seq_name][cls_name] = {"TrackMAP": res[seq_name][cls_name]["TrackMAP"]}
            res_ar10[seq_name][cls_name] = {"TrackMAP": res[seq_name][cls_name]["TrackMAP"]}

    for store, tm_obj in ((res, None), (res_ar1, tm_ar1), (res_ar10, tm_ar10)):
        store["COMBINED_SEQ"] = {}
        for cls_name in class_list:
            store["COMBINED_SEQ"][cls_name] = {}
            if tm_obj is None:
                for m, m_name in zip(metrics_base, metric_names):
                    seq_r = {s: store[s][cls_name][m_name] for s in sorted(seq_list)}
                    store["COMBINED_SEQ"][cls_name][m_name] = m.combine_sequences(seq_r)
            else:
                seq_r = {s: store[s][cls_name]["TrackMAP"] for s in sorted(seq_list)}
                store["COMBINED_SEQ"][cls_name]["TrackMAP"] = tm_obj.combine_sequences(seq_r)
        store["COMBINED_SEQ"]["cls_comb_cls_av"] = {}
        store["COMBINED_SEQ"]["cls_comb_det_av"] = {}
        if tm_obj is None:
            for m, m_name in zip(metrics_base, metric_names):
                cls_r = {c: store["COMBINED_SEQ"][c][m_name] for c in class_list}
                store["COMBINED_SEQ"]["cls_comb_cls_av"][m_name] = m.combine_classes_class_averaged(cls_r)
                store["COMBINED_SEQ"]["cls_comb_det_av"][m_name] = m.combine_classes_det_averaged(cls_r)
        else:
            cls_r = {c: store["COMBINED_SEQ"][c]["TrackMAP"] for c in class_list}
            store["COMBINED_SEQ"]["cls_comb_cls_av"]["TrackMAP"] = tm_obj.combine_classes_class_averaged(cls_r)
            store["COMBINED_SEQ"]["cls_comb_det_av"]["TrackMAP"] = tm_obj.combine_classes_det_averaged(cls_r)

    return res, res_ar1, res_ar10, class_list, seq_list


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

CASES = []


def case(name, description, geometry="mask"):
    def register(fn):
        CASES.append((name, description, geometry, fn))
        return fn

    return register


def _gt_segm_ann(ann_id: int, vid_id: int, cid: int, h: int, w: int, masks: list[np.ndarray | None], iscrowd: int = 0):
    segs = [encode_uncompressed_rle(m) if m is not None else None for m in masks]
    areas = [int(m.sum()) if m is not None else None for m in masks]
    bboxes = [box_from_binary(m) if m is not None else None for m in masks]
    return {
        "id": ann_id,
        "video_id": vid_id,
        "category_id": cid,
        "iscrowd": iscrowd,
        "height": h,
        "width": w,
        "segmentations": segs,
        "areas": areas,
        "bboxes": bboxes,
    }


def _dt_segm_ann(vid_id: int, cid: int, score: float, masks: list[np.ndarray | None]):
    segs = [encode_compressed_rle(m) if m is not None else None for m in masks]
    return {"video_id": vid_id, "category_id": cid, "score": float(score), "segmentations": segs}


@case(
    "segm_multi_video_multi_class",
    (
        "2 videos, 2 classes, L-shaped masks separating mask IoU from bbox IoU, "
        "partial 3D-IoU across 0.50:0.05:0.95, ID switch, fragmentation, and uncomputed area_m/area_l."
    ),
    geometry="mask",
)
def _():
    h, w = 24, 24
    videos = [
        {"id": 1, "width": w, "height": h, "file_names": [f"v1/{t:05d}.jpg" for t in range(3)]},
        {"id": 2, "width": w, "height": h, "file_names": [f"v2/{t:05d}.jpg" for t in range(3)]},
    ]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]

    # L-shape vs opposite L-shape inside same 8x8 bbox [0:8, 0:8] (bbox IoU = 1.0, mask IoU = 8/48 = 1/6)
    l_gt = binary_coords(h, w, [(y, x) for y in range(8) for x in range(8) if y < 2 or x < 2])  # 28 px
    l_good = binary_coords(
        h, w, [(y, x) for y in range(8) for x in range(8) if y < 2 or x < 3]
    )  # 34 px -> IoU 28/34=0.8235
    l_opp = binary_coords(
        h, w, [(y, x) for y in range(8) for x in range(8) if y >= 6 or x >= 6]
    )  # 28 px -> IoU 8/48=1/6

    d_gt = binary_rect(h, w, 10, 10, 18, 18)  # 64 px
    d_part = binary_rect(h, w, 10, 10, 18, 17)  # 56 px -> 2 frames = 112 / 192 = 7/12 = 0.5833
    d_fp = binary_rect(h, w, 16, 0, 22, 6)

    gt_anns = [
        # v1 cat: L-shape across 3 frames (only 1 overlapping DT -> avoids track 0 bug)
        _gt_segm_ann(1, 1, 1, h, w, [l_gt, l_gt, l_gt]),
        # v1 dog: rect across 3 frames
        _gt_segm_ann(2, 1, 2, h, w, [d_gt, d_gt, d_gt]),
        # v2 cat: L-shape across 3 frames (ID switch + high-score opposite-L FP)
        _gt_segm_ann(3, 2, 1, h, w, [l_gt, l_gt, l_gt]),
    ]
    pred = [
        # First DT in v1 gets global_tid_counter=0: single matching DT for v1 cat (3D IoU = 28/34 = 0.8235)
        _dt_segm_ann(1, 1, 0.90, [l_good, l_good, l_good]),
        # v1 dog: tracks frames 0 and 1, misses frame 2 (Frag / partial 3D IoU = 7/12 = 0.5833) + disjoint FP
        _dt_segm_ann(1, 2, 0.80, [d_part, d_part, None]),
        _dt_segm_ann(1, 2, 0.40, [None, None, d_fp]),
        # v2 cat: opposite L-shape (score 0.95 -> bbox IoU=1.0, mask IoU=1/6 -> MISS!)
        _dt_segm_ann(2, 1, 0.95, [l_opp, l_opp, l_opp]),
        # v2 cat: ID switch (first track covers t=0,1 -> 3D IoU = 2/3, second covers t=2 -> 3D IoU = 1/3)
        _dt_segm_ann(2, 1, 0.85, [l_gt, l_gt, None]),
        _dt_segm_ann(2, 1, 0.50, [None, None, l_gt]),
    ]
    gt_json = {"videos": videos, "categories": cats, "annotations": gt_anns}

    def check(exp):
        c = exp["combined_cls_av"]
        assert c["IDSW"] >= 1, c
        assert c["CLR_FP"] >= 1, c
        assert c["TrackAP50"] > c["TrackAP75"] > 0.0, c
        assert c["TrackAR1"] <= 1.0 and c["TrackAR10"] <= 1.0, c
        # All tracks are <= 64 px (< 1024), so area_m and area_l are -1.0
        assert c["TrackAPs"] == c["TrackAP"]
        assert c["TrackAPm"] == -1.0 and c["TrackAPl"] == -1.0, c

    return gt_json, pred, check


@case(
    "segm_area_ranges_iscrowd_and_empty_class",
    (
        "140x140 canvas exercising distinct TrackAPs/m/l, iscrowd=1 GT ignore alongside "
        "non-crowd GTs, an iscrowd-only class, and an empty-GT class with FP predictions."
    ),
    geometry="mask",
)
def _():
    h, w = 140, 140
    videos = [
        {"id": 1, "width": w, "height": h, "file_names": [f"v1/{t:05d}.jpg" for t in range(2)]},
        {"id": 2, "width": w, "height": h, "file_names": [f"v2/{t:05d}.jpg" for t in range(2)]},
    ]
    cats = [{"id": 1, "name": "bird"}, {"id": 2, "name": "bear"}, {"id": 3, "name": "zebra"}]

    m_small = binary_rect(h, w, 0, 0, 20, 20)  # 400 px -> area_s
    m_med_gt = binary_rect(h, w, 30, 0, 80, 50)  # 2500 px -> area_m
    m_med_dt = binary_rect(h, w, 30, 0, 80, 35)  # 1750 px -> IoU = 0.70 (hits 0.50..0.70)
    m_crowd = binary_rect(h, w, 0, 60, 40, 100)  # 1600 px -> iscrowd=1
    m_large = binary_rect(h, w, 20, 20, 130, 130)  # 12100 px -> area_l
    m_bear = binary_rect(h, w, 90, 90, 120, 120)  # 900 px -> iscrowd-only class
    m_zebra_fp = binary_rect(h, w, 0, 100, 20, 120)

    gt_anns = [
        _gt_segm_ann(1, 1, 1, h, w, [m_small, m_small], iscrowd=0),
        _gt_segm_ann(2, 1, 1, h, w, [m_med_gt, m_med_gt], iscrowd=0),
        _gt_segm_ann(3, 1, 1, h, w, [m_crowd, None], iscrowd=1),
        _gt_segm_ann(4, 2, 1, h, w, [m_large, m_large], iscrowd=0),
        _gt_segm_ann(5, 1, 2, h, w, [m_bear, None], iscrowd=1),
    ]
    pred = [
        # First DT in v1 gets global_tid_counter=0: matches track 1 only
        _dt_segm_ann(1, 1, 0.90, [m_small, m_small]),
        _dt_segm_ann(1, 1, 0.80, [m_med_dt, m_med_dt]),
        # High-score DT matching iscrowd=1 GT -> ignored in TrackMAP (dt_ig=True), counted in HOTA/CLEAR
        _dt_segm_ann(1, 1, 0.99, [m_crowd, None]),
        # v2 large GT is missed (no DT in v2) -> AP_area_l = 0.0
        # bear (iscrowd-only class)
        _dt_segm_ann(1, 2, 0.85, [m_bear, None]),
        # zebra (empty GT class -> FP in HOTA/CLEAR, -1.0 in TrackMAP)
        _dt_segm_ann(1, 3, 0.95, [m_zebra_fp, m_zebra_fp]),
    ]
    gt_json = {"videos": videos, "categories": cats, "annotations": gt_anns}

    def check(exp):
        c = exp["combined_cls_av"]
        bird = exp["per_class"]["bird"]
        bear = exp["per_class"]["bear"]
        zebra = exp["per_class"]["zebra"]
        assert bird["TrackAPs"] > bird["TrackAPm"] > bird["TrackAPl"] == 0.0, bird
        assert bear["TrackAP"] == -1.0 and bear["CLR_TP"] == 1, bear
        assert zebra["TrackAP"] == -1.0 and zebra["CLR_FP"] == 2 and zebra["HOTA"] == [0.0] * 19, zebra
        assert abs(c["TrackAP"] - bird["TrackAP"]) < 1e-12, (c["TrackAP"], bird["TrackAP"])
        assert c["TrackAR1"] <= 1.0 and c["TrackAR10"] <= 1.0, c

    return gt_json, pred, check


@case(
    "segm_ar1_ar10_and_empty_videos",
    (
        "12 disjoint GT tracks in v_multi_gt producing distinct TrackAR1=1/12 and TrackAR10=10/12, "
        "plus an empty-prediction video and an empty-GT video."
    ),
    geometry="mask",
)
def _():
    h, w = 48, 48
    videos = [
        {"id": 1, "width": w, "height": h, "file_names": [f"v_multi_gt/{t:05d}.jpg" for t in range(2)]},
        {"id": 2, "width": w, "height": h, "file_names": [f"v_empty_pred/{t:05d}.jpg" for t in range(2)]},
        {"id": 3, "width": w, "height": h, "file_names": [f"v_empty_gt/{t:05d}.jpg" for t in range(2)]},
    ]
    cats = [{"id": 1, "name": "person"}]

    gt_anns = []
    pred = []
    # 12 disjoint 6x6 tracks on 48x48 grid (4 cols x 3 rows of 10x10 cells)
    for k in range(12):
        r, c_idx = divmod(k, 4)
        y0, x0 = r * 12, c_idx * 12
        m = binary_rect(h, w, y0, x0, y0 + 6, x0 + 6)
        gt_anns.append(_gt_segm_ann(k + 1, 1, 1, h, w, [m, m]))
        pred.append(_dt_segm_ann(1, 1, 0.95 - k * 0.02, [m, m]))

    # v_empty_pred: 1 GT track, 0 predictions
    m_ep = binary_rect(h, w, 0, 0, 8, 8)
    gt_anns.append(_gt_segm_ann(100, 2, 1, h, w, [m_ep, m_ep]))

    # v_empty_gt: 0 GT tracks, 1 FP prediction
    m_eg = binary_rect(h, w, 10, 10, 18, 18)
    pred.append(_dt_segm_ann(3, 1, 0.99, [m_eg, m_eg]))

    gt_json = {"videos": videos, "categories": cats, "annotations": gt_anns}

    def check(exp):
        c = exp["combined_cls_av"]
        # 13 total GT tracks: maxDet=1 keeps 1 TP from v_multi_gt -> 1/13; maxDet=10 keeps 10 -> 10/13
        assert abs(c["TrackAR1"] - (1.0 / 13.0)) < 1e-12, c["TrackAR1"]
        assert abs(c["TrackAR10"] - (10.0 / 13.0)) < 1e-12, c["TrackAR10"]
        assert exp["per_sequence"]["v_empty_pred"]["person"]["CLR_FN"] == 2
        assert exp["per_sequence"]["v_empty_gt"]["person"]["CLR_FP"] == 2

    return gt_json, pred, check


@case(
    "bbox_multi_video_multi_class",
    (
        "Box-mode YouTube-VIS across 2 videos and 3 classes: distinct TrackAPs/m/l, "
        "iscrowd=1 ignore, ID switch, fragmentation, and empty-GT class."
    ),
    geometry="box",
)
def _():
    h, w = 140, 140
    videos = [
        {"id": 1, "width": w, "height": h, "file_names": [f"v1/{t:05d}.jpg" for t in range(3)]},
        {"id": 2, "width": w, "height": h, "file_names": [f"v2/{t:05d}.jpg" for t in range(3)]},
    ]
    cats = [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}, {"id": 3, "name": "bicycle"}]

    def g_box(aid, vid, cid, bboxes, iscrowd=0, areas=None):
        rec = {
            "id": aid,
            "video_id": vid,
            "category_id": cid,
            "iscrowd": iscrowd,
            "height": h,
            "width": w,
            "bboxes": bboxes,
        }
        if areas is not None:
            rec["areas"] = areas
        return rec

    def d_box(vid, cid, score, bboxes):
        return {"video_id": vid, "category_id": cid, "score": float(score), "bboxes": bboxes}

    gt_anns = [
        # person: small (10x10=100), medium (50x50=2500), large (110x110=12100), plus iscrowd=1
        g_box(1, 1, 1, [[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]]),
        g_box(2, 1, 1, [[20, 0, 50, 50], [20, 0, 50, 50], [20, 0, 50, 50]]),
        g_box(3, 1, 1, [[80, 0, 40, 40], [80, 0, 40, 40], None], iscrowd=1),
        g_box(4, 2, 1, [[10, 10, 110, 110], [10, 10, 110, 110], [10, 10, 110, 110]]),
        # car: v1 track with IDSW (t=0,1 vs t=2) and custom areas placing it in area_m
        g_box(5, 1, 2, [[0, 80, 10, 10], [0, 80, 10, 10], [0, 80, 10, 10]], areas=[2000.0, 2000.0, 2000.0]),
        # car: v2 track missed at t=1 (Frag)
        g_box(6, 2, 2, [[0, 100, 10, 10], [0, 100, 10, 10], [0, 100, 10, 10]]),
    ]
    pred = [
        # person v1: exact small, 0.6667 medium (50x40 vs 50x50 -> 0.80!), crowd match, missed large in v2
        d_box(1, 1, 0.90, [[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]]),
        d_box(1, 1, 0.80, [[20, 0, 40, 50], [20, 0, 40, 50], [20, 0, 40, 50]]),  # IoU = 0.80
        d_box(1, 1, 0.99, [[80, 0, 40, 40], [80, 0, 40, 40], None]),  # matches crowd -> dt_ig=True
        # car v1: ID switch (3D IoU = 2/3 and 1/3)
        d_box(1, 2, 0.85, [[0, 80, 10, 10], [0, 80, 10, 10], None]),
        d_box(1, 2, 0.50, [None, None, [0, 80, 10, 10]]),
        # car v2: fragmented (misses t=1 via disjoint box -> 3D IoU = 2/4 = 0.50, Frag=1)
        d_box(2, 2, 0.75, [[0, 100, 10, 10], [100, 100, 10, 10], [0, 100, 10, 10]]),
        # bicycle: empty GT class -> FP
        d_box(1, 3, 0.90, [[50, 50, 10, 10], None, None]),
    ]
    gt_json = {"videos": videos, "categories": cats, "annotations": gt_anns}

    def check(exp):
        c = exp["combined_cls_av"]
        person = exp["per_class"]["person"]
        bicycle = exp["per_class"]["bicycle"]
        assert c["IDSW"] >= 1 and c["Frag"] >= 1, c
        assert person["TrackAPs"] > person["TrackAPm"] > person["TrackAPl"] == 0.0, person
        assert bicycle["TrackAP"] == -1.0 and bicycle["CLR_FP"] == 1, bicycle

    return gt_json, pred, check


@case(
    "bbox_ar1_ar10_and_score_tie",
    "Box-mode 12 GT tracks for TrackAR1/TrackAR10 caps plus stable insertion-order score tie-breaking.",
    geometry="box",
)
def _():
    h, w = 200, 200
    videos = [{"id": 1, "width": w, "height": h, "file_names": [f"v1/{t:05d}.jpg" for t in range(2)]}]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]

    gt_anns = []
    pred = []
    # 12 disjoint cat tracks -> TrackAR1 = 1/12, TrackAR10 = 10/12
    for k in range(12):
        x0 = k * 15
        gt_anns.append(
            {
                "id": k + 1,
                "video_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "height": h,
                "width": w,
                "bboxes": [[x0, 0, 10, 10], [x0, 0, 10, 10]],
                "areas": [100.0, 100.0],
            }
        )
        pred.append(
            {"video_id": 1, "category_id": 1, "score": 0.95 - k * 0.02, "bboxes": [[x0, 0, 10, 10], [x0, 0, 10, 10]]}
        )
    # 1 low-score cat FP
    pred.append({"video_id": 1, "category_id": 1, "score": 0.10, "bboxes": [[0, 150, 10, 10], None]})

    # dog: 1 GT track matched by TP at score=0.50 inserted BEFORE an FP at score=0.50 -> TP wins tie!
    gt_anns.append(
        {
            "id": 100,
            "video_id": 1,
            "category_id": 2,
            "iscrowd": 0,
            "height": h,
            "width": w,
            "bboxes": [[0, 50, 10, 10], [0, 50, 10, 10]],
            "areas": [100.0, 100.0],
        }
    )
    pred.append({"video_id": 1, "category_id": 2, "score": 0.50, "bboxes": [[0, 50, 10, 10], [0, 50, 10, 10]]})
    pred.append({"video_id": 1, "category_id": 2, "score": 0.50, "bboxes": [[150, 50, 10, 10], [150, 50, 10, 10]]})

    gt_json = {"videos": videos, "categories": cats, "annotations": gt_anns}

    def check(exp):
        cat = exp["per_class"]["cat"]
        dog = exp["per_class"]["dog"]
        assert abs(cat["TrackAR1"] - (1.0 / 12.0)) < 1e-12, cat["TrackAR1"]
        assert abs(cat["TrackAR10"] - (10.0 / 12.0)) < 1e-12, cat["TrackAR10"]
        assert abs(dog["TrackAP50"] - 1.0) < 1e-12, dog["TrackAP50"]

    return gt_json, pred, check


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _dump(obj, depth=0):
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
    for name, description, geometry, build in CASES:
        assert name not in cases, name
        gt_json, pred_json, check = build()
        if geometry == "mask":
            res, res_ar1, res_ar10, class_list, seq_list = run_trackeval_ytvis(gt_json, pred_json)
            oracle_source = "trackeval_youtube_vis"
        elif geometry == "box":
            res, res_ar1, res_ar10, class_list, seq_list = run_ytvis_box_oracle(gt_json, pred_json)
            oracle_source = "trackeval_metrics_box_iou"
        else:
            raise ValueError(geometry)

        per_class = {
            c: flatten(
                res["COMBINED_SEQ"][c],
                ar1_res=res_ar1["COMBINED_SEQ"][c]["TrackMAP"],
                ar10_res=res_ar10["COMBINED_SEQ"][c]["TrackMAP"],
                include_trackmap=True,
            )
            for c in class_list
        }
        comb_cls = flatten(
            res["COMBINED_SEQ"]["cls_comb_cls_av"],
            ar1_res=res_ar1["COMBINED_SEQ"]["cls_comb_cls_av"]["TrackMAP"],
            ar10_res=res_ar10["COMBINED_SEQ"]["cls_comb_cls_av"]["TrackMAP"],
            include_trackmap=True,
        )
        comb_det = flatten(
            res["COMBINED_SEQ"]["cls_comb_det_av"],
            ar1_res=res_ar1["COMBINED_SEQ"]["cls_comb_det_av"]["TrackMAP"],
            ar10_res=res_ar10["COMBINED_SEQ"]["cls_comb_det_av"]["TrackMAP"],
            include_trackmap=True,
        )
        per_seq = {s: {c: flatten(res[s][c], include_trackmap=False) for c in class_list} for s in sorted(seq_list)}

        exp = {
            "combined_cls_av": comb_cls,
            "combined_det_av": comb_det,
            "per_class": per_class,
            "per_sequence": per_seq,
        }
        check(exp)
        cases[name] = {
            "description": description,
            "geometry": geometry,
            "oracle_source": oracle_source,
            "gt": gt_json,
            "pred": pred_json,
            **exp,
        }
        print(
            f"{name:40s} [{geometry:4s}]  HOTA {np.mean(comb_cls['HOTA']):.4f}  "
            f"MOTA {comb_cls['MOTA']:+.4f}  IDF1 {comb_cls['IDF1']:.4f}  "
            f"TrackAP {comb_cls['TrackAP']:.4f}  AR1 {comb_cls['TrackAR1']:.4f}  AR10 {comb_cls['TrackAR10']:.4f}"
        )

    payload = {
        "trackeval_commit": TRACKEVAL_COMMIT,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pycocotools_version": distribution("pycocotools").version,
        "benchmark": "YouTubeVIS",
        "alphas": ALPHAS,
        "trackmap_iou_thresholds": TRACKMAP_IOU_THRESHOLDS,
        "eps": EPS,
        "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(_dump(payload) + "\n")
    print(f"wrote {len(cases)} cases to {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
