"""gen_tao_fixtures.py — freeze TrackEval's TAO and TrackMAP scores as a test oracle.

Builds synthetic TAO (box) and BURST (RLE mask) tracking datasets, runs
TrackEval's own `Evaluator` + `TAO` + `HOTA`/`CLEAR`/`Identity`/`Count`/
`TrackMAP` (and for BURST mask geometry, `pycocotools.mask` + TrackEval's own
metric classes directly — see `plans/TAO-ORACLE-NOTES.md` for why TrackEval's
`BURST` dataset class cannot execute as-is in `.venv-trackeval`), and freezes
inputs and outputs to `tests/fixtures/tao_expected.json`.

    just gen-tao-fixtures

That recipe runs this script with `.venv-trackeval/bin/python` (TrackEval
pinned to the commit below, numpy 1.23.5, scipy 1.15.3, pycocotools 2.0.11).
The script refuses to run against any other TrackEval commit.

Each case carries a self-check verifying the rule it tests actually fired.
`error_cases` records inputs TrackEval refuses, with the exception it raises.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from collections import defaultdict
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import scipy
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment

with contextlib.redirect_stdout(io.StringIO()):
    # TrackEval prints a notice about BURST's missing optional `tabulate` on import.
    import trackeval
from trackeval.metrics import CLEAR, HOTA, Count, Identity, TrackMAP

TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tao_expected.json"
EPS = float(np.finfo(float).eps)
MAX_DETECTIONS = 300


def _check_trackeval_commit():
    """Refuse to freeze numbers from a TrackEval other than the pinned commit."""
    direct = distribution("trackeval").read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    if commit != TRACKEVAL_COMMIT:
        sys.exit(f"TrackEval commit is {commit!r}, expected {TRACKEVAL_COMMIT}; run `just setup-trackeval`")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def encode_mask_json(binary: np.ndarray) -> dict:
    """Encode a 2D 0/1 uint8 array as a JSON-serializable COCO compressed RLE dict."""
    rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("utf-8")}


def rle_rect(h: int, w: int, y0: int, x0: int, y1: int, x1: int) -> dict:
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    m[y0:y1, x0:x1] = 1
    return encode_mask_json(m)


def rle_coords(h: int, w: int, coords: list[tuple[int, int]]) -> dict:
    m = np.zeros((h, w), dtype=np.uint8, order="F")
    for y, x in coords:
        m[y, x] = 1
    return encode_mask_json(m)


def rle_to_pycoco(seg: dict) -> dict:
    return {"size": seg["size"], "counts": seg["counts"].encode("utf-8")}


def box_from_rle(seg: dict) -> list[float]:
    return [float(v) for v in mask_utils.toBbox(rle_to_pycoco(seg)).tolist()]


def make_metrics():
    return [
        HOTA(),
        CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        TrackMAP({"PRINT_CONFIG": False}),
    ]


with contextlib.redirect_stdout(io.StringIO()):
    _PROBE_METRICS = [*make_metrics(), Count()]
ALPHAS = [float(a) for a in _PROBE_METRICS[0].array_labels]
TRACKMAP_IOU_THRESHOLDS = [float(t) for t in _PROBE_METRICS[3].array_labels]
TRACKMAP_FIELDS = list(_PROBE_METRICS[3].fields)
INTEGER_FIELDS = {"Frames"}
for _m in _PROBE_METRICS:
    INTEGER_FIELDS |= set(_m.integer_fields) | set(_m.integer_array_fields)
CURVE_FIELDS = set(_PROBE_METRICS[0].float_array_fields) | set(_PROBE_METRICS[0].integer_array_fields)
CURVE_MEAN_FIELDS = set(_PROBE_METRICS[0].float_array_fields)


def flatten(per_metric: dict, *, include_trackmap: bool) -> dict:
    """Flatten one TrackEval result dict into scalars, HOTA curves, and TrackMAP arrays."""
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
    return out


def add_frequency_buckets(combined: dict, per_class: dict, categories: list[dict]) -> None:
    """Derive TrackAPr/TrackAPc/TrackAPf from TrackEval's per-class AP_all."""
    freq_by_name = {c["name"]: c["frequency"] for c in categories if "frequency" in c}
    if not freq_by_name:
        return
    for bucket, key in (("r", "TrackAPr"), ("c", "TrackAPc"), ("f", "TrackAPf")):
        vals = [per_class[name]["TrackAP"] for name, res in per_class.items() if freq_by_name.get(name) == bucket]
        if vals:
            combined[key] = float(np.mean(vals))


# ---------------------------------------------------------------------------
# TrackEval TAO runner (box)
# ---------------------------------------------------------------------------


def run_trackeval_tao(gt_json: dict, pred_json: list[dict], *, max_detections: int = MAX_DETECTIONS, classes=None):
    """Run TrackEval's real TAO dataset + Evaluator; returns res['TAO']['tracker']."""
    with tempfile.TemporaryDirectory() as tmp:
        gt_dir = os.path.join(tmp, "gt")
        trk_dir = os.path.join(tmp, "trackers")
        data_dir = os.path.join(trk_dir, "tracker", "data")
        os.makedirs(gt_dir)
        os.makedirs(data_dir)
        with open(os.path.join(gt_dir, "gt.json"), "w") as f:
            json.dump(gt_json, f)
        with open(os.path.join(data_dir, "pred.json"), "w") as f:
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
            "GT_FOLDER": gt_dir,
            "TRACKERS_FOLDER": trk_dir,
            "OUTPUT_FOLDER": os.path.join(tmp, "output"),
            "TRACKERS_TO_EVAL": ["tracker"],
            "CLASSES_TO_EVAL": classes,
            "PRINT_CONFIG": False,
            "MAX_DETECTIONS": max_detections,
        }
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            evaluator = trackeval.Evaluator(eval_config)
            dataset = trackeval.datasets.TAO(dataset_config)
            res, _ = evaluator.evaluate([dataset], make_metrics())
        return res["TAO"]["tracker"], list(dataset.class_list), list(dataset.seq_list)


# ---------------------------------------------------------------------------
# BURST mask runner (pycocotools.mask + TrackEval's own metric classes)
# ---------------------------------------------------------------------------


def run_burst_mask_oracle(gt_json: dict, pred_json: list[dict], *, max_detections: int = MAX_DETECTIONS):
    """Evaluate BURST mask tracking using pycocotools.mask + TrackEval's own metrics.

    TrackEval's `BURST` dataset class cannot execute as-is in `.venv-trackeval`
    (missing `tabulate`, missing `tao_categories.json`, and `burst_base.py:202`
    passes bbox arrays into `_calculate_mask_ious`). This mirrors `TAO` /
    `BURSTBase` preprocessing exactly with RLE masks and delegates every metric
    formula to TrackEval's `HOTA`, `CLEAR`, `Identity`, `Count`, and
    `TrackMAP(iou_type='mask')`.
    """
    images_by_id = {img["id"]: img for img in gt_json["images"]}
    vid_ids = [v["id"] for v in gt_json["videos"]]
    seq_name_by_id = {v["id"]: v["name"].replace("/", "-") for v in gt_json["videos"]}
    seq_list = sorted(seq_name_by_id.values())
    seq_id_by_name = {v["name"].replace("/", "-"): v["id"] for v in gt_json["videos"]}

    # Limit per-image detections (matching TAO._limit_dets_per_image)
    if max_detections > 0:
        by_img = defaultdict(list)
        for ann in pred_json:
            by_img[ann["image_id"]].append(ann)
        limited = []
        for anns in by_img.values():
            if len(anns) > max_detections:
                anns = sorted(anns, key=lambda x: x["score"], reverse=True)[:max_detections]
            limited.extend(anns)
        pred_json = limited

    def build_vid_mappings(anns):
        v_tracks = {vid: [] for vid in vid_ids}
        v_imgs = {vid: [] for vid in vid_ids}
        track_idx = {vid: {} for vid in vid_ids}
        img_idx = {vid: {} for vid in vid_ids}
        for ann in anns:
            vid = ann["video_id"]
            seg_c = rle_to_pycoco(ann["segmentation"])
            area = float(mask_utils.area(seg_c))
            rec = {**ann, "_seg": seg_c, "_area": area}
            tid = ann["track_id"]
            if tid not in track_idx[vid]:
                track_idx[vid][tid] = len(v_tracks[vid])
                v_tracks[vid].append({"id": tid, "category_id": ann["category_id"], "video_id": vid, "anns": [rec]})
            else:
                v_tracks[vid][track_idx[vid][tid]]["anns"].append(rec)
            iid = ann["image_id"]
            if iid not in img_idx[vid]:
                img_idx[vid][iid] = len(v_imgs[vid])
                v_imgs[vid].append({"id": iid, "anns": [rec]})
            else:
                v_imgs[vid][img_idx[vid][iid]]["anns"].append(rec)
        for vid in vid_ids:
            for tr in v_tracks[vid]:
                tr["anns"].sort(key=lambda x: images_by_id[x["image_id"]]["frame_index"])
                tr["area"] = sum(x["_area"] for x in tr["anns"]) / len(tr["anns"])
        return v_tracks, v_imgs

    gt_tracks_v, gt_imgs_v = build_vid_mappings(gt_json["annotations"])
    dt_tracks_v, dt_imgs_v = build_vid_mappings(pred_json)

    seq_lengths = {vid: 0 for vid in vid_ids}
    for img in gt_json["images"]:
        seq_lengths[img["video_id"]] += 1

    img_to_t = {}
    for vid in vid_ids:
        ordered = sorted([im["id"] for im in gt_imgs_v[vid]], key=lambda iid: images_by_id[iid]["frame_index"])
        img_to_t[vid] = {iid: idx for idx, iid in enumerate(ordered)}

    seq_meta = {
        v["id"]: {
            "pos_cat_ids": list({t["category_id"] for t in gt_tracks_v[v["id"]]}),
            "neg_cat_ids": v["neg_category_ids"],
            "not_exhaustive_cat_ids": v["not_exhaustive_category_ids"],
        }
        for v in gt_json["videos"]
    }
    seen_cats = {cid for vid in vid_ids for cid in seq_meta[vid]["pos_cat_ids"]}
    class_list = [c["name"] for c in gt_json["categories"] if c["id"] in seen_cats]
    cls_id_by_name = {c["name"]: c["id"] for c in gt_json["categories"] if c["id"] in seen_cats}

    metrics_list = [*make_metrics(), Count()]
    metric_names = [m.get_name() for m in metrics_list]

    res = {}
    for seq_name in seq_list:
        vid = seq_id_by_name[seq_name]
        n_t = seq_lengths[vid]
        t_map = img_to_t[vid]

        def unpack(imgs, is_gt):
            dets = [[] for _ in range(n_t)]
            ids = [np.empty(0, dtype=int) for _ in range(n_t)]
            clss = [np.empty(0, dtype=int) for _ in range(n_t)]
            confs = [np.empty(0, dtype=float) for _ in range(n_t)]
            for im in imgs:
                if im["id"] not in t_map:
                    continue
                t = t_map[im["id"]]
                anns = im["anns"]
                dets[t] = [a["_seg"] for a in anns]
                ids[t] = np.array([a["track_id"] for a in anns], dtype=int)
                clss[t] = np.array([a["category_id"] for a in anns], dtype=int)
                if not is_gt:
                    confs[t] = np.array([a["score"] for a in anns], dtype=float)
            return dets, ids, clss, confs

        gt_dets, gt_ids_all, gt_cls_all, _ = unpack(gt_imgs_v[vid], True)
        dt_dets, dt_ids_all, dt_cls_all, dt_conf_all = unpack(dt_imgs_v[vid], False)

        sims = []
        for t in range(n_t):
            if gt_dets[t] and dt_dets[t]:
                s = mask_utils.iou(gt_dets[t], dt_dets[t], [0] * len(dt_dets[t]))
                s = np.asarray(s, dtype=float).reshape(len(gt_dets[t]), len(dt_dets[t]))
            else:
                s = np.empty((len(gt_dets[t]), len(dt_dets[t])), dtype=float)
            sims.append(s)

        meta = seq_meta[vid]
        dt_consider = set(meta["pos_cat_ids"]) | set(meta["neg_cat_ids"])

        res[seq_name] = {}
        for cls_name in class_list:
            cid = cls_id_by_name[cls_name]
            is_nel = cid in meta["not_exhaustive_cat_ids"]
            is_neg = cid in meta["neg_cat_ids"]

            p_gt_ids, p_dt_ids, p_sims = [None] * n_t, [None] * n_t, [None] * n_t
            p_gt_dets, p_dt_dets, p_confs = [None] * n_t, [None] * n_t, [None] * n_t
            u_gt, u_dt = [], []
            n_gt_d = n_dt_d = 0
            for t in range(n_t):
                gm = gt_cls_all[t] == cid
                dm = dt_cls_all[t] == cid
                g_i = gt_ids_all[t][gm]
                d_i = dt_ids_all[t][dm]
                d_c = dt_conf_all[t][dm]
                g_d = [gt_dets[t][k] for k in np.flatnonzero(gm)]
                d_d = [dt_dets[t][k] for k in np.flatnonzero(dm)]
                sim = sims[t][gm, :][:, dm]

                unmatched = np.arange(len(d_i))
                if len(g_i) > 0 and len(d_i) > 0:
                    ms = sim.copy()
                    ms[ms < 0.5 - EPS] = 0
                    mr, mc = linear_sum_assignment(-ms)
                    mc = mc[ms[mr, mc] > 0 + EPS]
                    unmatched = np.delete(unmatched, mc, axis=0)

                if (len(g_i) == 0 and not is_neg) or is_nel:
                    drop = unmatched
                else:
                    drop = np.array([], dtype=int)
                keep = [k for k in range(len(d_i)) if k not in set(drop.tolist())]
                p_dt_ids[t] = d_i[keep]
                p_dt_dets[t] = [d_d[k] for k in keep]
                p_confs[t] = d_c[keep]
                p_sims[t] = sim[:, keep]
                p_gt_ids[t] = g_i
                p_gt_dets[t] = g_d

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

            c_gt_tr = [tr for tr in gt_tracks_v[vid] if tr["category_id"] == cid]
            c_dt_tr = [tr for tr in dt_tracks_v[vid] if tr["category_id"] == cid] if cid in dt_consider else []
            dt_scores = np.array([np.mean([float(a["score"]) for a in tr["anns"]]) for tr in c_dt_tr])
            order = np.argsort(-dt_scores, kind="mergesort") if c_dt_tr else []

            data = {
                "gt_ids": p_gt_ids,
                "tracker_ids": p_dt_ids,
                "gt_dets": p_gt_dets,
                "tracker_dets": p_dt_dets,
                "tracker_confidences": p_confs,
                "similarity_scores": p_sims,
                "num_tracker_dets": n_dt_d,
                "num_gt_dets": n_gt_d,
                "num_tracker_ids": len(u_dt),
                "num_gt_ids": len(u_gt),
                "num_timesteps": n_t,
                "seq": seq_name,
                "gt_tracks": [{a["image_id"]: a["_seg"] for a in tr["anns"]} for tr in c_gt_tr],
                "gt_track_ids": [tr["id"] for tr in c_gt_tr],
                "gt_track_lengths": [len(tr["anns"]) for tr in c_gt_tr],
                "gt_track_areas": [tr["area"] for tr in c_gt_tr],
                "dt_tracks": [{a["image_id"]: a["_seg"] for a in c_dt_tr[i]["anns"]} for i in order],
                "dt_track_ids": [c_dt_tr[i]["id"] for i in order],
                "dt_track_lengths": [len(c_dt_tr[i]["anns"]) for i in order],
                "dt_track_areas": [c_dt_tr[i]["area"] for i in order],
                "dt_track_scores": [float(dt_scores[i]) for i in order],
                "not_exhaustively_labeled": is_nel,
                "iou_type": "mask",
            }
            res[seq_name][cls_name] = {m_name: m.eval_sequence(data) for m, m_name in zip(metrics_list, metric_names)}

    res["COMBINED_SEQ"] = {}
    for cls_name in class_list:
        res["COMBINED_SEQ"][cls_name] = {}
        for m, m_name in zip(metrics_list, metric_names):
            seq_r = {s: res[s][cls_name][m_name] for s in seq_list}
            res["COMBINED_SEQ"][cls_name][m_name] = m.combine_sequences(seq_r)
    res["COMBINED_SEQ"]["cls_comb_cls_av"] = {}
    res["COMBINED_SEQ"]["cls_comb_det_av"] = {}
    for m, m_name in zip(metrics_list, metric_names):
        cls_r = {c: res["COMBINED_SEQ"][c][m_name] for c in class_list}
        res["COMBINED_SEQ"]["cls_comb_cls_av"][m_name] = m.combine_classes_class_averaged(cls_r)
        res["COMBINED_SEQ"]["cls_comb_det_av"][m_name] = m.combine_classes_det_averaged(cls_r)
    return res, class_list, seq_list


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------


def make_gt(videos, images, categories, gt_anns):
    tracks = []
    seen = set()
    for a in gt_anns:
        key = (a["track_id"], a["video_id"], a["category_id"])
        if key not in seen:
            seen.add(key)
            tracks.append({"id": a["track_id"], "video_id": a["video_id"], "category_id": a["category_id"]})
    return {"videos": videos, "images": images, "categories": categories, "tracks": tracks, "annotations": gt_anns}


def gt_box(ann_id, img_id, vid_id, tid, cid, bbox):
    return {
        "id": ann_id,
        "image_id": img_id,
        "video_id": vid_id,
        "track_id": tid,
        "category_id": cid,
        "bbox": [float(v) for v in bbox],
    }


def dt_box(img_id, vid_id, tid, cid, bbox, score):
    return {
        "image_id": img_id,
        "video_id": vid_id,
        "track_id": tid,
        "category_id": cid,
        "bbox": [float(v) for v in bbox],
        "score": float(score),
    }


CASES = []


def case(name, description, geometry="box"):
    def register(fn):
        CASES.append((name, description, geometry, fn))
        return fn

    return register


@case("perfect_multi_class_box", "Two videos and two classes with exact box matches.")
def _():
    videos = [
        {"id": 1, "name": "val/vid_a", "neg_category_ids": [], "not_exhaustive_category_ids": []},
        {"id": 2, "name": "val/vid_b", "neg_category_ids": [], "not_exhaustive_category_ids": []},
    ]
    images = [
        {"id": 11, "video_id": 1, "frame_index": 0},
        {"id": 12, "video_id": 1, "frame_index": 1},
        {"id": 21, "video_id": 2, "frame_index": 0},
        {"id": 22, "video_id": 2, "frame_index": 1},
    ]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
    gt_anns = [
        gt_box(1, 11, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 12, 1, 1, 1, [2, 0, 10, 10]),
        gt_box(3, 11, 1, 2, 2, [40, 0, 20, 20]),
        gt_box(4, 12, 1, 2, 2, [42, 0, 20, 20]),
        gt_box(5, 21, 2, 3, 1, [5, 5, 12, 12]),
        gt_box(6, 22, 2, 3, 1, [7, 5, 12, 12]),
    ]
    pred = [
        dt_box(11, 1, 101, 1, [0, 0, 10, 10], 0.9),
        dt_box(12, 1, 101, 1, [2, 0, 10, 10], 0.8),
        dt_box(11, 1, 102, 2, [40, 0, 20, 20], 0.95),
        dt_box(12, 1, 102, 2, [42, 0, 20, 20], 0.85),
        dt_box(21, 2, 201, 1, [5, 5, 12, 12], 0.7),
        dt_box(22, 2, 201, 1, [7, 5, 12, 12], 0.7),
    ]

    def check(exp):
        c = exp["combined_cls_av"]
        assert c["HOTA"] == [1.0] * 19, c["HOTA"]
        assert c["MOTA"] == 1.0 and c["IDF1"] == 1.0, c
        assert (c["CLR_TP"], c["CLR_FN"], c["CLR_FP"], c["IDSW"]) == (6, 0, 0, 0), c
        assert c["CLR_Frames"] == 6, c["CLR_Frames"]  # 4 (cat: 2+2) + 2 (dog: 2+0)
        assert abs(c["TrackAP"] - 1.0) < 1e-12, c["TrackAP"]

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "federated_neg_categories",
    "FP counted when absent class is in neg_category_ids; FP ignored when absent from both GT and neg_category_ids.",
)
def _():
    videos = [
        {"id": 1, "name": "v1", "neg_category_ids": [2], "not_exhaustive_category_ids": []},
        {"id": 2, "name": "v2", "neg_category_ids": [], "not_exhaustive_category_ids": []},
    ]
    images = [
        {"id": 11, "video_id": 1, "frame_index": 0},
        {"id": 12, "video_id": 1, "frame_index": 1},
        {"id": 21, "video_id": 2, "frame_index": 0},
        {"id": 22, "video_id": 2, "frame_index": 1},
    ]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}, {"id": 3, "name": "ghost_neg_only"}]
    gt_anns = [
        gt_box(1, 11, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 12, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(3, 21, 2, 2, 2, [0, 0, 10, 10]),
        gt_box(4, 22, 2, 2, 2, [0, 0, 10, 10]),
    ]
    pred = [
        # v1: cat TP (matched), dog FP (class 2 in neg_category_ids -> MUST COUNT!)
        dt_box(11, 1, 11, 1, [0, 0, 10, 10], 0.9),
        dt_box(12, 1, 11, 1, [0, 0, 10, 10], 0.9),
        dt_box(11, 1, 12, 2, [50, 50, 10, 10], 0.95),
        dt_box(12, 1, 12, 2, [50, 50, 10, 10], 0.95),
        # v2: dog TP (matched), cat FP (class 1 NOT in neg_category_ids -> MUST IGNORE!)
        dt_box(21, 2, 21, 2, [0, 0, 10, 10], 0.5),
        dt_box(22, 2, 21, 2, [0, 0, 10, 10], 0.5),
        dt_box(21, 2, 22, 1, [50, 50, 10, 10], 0.99),
        dt_box(22, 2, 22, 1, [50, 50, 10, 10], 0.99),
        # ghost_neg_only (never in GT) -> NOT evaluated
        dt_box(11, 1, 99, 3, [80, 80, 10, 10], 0.99),
    ]

    def check(exp):
        assert sorted(exp["per_class"]) == ["cat", "dog"], list(exp["per_class"])
        cat, dog = exp["per_class"]["cat"], exp["per_class"]["dog"]
        # cat's v2 FP is ignored -> perfect
        assert cat["CLR_FP"] == 0 and abs(cat["TrackAP"] - 1.0) < 1e-12, cat
        assert exp["per_sequence"]["v2"]["cat"]["Dets"] == 0
        # dog's v1 FP is counted (and outscores v2 TP) -> AP = 0.5
        assert dog["CLR_FP"] == 2 and abs(dog["TrackAP50"] - 0.5) < 1e-12, dog
        assert exp["per_sequence"]["v1"]["dog"]["Dets"] == 2

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "not_exhaustive_categories",
    (
        "Unmatched detections/tracks for not_exhaustive_category_ids are ignored "
        "(including when also in neg_category_ids)."
    ),
)
def _():
    videos = [
        {"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": [1]},
        {"id": 2, "name": "v2", "neg_category_ids": [1], "not_exhaustive_category_ids": [1]},
    ]
    images = [
        {"id": 11, "video_id": 1, "frame_index": 0},
        {"id": 12, "video_id": 1, "frame_index": 1},
        {"id": 21, "video_id": 2, "frame_index": 0},
        {"id": 22, "video_id": 2, "frame_index": 1},
    ]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
    # Keep class 1 ABSENT from v2 so v2 tests neg + not_exhaustive with zero GT!
    gt_anns = [
        gt_box(1, 11, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 12, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(3, 21, 2, 2, 2, [0, 0, 10, 10]),
        gt_box(4, 22, 2, 2, 2, [0, 0, 10, 10]),
    ]
    pred = [
        # v1 cat: TP (low score 0.5) + unmatched FP (high score 0.99) -> FP ignored by not_exhaustive!
        dt_box(11, 1, 10, 1, [0, 0, 10, 10], 0.5),
        dt_box(12, 1, 10, 1, [0, 0, 10, 10], 0.5),
        dt_box(11, 1, 11, 1, [50, 50, 10, 10], 0.99),
        dt_box(12, 1, 11, 1, [50, 50, 10, 10], 0.99),
        # v2 cat: in BOTH neg_category_ids and not_exhaustive_category_ids -> not_exhaustive wins, FP ignored!
        dt_box(21, 2, 12, 1, [60, 60, 10, 10], 0.99),
        # v2 dog: TP + unmatched FP (dog is exhaustive!) -> FP counted!
        dt_box(21, 2, 20, 2, [0, 0, 10, 10], 0.4),
        dt_box(22, 2, 20, 2, [0, 0, 10, 10], 0.4),
        dt_box(21, 2, 21, 2, [40, 40, 10, 10], 0.9),
    ]

    def check(exp):
        cat, dog = exp["per_class"]["cat"], exp["per_class"]["dog"]
        assert (cat["Dets"], cat["CLR_TP"], cat["CLR_FP"]) == (2, 2, 0), cat
        assert abs(cat["TrackAP"] - 1.0) < 1e-12, cat
        assert exp["per_sequence"]["v2"]["cat"]["CLR_FP"] == 0
        assert (dog["Dets"], dog["CLR_TP"], dog["CLR_FP"]) == (3, 2, 1), dog
        assert abs(dog["TrackAP50"] - 0.5) < 1e-12, dog

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "partial_overlap_idsw_and_trackmap",
    "Partial 3D-IoU spanning 0.50:0.05:0.95 thresholds, ID switch, fragmentation, and missed frames.",
)
def _():
    videos = [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}]
    images = [{"id": 100 + t, "video_id": 1, "frame_index": t} for t in range(5)]
    cats = [{"id": 1, "name": "person"}]
    gt_anns = [
        # Track 1 (5 frames, 10x10 each): pred 10 matches shifted by (2, 0) -> per-frame IoU = 80/120 = 2/3 (0.6667)
        *[gt_box(1 + t, 100 + t, 1, 1, 1, [0, 0, 10, 10]) for t in range(5)],
        # Track 2 (4 frames, 10x10 each): IDSW (pred 20 in t=0,1; pred 21 in t=2,3) -> each has 3D-IoU = 200/400 = 0.50!
        *[gt_box(10 + t, 100 + t, 1, 2, 1, [30, 0, 10, 10]) for t in range(4)],
        # Track 3 (4 frames, 10x10 each): pred 30 tracks t=0,1,3 (misses t=2 -> Frag!) -> 3D-IoU = 300/400 = 0.75!
        *[gt_box(20 + t, 100 + t, 1, 3, 1, [60, 0, 10, 10]) for t in range(4)],
        # Track 4 (2 frames, 10x10 each): pred 40 overlaps 9x10 -> 3D-IoU = 180/220 = 9/11 = 0.8182!
        *[gt_box(30 + t, 100 + t, 1, 4, 1, [90, 0, 10, 10]) for t in range(2)],
    ]
    pred = [
        *[dt_box(100 + t, 1, 10, 1, [2, 0, 10, 10], 0.90) for t in range(5)],
        dt_box(100, 1, 20, 1, [30, 0, 10, 10], 0.70),
        dt_box(101, 1, 20, 1, [30, 0, 10, 10], 0.70),
        dt_box(102, 1, 21, 1, [30, 0, 10, 10], 0.60),
        dt_box(103, 1, 21, 1, [30, 0, 10, 10], 0.60),
        dt_box(100, 1, 30, 1, [60, 0, 10, 10], 0.80),
        dt_box(101, 1, 30, 1, [60, 0, 10, 10], 0.80),
        dt_box(103, 1, 30, 1, [60, 0, 10, 10], 0.80),
        dt_box(100, 1, 40, 1, [91, 0, 10, 10], 0.95),
        dt_box(101, 1, 40, 1, [91, 0, 10, 10], 0.95),
        # Unmatched low-score FP
        dt_box(104, 1, 50, 1, [150, 150, 10, 10], 0.20),
    ]

    def check(exp):
        c = exp["combined_cls_av"]
        assert c["IDSW"] == 1 and c["Frag"] == 1, (c["IDSW"], c["Frag"])
        ap = c["AP_all"]
        # 3D-IoUs: track2=0.50 (ap[0]), track1=2/3 (ap[3]=0.65), track3=0.75 (ap[5]), track4=9/11 (ap[6]=0.80)
        assert ap[0] > ap[1] == ap[3] > ap[4] == ap[5] > ap[6] > ap[7] == 0.0, ap
        assert abs(c["TrackAP50"] - ap[0]) < 1e-12
        assert abs(c["TrackAP75"] - ap[5]) < 1e-12

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "frequency_buckets_rcf",
    "Three classes with rare ('r'), common ('c'), and frequent ('f') buckets producing distinct TrackAPr/c/f.",
)
def _():
    videos = [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}]
    images = [{"id": 1, "video_id": 1, "frame_index": 0}, {"id": 2, "video_id": 1, "frame_index": 1}]
    cats = [
        {"id": 1, "name": "rare_cls", "frequency": "r"},
        {"id": 2, "name": "common_cls", "frequency": "c"},
        {"id": 3, "name": "freq_cls", "frequency": "f"},
    ]
    gt_anns = [
        # rare_cls: exact match -> AP = 1.0
        gt_box(1, 1, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 2, 1, 1, 1, [0, 0, 10, 10]),
        # common_cls: shifted 10x10 by (2,0) -> IoU = 2/3 -> AP=1.0 for thr <= 0.65 (4/10 thresholds -> 0.4)
        gt_box(3, 1, 1, 2, 2, [30, 0, 10, 10]),
        gt_box(4, 2, 1, 2, 2, [30, 0, 10, 10]),
        # freq_cls: missed completely -> AP = 0.0
        gt_box(5, 1, 1, 3, 3, [60, 0, 10, 10]),
        gt_box(6, 2, 1, 3, 3, [60, 0, 10, 10]),
    ]
    pred = [
        dt_box(1, 1, 10, 1, [0, 0, 10, 10], 0.9),
        dt_box(2, 1, 10, 1, [0, 0, 10, 10], 0.9),
        dt_box(1, 1, 20, 2, [32, 0, 10, 10], 0.9),
        dt_box(2, 1, 20, 2, [32, 0, 10, 10], 0.9),
    ]

    def check(exp):
        c = exp["combined_cls_av"]
        assert abs(c["TrackAPr"] - 1.0) < 1e-12, c["TrackAPr"]
        assert abs(c["TrackAPc"] - 0.4) < 1e-12, c["TrackAPc"]
        assert c["TrackAPf"] == 0.0, c["TrackAPf"]
        assert abs(c["TrackAP"] - (1.0 + 0.4 + 0.0) / 3.0) < 1e-12, c["TrackAP"]

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "max_detections_and_score_ranking",
    (
        "Per-image MAX_DETECTIONS=300 cap drops the 301st det; "
        "mean track score beats max; stable insertion-order tie-break."
    ),
)
def _():
    videos = [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}]
    images = [{"id": 1, "video_id": 1, "frame_index": 0}, {"id": 2, "video_id": 1, "frame_index": 1}]
    cats = [{"id": 1, "name": "mean_cls"}, {"id": 2, "name": "tie_cls"}]
    gt_anns = [
        gt_box(1, 1, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 2, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(3, 1, 1, 2, 2, [30, 0, 10, 10]),
        gt_box(4, 2, 1, 2, 2, [30, 0, 10, 10]),
    ]
    pred = [
        # Class 1 (mean_cls): TP has (0.9, 0.1) -> mean=0.50 (max=0.90); FP has 0.60 -> FP ranks first!
        dt_box(1, 1, 10, 1, [0, 0, 10, 10], 0.90),
        dt_box(2, 1, 10, 1, [0, 0, 10, 10], 0.10),
        dt_box(1, 1, 11, 1, [100, 0, 10, 10], 0.60),
        # Class 2 (tie_cls): TP (inserted first) and FP both have mean=0.50 -> TP wins tie!
        dt_box(1, 1, 20, 2, [30, 0, 10, 10], 0.50),
        dt_box(2, 1, 20, 2, [30, 0, 10, 10], 0.50),
        dt_box(1, 1, 21, 2, [200, 0, 10, 10], 0.50),
    ]
    # Add 296 extra FP detections on image 1 (total on image 1: 4 + 296 + 1 = 301).
    # The lowest-scoring det (track 999, score 0.01) MUST be dropped by MAX_DETECTIONS=300.
    for i in range(296):
        pred.append(dt_box(1, 1, 100 + i, 1, [300 + (i % 20) * 12, 100 + (i // 20) * 12, 10, 10], 0.20 + i * 1e-4))
    pred.append(dt_box(1, 1, 999, 1, [900, 900, 10, 10], 0.01))
    assert sum(1 for p in pred if p["image_id"] == 1) == 301

    def check(exp):
        m = exp["per_class"]["mean_cls"]
        t = exp["per_class"]["tie_cls"]
        # 296 + 1 (track 11) FP kept; track 999 (0.01) dropped by MAX_DETECTIONS=300!
        assert m["CLR_FP"] == 297, m["CLR_FP"]
        assert abs(m["TrackAP50"] - 0.5) < 1e-12, m["TrackAP50"]  # mean=0.5 loses to 0.6; max=0.9 would beat it
        assert abs(t["TrackAP50"] - 1.0) < 1e-12, t["TrackAP50"]  # TP-first tie break
        # Confirm unlimited max_detections would have kept track 999 (CLR_FP = 298)
        assert exp["_unlimited_mean_fp"] == 298, exp["_unlimited_mean_fp"]

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "burst_mask_3d_iou",
    (
        "BURST RLE mask 3D trajectory IoU across 2 videos and 2 classes "
        "(L-shaped masks separating mask IoU from bbox IoU)."
    ),
    geometry="mask",
)
def _():
    h, w = 20, 20
    # L-shape vs mirrored L-shape inside the SAME 8x8 bbox [0:8, 0:8]:
    #   bbox IoU = 1.0, mask IoU = 8/48 = 1/6 (below 0.5!)
    gt_l = rle_coords(h, w, [(y, x) for y in range(8) for x in range(8) if y < 2 or x < 2])  # 28 px
    dt_l_opp = rle_coords(h, w, [(y, x) for y in range(8) for x in range(8) if y >= 6 or x >= 6])  # 28 px, 8 px overlap
    dt_l_good = rle_coords(h, w, [(y, x) for y in range(8) for x in range(8) if y < 2 or x < 3])  # 34 px, 28/34=0.8235

    m_dog = rle_rect(h, w, 10, 10, 18, 18)  # 64 px
    m_dog_part = rle_rect(h, w, 10, 10, 18, 16)  # 48 px -> 48/64 = 0.75
    m_fp = rle_rect(h, w, 10, 0, 16, 6)  # 36 px

    # Verify mask IoU truly diverges from bbox IoU
    bbox_iou_l = mask_utils.iou([box_from_rle(gt_l)], [box_from_rle(dt_l_opp)], [0])[0, 0]
    mask_iou_l = mask_utils.iou([rle_to_pycoco(gt_l)], [rle_to_pycoco(dt_l_opp)], [0])[0, 0]
    assert bbox_iou_l == 1.0 and mask_iou_l < 0.25, (bbox_iou_l, mask_iou_l)

    videos = [
        {"id": 1, "name": "burst/v1", "neg_category_ids": [2], "not_exhaustive_category_ids": []},
        {"id": 2, "name": "burst/v2", "neg_category_ids": [], "not_exhaustive_category_ids": []},
    ]
    images = [
        {"id": 11, "video_id": 1, "frame_index": 0, "height": h, "width": w},
        {"id": 12, "video_id": 1, "frame_index": 1, "height": h, "width": w},
        {"id": 21, "video_id": 2, "frame_index": 0, "height": h, "width": w},
        {"id": 22, "video_id": 2, "frame_index": 1, "height": h, "width": w},
    ]
    cats = [{"id": 1, "name": "cat", "frequency": "r"}, {"id": 2, "name": "dog", "frequency": "c"}]

    def gm(aid, iid, vid, tid, cid, seg):
        return {
            "id": aid,
            "image_id": iid,
            "video_id": vid,
            "track_id": tid,
            "category_id": cid,
            "bbox": box_from_rle(seg),
            "segmentation": seg,
        }

    def dm(iid, vid, tid, cid, seg, score):
        return {
            "image_id": iid,
            "video_id": vid,
            "track_id": tid,
            "category_id": cid,
            "bbox": box_from_rle(seg),
            "segmentation": seg,
            "score": float(score),
        }

    gt_anns = [
        # v1 cat: L-shape track 1 across 2 frames
        gm(1, 11, 1, 1, 1, gt_l),
        gm(2, 12, 1, 1, 1, gt_l),
        # v2 cat: L-shape track 2 across 2 frames
        gm(3, 21, 2, 2, 1, gt_l),
        gm(4, 22, 2, 2, 1, gt_l),
        # v2 dog: rect track 3 across 2 frames
        gm(5, 21, 2, 3, 2, m_dog),
        gm(6, 22, 2, 3, 2, m_dog),
    ]
    pred = [
        # v1 cat: opposite L-shape (bbox IoU=1.0, mask IoU=8/48=1/6 -> MISS!)
        dm(11, 1, 10, 1, dt_l_opp, 0.90),
        dm(12, 1, 10, 1, dt_l_opp, 0.90),
        # v1 dog: neg_category FP
        dm(11, 1, 11, 2, m_fp, 0.80),
        # v2 cat: good L-shape (mask IoU=28/34=0.8235 -> TP up to thr=0.80!)
        dm(21, 2, 20, 1, dt_l_good, 0.85),
        dm(22, 2, 20, 1, dt_l_good, 0.85),
        # v2 dog: partial rect (mask IoU=0.75 -> TP up to thr=0.75!)
        dm(21, 2, 21, 2, m_dog_part, 0.70),
        dm(22, 2, 21, 2, m_dog_part, 0.70),
    ]

    def check(exp):
        cat, dog = exp["per_class"]["cat"], exp["per_class"]["dog"]
        # v1 cat fails under mask IoU (even though bbox IoU is 1.0!)
        assert exp["per_sequence"]["burst-v1"]["cat"]["CLR_TP"] == 0, exp["per_sequence"]["burst-v1"]["cat"]
        assert exp["per_sequence"]["burst-v2"]["cat"]["CLR_TP"] == 2
        assert cat["AP_all"][0] < 0.55 and cat["AP_all"][6] > 0.0 and cat["AP_all"][7] == 0.0, cat["AP_all"]
        # dog has neg FP in v1 (score 0.80 > TP 0.70)
        assert dog["CLR_FP"] == 1 and abs(dog["TrackAP50"] - 0.5) < 1e-12, dog
        assert dog["AP_all"][5] == dog["AP_all"][0] and dog["AP_all"][6] == 0.0, dog["AP_all"]

    return make_gt(videos, images, cats, gt_anns), pred, check


@case(
    "empty_pred_and_multi_video_merge",
    "Empty prediction video, empty GT video, absent class in a video, and multi-video merge equivalence.",
)
def _():
    videos = [
        {"id": 1, "name": "v_empty_pred", "neg_category_ids": [], "not_exhaustive_category_ids": []},
        {"id": 2, "name": "v_normal", "neg_category_ids": [], "not_exhaustive_category_ids": []},
        {"id": 3, "name": "v_empty_gt", "neg_category_ids": [], "not_exhaustive_category_ids": []},
    ]
    images = [
        {"id": 11, "video_id": 1, "frame_index": 0},
        {"id": 12, "video_id": 1, "frame_index": 1},
        {"id": 21, "video_id": 2, "frame_index": 0},
        {"id": 22, "video_id": 2, "frame_index": 1},
        {"id": 31, "video_id": 3, "frame_index": 0},
    ]
    cats = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
    gt_anns = [
        gt_box(1, 11, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(2, 12, 1, 1, 1, [0, 0, 10, 10]),
        gt_box(3, 11, 1, 2, 2, [20, 0, 10, 10]),
        gt_box(4, 21, 2, 3, 1, [0, 0, 10, 10]),
        gt_box(5, 22, 2, 3, 1, [0, 0, 10, 10]),
    ]
    pred = [dt_box(21, 2, 10, 1, [0, 0, 10, 10], 0.9), dt_box(22, 2, 10, 1, [0, 0, 10, 10], 0.9)]

    def check(exp):
        cat, dog = exp["per_class"]["cat"], exp["per_class"]["dog"]
        assert dog["Dets"] == 0 and dog["CLR_FN"] == 1 and dog["TrackAP"] == 0.0, dog
        assert cat["CLR_TP"] == 2 and cat["CLR_FN"] == 2 and abs(cat["TrackAP50"] - 51.0 / 101.0) < 1e-12, cat
        assert exp["per_sequence"]["v_empty_gt"]["cat"]["Frames"] == 1
        assert exp["per_sequence"]["v_empty_gt"]["cat"]["CLR_Frames"] == 0

    return make_gt(videos, images, cats, gt_anns), pred, check


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def build_error_cases():
    base_v = [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}]
    base_i = [{"id": 1, "video_id": 1, "frame_index": 0}]
    base_c = [{"id": 1, "name": "cat"}]
    ok_gt = make_gt(base_v, base_i, base_c, [gt_box(1, 1, 1, 1, 1, [0, 0, 10, 10])])
    ok_pred = [dt_box(1, 1, 10, 1, [0, 0, 10, 10], 0.9)]

    cases = [
        (
            "dup_pred_id_same_frame",
            ok_gt,
            [dt_box(1, 1, 10, 1, [0, 0, 10, 10], 0.9), dt_box(1, 1, 10, 1, [20, 0, 10, 10], 0.8)],
            None,
        ),
        (
            "dup_gt_id_same_frame",
            make_gt(
                base_v, base_i, base_c, [gt_box(1, 1, 1, 1, 1, [0, 0, 10, 10]), gt_box(2, 1, 1, 1, 1, [20, 0, 10, 10])]
            ),
            ok_pred,
            None,
        ),
        (
            "missing_neg_category_ids",
            {
                "videos": [{"id": 1, "name": "v1", "not_exhaustive_category_ids": []}],
                "images": base_i,
                "categories": base_c,
                "tracks": [],
                "annotations": [],
            },
            [],
            None,
        ),
        ("invalid_class_to_eval", ok_gt, ok_pred, ["nonexistent"]),
        (
            "empty_gt_annotations",
            {"videos": base_v, "images": base_i, "categories": base_c, "tracks": [], "annotations": []},
            [],
            None,
        ),
        (
            "pred_missing_score",
            ok_gt,
            [{"image_id": 1, "video_id": 1, "track_id": 10, "category_id": 1, "bbox": [0, 0, 10, 10]}],
            None,
        ),
    ]
    out = []
    for name, gt_j, pr_j, classes in cases:
        try:
            run_trackeval_tao(gt_j, pr_j, classes=classes)
        except Exception as e:  # noqa: BLE001 - recording TrackEval's exception is the point
            err = f"{type(e).__name__}: {e}"
        else:
            raise AssertionError(f"TrackEval unexpectedly accepted error case {name}")
        out.append({"name": name, "gt": gt_j, "pred": pr_j, "trackeval_error": err})
    return out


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
        if geometry == "box":
            res, class_list, seq_list = run_trackeval_tao(gt_json, pred_json, max_detections=MAX_DETECTIONS)
            oracle_source = "trackeval_tao"
        elif geometry == "mask":
            res, class_list, seq_list = run_burst_mask_oracle(gt_json, pred_json, max_detections=MAX_DETECTIONS)
            oracle_source = "trackeval_metrics_pycocotools_mask"
        else:
            raise ValueError(geometry)

        per_class = {c: flatten(res["COMBINED_SEQ"][c], include_trackmap=True) for c in class_list}
        comb_cls = flatten(res["COMBINED_SEQ"]["cls_comb_cls_av"], include_trackmap=True)
        comb_det = flatten(res["COMBINED_SEQ"]["cls_comb_det_av"], include_trackmap=True)
        add_frequency_buckets(comb_cls, per_class, gt_json["categories"])
        add_frequency_buckets(comb_det, per_class, gt_json["categories"])
        per_seq = {s: {c: flatten(res[s][c], include_trackmap=False) for c in class_list} for s in sorted(seq_list)}

        exp = {
            "combined_cls_av": comb_cls,
            "combined_det_av": comb_det,
            "per_class": per_class,
            "per_sequence": per_seq,
        }
        if name == "max_detections_and_score_ranking":
            unlim_res, _, _ = run_trackeval_tao(gt_json, pred_json, max_detections=0)
            exp["_unlimited_mean_fp"] = int(unlim_res["COMBINED_SEQ"]["mean_cls"]["CLEAR"]["CLR_FP"])
        check(exp)
        exp.pop("_unlimited_mean_fp", None)
        cases[name] = {
            "description": description,
            "geometry": geometry,
            "max_detections": MAX_DETECTIONS,
            "oracle_source": oracle_source,
            "gt": gt_json,
            "pred": pred_json,
            **exp,
        }
        print(
            f"{name:36s} [{geometry:4s}]  HOTA {np.mean(comb_cls['HOTA']):.4f}  "
            f"MOTA {comb_cls['MOTA']:+.4f}  IDF1 {comb_cls['IDF1']:.4f}  "
            f"TrackAP {comb_cls['TrackAP']:.4f}  AP50 {comb_cls['TrackAP50']:.4f}  "
            f"CLR_Frames {comb_cls['CLR_Frames']:2d}"
        )

    errors = build_error_cases()
    for e in errors:
        print(f"error {e['name']:30s} {e['trackeval_error'][:80]}")

    payload = {
        "trackeval_commit": TRACKEVAL_COMMIT,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pycocotools_version": distribution("pycocotools").version,
        "benchmark": "TAO",
        "alphas": ALPHAS,
        "trackmap_iou_thresholds": TRACKMAP_IOU_THRESHOLDS,
        "eps": EPS,
        "cases": cases,
        "error_cases": errors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(_dump(payload) + "\n")
    print(f"wrote {len(cases)} cases and {len(errors)} error cases to {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
