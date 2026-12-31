"""YouTube-VIS tracking parity: hotcoco vs TrackEval YouTubeVIS & TrackMAP.

The fixture (`fixtures/ytvis_expected.json`) holds synthetic YouTube-VIS
(`segm` and `bbox`) sequences and what TrackEval `12c8791` computed for them
under numpy 1.23.5, scipy 1.15.3, and pycocotools 2.0.11;
`scripts/gen_ytvis_fixtures.py` regenerates it (`just gen-ytvis-fixtures`).
See `plans/YTVIS-ORACLE-NOTES.md` for TrackEval's `YouTubeVIS` quirks
(uncompressed RLE GT requirement, `global_tid_counter = 0` double-match bug)
and protocol differences against official `youtubevis` (`ytvosapi`).

Every fixture case is verified through three Python YouTube-VIS input paths:

- `io.load_ytvis(gt_json)` / `io.load_ytvis_predictions(pred_json, gt=gt)`
  -> `TrackingEval("YouTubeVIS", geometry=...).update_dataset(gt, pred)`
- `io.load_ytvis(gt_json)` / `io.load_ytvis_predictions(pred_json)` (`gt=None`)
  -> `TrackingEval("YouTubeVIS", geometry=...).update_dataset(gt, pred)`
- Per-sequence `TrackingEval("YouTubeVIS", geometry=...).update_sequence(seq, seq_pred)`
  combined via `.merge()`.

    uv run pytest tests/test_parity_ytvis.py -v
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from helpers import FIXTURES_DIR, TRACKEVAL_CURVE_MEANS, curve_lists, trackeval_mismatches, trackeval_scalars_and_curves
from hotcoco import Masks, Predictions, io
from hotcoco.tracking import TrackingEval

FIXTURE = json.loads((FIXTURES_DIR / "ytvis_expected.json").read_text())
CASES = FIXTURE["cases"]
CASE_NAMES = list(CASES)

CURVE_FIELDS = (*TRACKEVAL_CURVE_MEANS, "HOTA_TP", "HOTA_FN", "HOTA_FP")
TRACKMAP_SUMMARY_KEYS = (
    "TrackAP",
    "TrackAP50",
    "TrackAP75",
    "TrackAPs",
    "TrackAPm",
    "TrackAPl",
    "TrackAR1",
    "TrackAR10",
)

METRIC_NAMES = (
    "HOTA",
    "DetA",
    "AssA",
    "DetRe",
    "DetPr",
    "AssRe",
    "AssPr",
    "LocA",
    "OWTA",
    "HOTA(0)",
    "LocA(0)",
    "HOTALocA(0)",
    "MOTA",
    "MOTP",
    "MODA",
    "CLR_Re",
    "CLR_Pr",
    "MTR",
    "PTR",
    "MLR",
    "sMOTA",
    "CLR_F1",
    "FP_per_frame",
    "MOTAL",
    "MOTP_sum",
    "IDTP",
    "IDFN",
    "IDFP",
    "IDF1",
    "IDR",
    "IDP",
    "IDSW",
    "MT",
    "PT",
    "ML",
    "Frag",
    "CLR_TP",
    "CLR_FN",
    "CLR_FP",
    "CLR_Frames",
    "Dets",
    "GT_Dets",
    "IDs",
    "GT_IDs",
)

EXPECTED_CASES = {
    "segm_multi_video_multi_class",
    "segm_area_ranges_iscrowd_and_empty_class",
    "segm_ar1_ar10_and_empty_videos",
    "bbox_multi_video_multi_class",
    "bbox_ar1_ar10_and_score_tie",
}


def _write_ytvis_case(tmp_path, case):
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    gt_path.write_text(json.dumps(case["gt"]))
    pred_path.write_text(json.dumps(case["pred"]))
    return gt_path, pred_path


def _empty_predictions(geometry: str) -> Predictions:
    if geometry == "mask":
        return Predictions(labels=[], masks=Masks.from_rle([]), track_ids=[], frame_ids=[], scores=[])
    return Predictions(labels=[], xywh=[], track_ids=[], frame_ids=[], scores=[])


def _eval_case(tmp_path, case, feed):
    gt_path, pred_path = _write_ytvis_case(tmp_path, case)
    geometry = case["geometry"]
    gt = io.load_ytvis(gt_path)

    if feed == "dataset":
        pred = io.load_ytvis_predictions(pred_path, gt=gt)
        ev = TrackingEval("YouTubeVIS", geometry=geometry)
        ev.update_dataset(gt, pred)
        return ev

    if feed == "dataset_no_gt":
        pred = io.load_ytvis_predictions(pred_path)
        ev = TrackingEval("YouTubeVIS", geometry=geometry)
        ev.update_dataset(gt, pred)
        return ev

    if feed == "sequence_merge":
        pred = io.load_ytvis_predictions(pred_path, gt=gt)
        ev = TrackingEval("YouTubeVIS", geometry=geometry)
        seq_names = pred.sequence_names or []
        for seq in gt.sequences:
            mask = [name == seq.name for name in seq_names]
            seq_pred = pred.filter(mask) if any(mask) else _empty_predictions(geometry)
            shard = TrackingEval("YouTubeVIS", geometry=geometry)
            shard.update_sequence(seq, seq_pred)
            ev.merge(shard)
        return ev

    raise ValueError(f"unknown feed path: {feed}")


@pytest.mark.parametrize("feed", ["dataset", "dataset_no_gt", "sequence_merge"])
@pytest.mark.parametrize("case_name", CASE_NAMES)
def test_matches_trackeval_ytvis_on_every_field(tmp_path, case_name, feed):
    case = CASES[case_name]
    ev = _eval_case(tmp_path, case, feed)
    report = ev.compute()

    assert report.task == "tracking"
    assert report.provenance == "parity_verified"
    assert report.deviations == []
    assert sorted(report.per_class) == sorted(case["per_class"])

    combined_scalars = dict(report.metrics)
    combined_curves = curve_lists(report.curves)
    assert combined_curves["alphas"] == FIXTURE["alphas"]
    assert set(METRIC_NAMES) <= set(combined_scalars)
    assert set(TRACKMAP_SUMMARY_KEYS) <= set(combined_scalars)
    assert set(CURVE_FIELDS) <= set(combined_curves)

    found = trackeval_mismatches(
        "combined", combined_scalars, combined_curves, case["combined_cls_av"], none_for=TRACKMAP_SUMMARY_KEYS
    )

    for cls_name, want_cls in case["per_class"].items():
        got_cls = dict(report.per_class[cls_name])
        assert set(METRIC_NAMES) <= set(got_cls)
        found += trackeval_mismatches(
            f"per_class[{cls_name!r}]", got_cls, None, want_cls, omit_for=TRACKMAP_SUMMARY_KEYS
        )

    rendered = str(report)
    assert "TrackMAP" in rendered
    assert "TrackAP" in rendered

    assert sorted(report.per_group) == sorted(case["per_sequence"])
    single_class = len(case["per_class"]) == 1
    for seq_name, per_cls_seq in case["per_sequence"].items():
        expected_frames = max(v["Frames"] for v in per_cls_seq.values())
        assert report.per_group[seq_name]["Frames"] == expected_frames, seq_name
        seq_curves = curve_lists(ev.sequence_curves(seq_name))
        assert seq_curves["alphas"] == FIXTURE["alphas"], seq_name
        if single_class:
            (only_cls,) = case["per_class"]
            found += trackeval_mismatches(
                f"per_group[{seq_name!r}]",
                dict(report.per_group[seq_name]),
                seq_curves,
                per_cls_seq[only_cls],
                skip=TRACKMAP_SUMMARY_KEYS,
            )

    assert not found, "\n".join(found)


def test_ytvis_mismatches_can_fail():
    """Guard check: the comparator must flag TrackAP, TrackAPs, TrackAR1, FP, sentinel, and curve regressions."""

    def found(scalars, curves, want):
        return trackeval_mismatches("c", scalars, curves, want, none_for=TRACKMAP_SUMMARY_KEYS)

    def exact(want):
        return trackeval_scalars_and_curves(want, FIXTURE["alphas"], none_for=TRACKMAP_SUMMARY_KEYS)

    want = CASES["segm_area_ranges_iscrowd_and_empty_class"]["combined_cls_av"]
    scalars, curves = exact(want)
    assert found(scalars, curves, want) == []

    # 1. TrackAP / TrackAP50 / TrackAPs / TrackAR1 off by 1 ulp.
    for key in ("TrackAP", "TrackAP50", "TrackAPs", "TrackAR1"):
        val = scalars[key]
        assert val is not None
        bumped = {**scalars, key: float(np.nextafter(val, 2.0))}
        assert any(key in m for m in found(bumped, curves, want))

    # 2. CLR_FP off by 1.
    dropped_fp = {**scalars, "CLR_FP": scalars["CLR_FP"] - 1.0}
    assert any("CLR_FP" in m for m in found(dropped_fp, curves, want))

    # 3. HOTA curve off by 1 ulp.
    bumped_hota = {**curves, "HOTA": [*curves["HOTA"][:-1], float(np.nextafter(curves["HOTA"][-1], 2.0))]}
    assert any("HOTA" in m for m in found(scalars, bumped_hota, want))

    # 4. Uncomputed -1.0 sentinel passed as -1.0 instead of None in Report.metrics.
    want_uncomp = CASES["segm_multi_video_multi_class"]["combined_cls_av"]
    assert want_uncomp["TrackAPm"] == -1.0
    uncomp_scalars, uncomp_curves = exact(want_uncomp)
    assert found(uncomp_scalars, uncomp_curves, want_uncomp) == []
    bad_sentinel = {**uncomp_scalars, "TrackAPm": -1.0}
    assert any("TrackAPm" in m for m in found(bad_sentinel, uncomp_curves, want_uncomp))

    # 5. Per-class HOTA scalar mean checked even when curves=None.
    per_cls_scalars = {k: v for k, v in uncomp_scalars.items() if k != "TrackAPm"}
    bumped_cls_hota = {**per_cls_scalars, "HOTA": float(np.nextafter(per_cls_scalars["HOTA"], 2.0))}
    assert any(
        "scalar HOTA" in m
        for m in trackeval_mismatches("per_class", bumped_cls_hota, None, want_uncomp, omit_for=TRACKMAP_SUMMARY_KEYS)
    )

    # 6. Raw -1.0 in per_class fails when omit_for expects the key to be omitted.
    raw_neg_cls = {**per_cls_scalars, "TrackAPm": -1.0}
    assert any(
        "TrackAPm" in m
        for m in trackeval_mismatches("per_class", raw_neg_cls, None, want_uncomp, omit_for=TRACKMAP_SUMMARY_KEYS)
    )


def test_the_fixture_is_whole_and_trackevals():
    """Verify pinned TrackEval commit, shapes, and case registry."""
    assert FIXTURE["trackeval_commit"].startswith("12c8791")
    assert FIXTURE["benchmark"] == "YouTubeVIS"
    assert FIXTURE["eps"] == sys.float_info.epsilon
    assert len(FIXTURE["alphas"]) == 19
    assert len(FIXTURE["trackmap_iou_thresholds"]) == 10
    assert set(CASES) == EXPECTED_CASES


def test_ytvis_compressed_rle_and_polygon_gt_match_uncompressed(tmp_path):
    """hotcoco supports compressed RLE and polygon GT segmentations (both crash TrackEval's
    YouTubeVIS loader) and produces identical reports to uncompressed RLEs."""
    from pycocotools import mask as coco_mask

    base = json.loads(json.dumps(CASES["segm_area_ranges_iscrowd_and_empty_class"]))
    gt_uncomp = base["gt"]
    pred_json = base["pred"]

    # Convert rectangular uncompressed RLEs to compressed RLEs and to exact box polygons.
    gt_comp = json.loads(json.dumps(gt_uncomp))
    gt_poly = json.loads(json.dumps(gt_uncomp))
    for ann_c, ann_p in zip(gt_comp["annotations"], gt_poly["annotations"]):
        for idx, seg in enumerate(ann_c["segmentations"]):
            if seg is None:
                continue
            h, w = seg["size"]
            rle = coco_mask.frPyObjects(seg, h, w)
            ann_c["segmentations"][idx] = {"size": [h, w], "counts": rle["counts"].decode("utf-8")}
            x, y, bw, bh = coco_mask.toBbox(rle).tolist()
            ann_p["segmentations"][idx] = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]

    def _run(tag, gt_obj):
        gp = tmp_path / f"{tag}_gt.json"
        pp = tmp_path / f"{tag}_pred.json"
        gp.write_text(json.dumps(gt_obj))
        pp.write_text(json.dumps(pred_json))
        gt = io.load_ytvis(gp)
        pred = io.load_ytvis_predictions(pp, gt=gt)
        ev = TrackingEval("YouTubeVIS")
        ev.update_dataset(gt, pred)
        return ev.compute().to_dict()

    ref = _run("uncomp", gt_uncomp)
    assert _run("comp", gt_comp) == ref
    assert _run("poly", gt_poly) == ref


def test_ytvis_bug_free_track_id_zero_matching(tmp_path):
    """Unlike TrackEval's `global_tid_counter = 0` (`gt_m > 0`) bug which lets a second DT
    double-match GT track 0 and report AR = 2.0, hotcoco matches each GT track at most once."""
    h, w = 16, 16
    gt_obj = {
        "videos": [{"id": 1, "width": w, "height": h, "file_names": ["v1/0.jpg", "v1/1.jpg"]}],
        "categories": [{"id": 1, "name": "cat"}],
        "annotations": [
            {
                "id": 1,
                "video_id": 1,
                "category_id": 1,
                "iscrowd": 0,
                "height": h,
                "width": w,
                "bboxes": [[0, 0, 8, 8], [0, 0, 8, 8]],
                "areas": [64.0, 64.0],
            }
        ],
    }
    pred_obj = [
        {"video_id": 1, "category_id": 1, "score": 0.9, "bboxes": [[0, 0, 8, 8], [0, 0, 8, 8]]},
        {"video_id": 1, "category_id": 1, "score": 0.8, "bboxes": [[0, 0, 8, 8], [0, 0, 8, 8]]},
    ]
    gp = tmp_path / "gt.json"
    pp = tmp_path / "pred.json"
    gp.write_text(json.dumps(gt_obj))
    pp.write_text(json.dumps(pred_obj))

    gt = io.load_ytvis(gp)
    pred = io.load_ytvis_predictions(pp, gt=gt)
    ev = TrackingEval("YouTubeVIS", geometry="box")
    ev.update_dataset(gt, pred)
    report = ev.compute()

    assert report.metrics["TrackAR1"] == pytest.approx(1.0)
    assert report.metrics["TrackAR10"] == pytest.approx(1.0)
    assert report.metrics["TrackAP"] == pytest.approx(1.0)
    assert report.metrics["CLR_FP"] == 2


def test_ytvis_benchmark_aliases_geometry_and_params(tmp_path):
    """Benchmark spelling aliases, default mask geometry, segm/bbox aliases, and video length fallback."""
    gt_obj = {
        "videos": [{"id": 7, "name": "custom_seq", "width": 20, "height": 20, "length": 2}],
        "categories": [{"id": 1, "name": "cat"}],
        "annotations": [
            {
                "id": 1,
                "video_id": 7,
                "category_id": 1,
                "iscrowd": 0,
                "bboxes": [[0, 0, 10, 10], [0, 0, 10, 10]],
                "segmentations": [[[0, 0, 10, 0, 10, 10, 0, 10]], [[0, 0, 10, 0, 10, 10, 0, 10]]],
            }
        ],
    }
    pred_obj = [
        {
            "video_id": 7,
            "category_id": 1,
            "score": 0.9,
            "bboxes": [[0, 0, 10, 10], [0, 0, 10, 10]],
            "segmentations": [[[0, 0, 10, 0, 10, 10, 0, 10]], [[0, 0, 10, 0, 10, 10, 0, 10]]],
        }
    ]
    gp = tmp_path / "gt.json"
    pp = tmp_path / "pred.json"
    gp.write_text(json.dumps(gt_obj))
    pp.write_text(json.dumps(pred_obj))

    gt = io.load_ytvis(gp)
    pred = io.load_ytvis_predictions(pp, gt=gt)
    assert gt.sequences[0].name == "custom_seq"
    assert gt.sequences[0].num_frames == 2

    for alias in ("YouTubeVIS", "youtube_vis", "youtube-vis", "ytvis"):
        ev = TrackingEval(alias)
        assert ev.benchmark == "YouTubeVIS"
        assert ev.geometry == "mask"
        ev.update_dataset(gt, pred)
        rep = ev.compute()
        assert rep.params["benchmark"] == "YouTubeVIS"
        assert rep.params["geometry"] == "mask"

    ev_segm = TrackingEval("YouTubeVIS", geometry="segm")
    assert ev_segm.geometry == "mask"

    ev_box = TrackingEval("YouTubeVIS", geometry="bbox")
    assert ev_box.geometry == "box"
    ev_box.update_dataset(gt, pred)
    rep_box = ev_box.compute()
    assert rep_box.params["geometry"] == "box"
    assert rep_box.provenance == "parity_verified"
    assert rep_box.metrics["TrackAP50"] == pytest.approx(1.0)


def test_ytvis_box_geometry_refuses_a_mask_only_dataset(tmp_path):
    """A box run needs a bboxes column; it never derives boxes from masks."""
    case = CASES["segm_ar1_ar10_and_empty_videos"]
    gt_obj = json.loads(json.dumps(case["gt"]))
    for ann in gt_obj["annotations"]:
        ann.pop("bboxes", None)
    gp = tmp_path / "mask_only_gt.json"
    pp = tmp_path / "mask_only_pred.json"
    gp.write_text(json.dumps(gt_obj))
    pp.write_text(json.dumps(case["pred"]))
    gt = io.load_ytvis(gp)
    pred = io.load_ytvis_predictions(pp, gt=gt)
    with pytest.raises(ValueError):
        TrackingEval("YouTubeVIS", geometry="box").update_dataset(gt, pred)


def test_polygon_without_canvas_size_errors_in_tao_and_ytvis(tmp_path):
    """Polygon segmentations without image/video width and height raise ValueError instead of scoring 0."""
    poly = [[0, 0, 10, 0, 10, 10, 0, 10]]

    # YouTube-VIS GT
    yt_gt = tmp_path / "yt_gt.json"
    yt_gt.write_text(
        json.dumps(
            {
                "videos": [{"id": 1, "length": 1}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [{"id": 1, "video_id": 1, "category_id": 1, "segmentations": [poly]}],
            }
        )
    )
    with pytest.raises(ValueError, match="width and height"):
        io.load_ytvis(yt_gt)

    # YouTube-VIS predictions (gt=None)
    yt_pred = tmp_path / "yt_pred.json"
    yt_pred.write_text(json.dumps([{"video_id": 1, "category_id": 1, "score": 0.9, "segmentations": [poly]}]))
    with pytest.raises(ValueError, match="width and height"):
        io.load_ytvis_predictions(yt_pred)

    # TAO GT
    tao_gt = tmp_path / "tao_gt.json"
    tao_gt.write_text(
        json.dumps(
            {
                "videos": [{"id": 1, "name": "v1"}],
                "images": [{"id": 1, "video_id": 1, "frame_index": 0}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "track_id": 1, "segmentation": poly}],
            }
        )
    )
    with pytest.raises(ValueError, match="width and height"):
        io.load_tao(tao_gt)

    # TAO predictions (gt=None)
    tao_pred = tmp_path / "tao_pred.json"
    tao_pred.write_text(
        json.dumps([{"image_id": 1, "category_id": 1, "track_id": 1, "score": 0.9, "segmentation": poly}])
    )
    with pytest.raises(ValueError, match="width and height"):
        io.load_tao_predictions(tao_pred)


def test_ytvis_empty_polygon_segmentation_skipped_like_null(tmp_path):
    """Empty [] segmentation entries are skipped like null, matching TrackEval's `if seg:` check."""
    poly = [[0, 0, 10, 0, 10, 10, 0, 10]]
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    gt_path.write_text(
        json.dumps(
            {
                "videos": [{"id": 1, "width": 20, "height": 20, "length": 2}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [{"id": 1, "video_id": 1, "category_id": 1, "segmentations": [poly, []]}],
            }
        )
    )
    pred_path.write_text(json.dumps([{"video_id": 1, "category_id": 1, "score": 0.9, "segmentations": [poly, []]}]))
    gt = io.load_ytvis(gt_path)
    pred = io.load_ytvis_predictions(pred_path, gt=gt)
    ev = TrackingEval("YouTubeVIS", geometry="mask")
    ev.update_dataset(gt, pred)
    rep = ev.compute()
    assert rep.metrics["HOTA"] == pytest.approx(1.0)
    assert rep.metrics["TrackAP50"] == pytest.approx(1.0)
    assert rep.metrics["CLR_FP"] == 0.0
    assert rep.metrics["Dets"] == 1.0
    assert rep.metrics["GT_Dets"] == 1.0
