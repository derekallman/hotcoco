"""Native tracking evaluation tests: Seam 1, MOTS, multi-class, and hotcoco.io.

Covers:
- `TrackingEval("MOTS")`, `geometry="mask"`, `geometry="bbox"`, and MOTS-as-bbox
- `hotcoco.io.load_mot` / `load_mot_predictions` parity against TrackEval across
  MOT15, MOT16, MOT17, MOT20, and `benchmark=None`
- `update_dataset` (parallel) == `update_sequence` (sequential) == `update_folders`
- Multi-class `per_class`, macro-averaged rates, summed counts, duplicate-name
  `DatasetWarning` disambiguation, and `Extension` provenance
- Cross-class shard `merge()`, `pickle` round-trip, and atomic `update_dataset`
  deterministic first-sequence error reporting
"""

from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pytest
from helpers import FIXTURES_DIR
from hotcoco import Annotations, Dataset, DatasetWarning, Masks, Predictions, ReferenceDeviationWarning, Sequence, io
from hotcoco.tracking import TrackingEval

MOT_FIXTURE = json.loads((FIXTURES_DIR / "trackeval_expected.json").read_text())
MOT_CASES = {c["name"]: c for c in MOT_FIXTURE["cases"]}
MOTS_FIXTURE = json.loads((FIXTURES_DIR / "mots_expected.json").read_text())
MOTS_CASES = MOTS_FIXTURE["cases"]


def _write_mot_folders(root, case):
    gt_root, pred_root = root / "gt", root / "pred"
    pred_root.mkdir(parents=True)
    for s in case["sequences"]:
        (gt_root / s["name"] / "gt").mkdir(parents=True)
        (gt_root / s["name"] / "gt" / "gt.txt").write_text(
            "".join(",".join(repr(v) for v in row) + "\n" for row in s["gt"])
        )
        (gt_root / s["name"] / "seqinfo.ini").write_text(
            f"[Sequence]\nname={s['name']}\nframeRate=30\nseqLength={s['num_frames']}\n"
        )
        (pred_root / f"{s['name']}.txt").write_text("".join(",".join(repr(v) for v in row) + "\n" for row in s["pred"]))
    return gt_root, pred_root


def _write_mots_folders(root, case):
    gt_root, pred_root = root / "gt", root / "pred"
    pred_root.mkdir(parents=True)
    for seq, length in case["seq_lengths"].items():
        (gt_root / seq / "gt").mkdir(parents=True)
        (gt_root / seq / "seqinfo.ini").write_text(f"[Sequence]\nname={seq}\nseqLength={length}\n")
        gt_lines = case["gt_rows"][seq]
        (gt_root / seq / "gt" / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""))
        pred_lines = case["pred_rows"][seq]
        (pred_root / f"{seq}.txt").write_text("\n".join(pred_lines) + ("\n" if pred_lines else ""))
    return gt_root, pred_root


def _rect_mask(h, w, y0, x0, y1, x1):
    m = np.zeros((1, h, w), dtype=bool)
    m[0, y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------------------
# Geometry configuration and MOTS-as-bbox
# ---------------------------------------------------------------------------


def test_geometry_defaults_and_aliases():
    assert TrackingEval().geometry == "box"
    assert TrackingEval("MOT17").geometry == "box"
    assert TrackingEval("MOTS").geometry == "mask"
    assert TrackingEval(geometry="bbox").geometry == "box"
    assert TrackingEval(geometry="segm").geometry == "mask"

    ev_mots_box = TrackingEval("MOTS", geometry="bbox")
    assert ev_mots_box.benchmark == "MOTS" and ev_mots_box.geometry == "box"


def test_mots_with_bbox_geometry_derives_boxes_and_marks_extension(tmp_path):
    case = MOTS_CASES["multi_sequence_combined"]
    gt_root, pred_root = _write_mots_folders(tmp_path, case)

    ev_folders = TrackingEval("MOTS", geometry="box")
    ev_folders.update_folders(gt_root, pred_root)
    with pytest.warns(ReferenceDeviationWarning, match="bounding-box geometry derived from masks"):
        rep_folders = ev_folders.compute()

    gt = io.load_mots(gt_root)
    pred = io.load_mots_predictions(pred_root, gt=gt)
    ev_ds = TrackingEval("MOTS", geometry="bbox")
    ev_ds.update_dataset(gt, pred)
    with pytest.warns(ReferenceDeviationWarning, match="bounding-box geometry derived from masks"):
        rep_ds = ev_ds.compute()

    assert rep_folders.provenance == "extension"
    assert rep_ds.provenance == "extension"
    assert rep_folders.to_dict() == rep_ds.to_dict()
    assert rep_ds.params["geometry"] == "box"


def test_mot17_with_mask_geometry_marks_extension():
    m = _rect_mask(12, 12, 2, 2, 6, 6)
    seq = Sequence(
        Annotations(labels=[1], masks=m, track_ids=[1], frame_ids=[1]),
        name="seq-a",
        num_frames=1,
        classes=[{"id": 1, "name": "pedestrian"}],
    )
    pred = Predictions(labels=[1], masks=m, track_ids=[5], frame_ids=[1], scores=[0.9])
    ev = TrackingEval("MOT17", geometry="mask")
    ev.update_sequence(seq, pred)
    with pytest.warns(ReferenceDeviationWarning, match="mask geometry instead of 2D boxes"):
        report = ev.compute()
    assert report.provenance == "extension"
    assert report.metrics["HOTA"] == 1.0


# ---------------------------------------------------------------------------
# hotcoco.io.load_mot / load_mot_predictions parity across MOT15..20 + None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name",
    [
        "distractors_mot15",
        "distractors_mot16",
        "distractors_mot17",
        "distractors_mot20",
        "zero_marked",
        "empty_tracker_sequence",
        "empty_gt_sequence",
        "multi_sequence",
        "random_mot17",
        "random_mot20",
        "random_no_preproc",
    ],
)
def test_io_load_mot_matches_folders_and_update_sequence(tmp_path, case_name):
    case = MOT_CASES[case_name]
    gt_root, pred_root = _write_mot_folders(tmp_path, case)

    ev_folders = TrackingEval(case["benchmark"])
    ev_folders.update_folders(gt_root, pred_root)
    report_folders = ev_folders.compute()

    gt = io.load_mot(gt_root)
    pred = io.load_mot_predictions(pred_root, gt=gt)
    ev_ds = TrackingEval(case["benchmark"])
    ev_ds.update_dataset(gt, pred)
    report_ds = ev_ds.compute()

    # Compare metrics, per_group, and curves against update_folders (note typed
    # runs populate per_class, whereas 1.x update_folders keeps per_class={}).
    assert report_ds.metrics == report_folders.metrics
    assert report_ds.per_group == report_folders.per_group
    for k in report_folders.curves:
        assert np.array_equal(report_ds.curves[k], report_folders.curves[k])
    assert report_ds.provenance == "parity_verified"

    # Sequential update_sequence must match parallel update_dataset identically.
    ev_seq = TrackingEval(case["benchmark"])
    for seq in gt.sequences:
        seq_mask = [name == seq.name for name in (pred.sequence_names or [])]
        seq_pred = pred.filter(seq_mask) if seq_mask else Predictions(labels=[], xywh=[], track_ids=[], frame_ids=[])
        ev_seq.update_sequence(seq, seq_pred)
    assert ev_seq.compute().to_dict() == report_ds.to_dict()


def test_io_seqmap_filters_sequences_for_mot_and_mots(tmp_path):
    mot_case = MOT_CASES["multi_sequence"]
    gt_mot, pred_mot = _write_mot_folders(tmp_path / "mot", mot_case)
    first_mot = mot_case["sequences"][0]["name"]
    mot_seqmap = tmp_path / "mot_seqmap.txt"
    mot_seqmap.write_text(f"name\n{first_mot}\n")
    gt_loaded = io.load_mot(gt_mot, seqmap=mot_seqmap)
    assert [s.name for s in gt_loaded.sequences] == [first_mot]

    gt_mot_full = io.load_mot(gt_mot)
    pred_mot_no_gt = io.load_mot_predictions(pred_mot, seqmap=mot_seqmap)
    assert set(pred_mot_no_gt.sequence_names or []) == {first_mot}
    assert pred_mot_no_gt.image_ids is None
    pred_mot_with_gt = io.load_mot_predictions(pred_mot, seqmap=mot_seqmap, gt=gt_mot_full)
    assert set(pred_mot_with_gt.sequence_names or []) == {first_mot}
    assert pred_mot_with_gt.image_ids is not None

    mots_case = MOTS_CASES["multi_sequence_combined"]
    gt_mots, pred_mots = _write_mots_folders(tmp_path / "mots", mots_case)
    mots_seqmap = tmp_path / "mots_seqmap.txt"
    mots_seqmap.write_text("name\nseq-b\n")
    gt_mots_loaded = io.load_mots(gt_mots, seqmap=mots_seqmap)
    assert [s.name for s in gt_mots_loaded.sequences] == ["seq-b"]
    pred_mots_loaded = io.load_mots_predictions(pred_mots, gt=gt_mots_loaded)
    assert set(pred_mots_loaded.sequence_names or []) == {"seq-b"}

    gt_mots_full = io.load_mots(gt_mots)
    pred_mots_no_gt = io.load_mots_predictions(pred_mots, seqmap=mots_seqmap)
    assert set(pred_mots_no_gt.sequence_names or []) == {"seq-b"}
    assert pred_mots_no_gt.image_ids is None
    pred_mots_with_gt = io.load_mots_predictions(pred_mots, seqmap=mots_seqmap, gt=gt_mots_full)
    assert set(pred_mots_with_gt.sequence_names or []) == {"seq-b"}
    assert pred_mots_with_gt.image_ids is not None


def test_io_predictions_without_gt_and_extra_files_ignored_by_update_dataset(tmp_path):
    mot_case = MOT_CASES["multi_sequence"]
    gt_mot, pred_mot = _write_mot_folders(tmp_path / "mot", mot_case)
    (pred_mot / "extra-ignored.txt").write_text("1,1,0,0,10,10,0.9\n")

    gt_mot_ds = io.load_mot(gt_mot)
    pred_mot_ds = io.load_mot_predictions(pred_mot)
    assert "extra-ignored" in (pred_mot_ds.sequence_names or [])
    assert pred_mot_ds.image_ids is None

    ev_mot_ds = TrackingEval(mot_case["benchmark"])
    ev_mot_ds.update_dataset(gt_mot_ds, pred_mot_ds)
    ev_mot_folders = TrackingEval(mot_case["benchmark"])
    ev_mot_folders.update_folders(gt_mot, pred_mot)
    assert ev_mot_ds.compute().metrics == ev_mot_folders.compute().metrics
    assert ev_mot_ds.compute().per_group == ev_mot_folders.compute().per_group

    mots_case = MOTS_CASES["multi_sequence_combined"]
    gt_mots, pred_mots = _write_mots_folders(tmp_path / "mots", mots_case)
    (pred_mots / "extra-ignored.txt").write_text("1 1 2 16 16 b04<00000^5\n")

    gt_mots_ds = io.load_mots(gt_mots)
    pred_mots_ds = io.load_mots_predictions(pred_mots)
    assert "extra-ignored" in (pred_mots_ds.sequence_names or [])
    assert pred_mots_ds.image_ids is None

    ev_mots_ds = TrackingEval("MOTS")
    ev_mots_ds.update_dataset(gt_mots_ds, pred_mots_ds)
    ev_mots_folders = TrackingEval("MOTS")
    ev_mots_folders.update_folders(gt_mots, pred_mots)
    assert ev_mots_ds.compute().to_dict() == ev_mots_folders.compute().to_dict()


def test_mots_parallel_dataset_equals_sequential_sequence_equals_folders(tmp_path):
    case = MOTS_CASES["multi_sequence_combined"]
    gt_root, pred_root = _write_mots_folders(tmp_path, case)

    ev_folders = TrackingEval("MOTS")
    ev_folders.update_folders(gt_root, pred_root)

    gt = io.load_mots(gt_root)
    pred = io.load_mots_predictions(pred_root, gt=gt)

    ev_ds = TrackingEval("MOTS")
    ev_ds.update_dataset(gt, pred)

    ev_seq = TrackingEval("MOTS")
    for seq in gt.sequences:
        seq_mask = [name == seq.name for name in (pred.sequence_names or [])]
        ev_seq.update_sequence(seq, pred.filter(seq_mask))

    assert ev_ds.compute().to_dict() == ev_folders.compute().to_dict()
    assert ev_seq.compute().to_dict() == ev_folders.compute().to_dict()


# ---------------------------------------------------------------------------
# Prediction routing (image_ids, sequence_names, empty)
# ---------------------------------------------------------------------------


def test_prediction_routing_by_image_ids_and_empty_predictions():
    classes = [{"id": 2, "name": "pedestrian"}]
    m1 = _rect_mask(10, 10, 0, 0, 4, 4)
    m2 = _rect_mask(10, 10, 5, 5, 9, 9)
    seq_a = Sequence(
        Annotations(
            labels=[2, 2], masks=Masks.from_arrays(np.concatenate([m1, m2])), track_ids=[1, 2], frame_ids=[1, 2]
        ),
        name="seq-a",
        num_frames=2,
        classes=classes,
    )
    seq_b = Sequence(
        Annotations(labels=[2], masks=m1, track_ids=[3], frame_ids=[2]), name="seq-b", num_frames=2, classes=classes
    )
    ds = Dataset.from_sequences([seq_a, seq_b])
    # Image ids in ds: seq-a frames [1, 2], seq-b frames [3, 4].
    # Route predictions using ONLY image_ids (no sequence_names / frame_ids).
    pred_by_img = Predictions(
        labels=[2, 2, 2],
        masks=Masks.from_arrays(np.concatenate([m1, m2, m1])),
        track_ids=[10, 20, 30],
        image_ids=[1, 2, 4],
        scores=[0.9, 0.9, 0.9],
    )
    ev_img = TrackingEval("MOTS")
    ev_img.update_dataset(ds, pred_by_img)
    rep_img = ev_img.compute()
    assert rep_img.metrics["HOTA"] == 1.0
    assert rep_img.metrics["CLR_TP"] == 3.0

    # Single sequence update_sequence via image_ids
    ev_seq = TrackingEval("MOTS")
    ev_seq.update_sequence(
        seq_a,
        Predictions(
            labels=[2, 2], masks=Masks.from_arrays(np.concatenate([m1, m2])), track_ids=[10, 20], image_ids=[1, 2]
        ),
    )
    assert ev_seq.compute().metrics["CLR_TP"] == 2.0

    # Empty Predictions routed to all sequences -> 0 dets, all GT missed
    ev_empty = TrackingEval("MOTS")
    ev_empty.update_dataset(
        ds,
        Predictions(labels=[], masks=Masks.from_arrays(np.zeros((0, 10, 10), dtype=bool)), track_ids=[], frame_ids=[]),
    )
    rep_empty = ev_empty.compute()
    assert rep_empty.metrics["Dets"] == 0.0 and rep_empty.metrics["CLR_FN"] == 3.0


# ---------------------------------------------------------------------------
# Multi-class evaluation, duplicate names, shard merge, pickle, atomic errors
# ---------------------------------------------------------------------------


def _multi_class_sequences():
    classes = [{"id": 1, "name": "car"}, {"id": 2, "name": "pedestrian"}]
    m_car = _rect_mask(16, 16, 0, 0, 4, 4)
    m_ped = _rect_mask(16, 16, 8, 8, 12, 12)
    m_ped_partial = _rect_mask(16, 16, 8, 9, 12, 13)  # IoU = 12/20 = 0.6

    seq_a = Sequence(
        Annotations(
            labels=[1, 2, 1, 2],
            masks=Masks.from_arrays(np.concatenate([m_car, m_ped, m_car, m_ped])),
            track_ids=[1, 2, 1, 2],
            frame_ids=[1, 1, 2, 2],
        ),
        name="seq-a",
        num_frames=2,
        classes=classes,
    )
    # seq-b only contains car (pedestrian is absent here)
    seq_b = Sequence(
        Annotations(labels=[1], masks=m_car, track_ids=[5], frame_ids=[1]), name="seq-b", num_frames=2, classes=classes
    )
    ds = Dataset.from_sequences([seq_a, seq_b])
    pred = Predictions(
        labels=[1, 2, 1, 2, 1],
        masks=Masks.from_arrays(np.concatenate([m_car, m_ped, m_car, m_ped_partial, m_car])),
        track_ids=[11, 21, 11, 21, 51],
        image_ids=[1, 1, 2, 2, 3],
        scores=[0.9] * 5,
    )
    return ds, pred


def test_multiclass_mask_tracking_macro_averages_and_matches_per_class():
    ds, pred = _multi_class_sequences()
    ev = TrackingEval(geometry="mask")
    ev.update_dataset(ds, pred)
    with pytest.warns(ReferenceDeviationWarning, match="should_classes_combine=False"):
        report = ev.compute()

    assert report.provenance == "extension"
    assert sorted(report.per_class) == ["car", "pedestrian"]
    assert "[car]" in str(report) and "[pedestrian]" in str(report)

    # Evaluate each class separately and verify per_class matches single-class runs.
    per_class_reports = {}
    for cid, cname in ((1, "car"), (2, "pedestrian")):
        ev_c = TrackingEval(geometry="mask")
        ds_c = Dataset.from_sequences(
            [
                Sequence(
                    s.annotations.filter(labels=[cid]),
                    name=s.name,
                    num_frames=s.num_frames,
                    classes=[{"id": cid, "name": cname}],
                )
                for s in ds.sequences
            ]
        )
        ev_c.update_dataset(ds_c, pred.filter(labels=[cid]))
        per_class_reports[cname] = ev_c.compute()
        assert report.per_class[cname] == per_class_reports[cname].metrics

    # Top-level metrics: counts summed, rates macro-averaged.
    for count_key in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Dets", "GT_Dets", "IDs", "GT_IDs"):
        assert report.metrics[count_key] == (
            per_class_reports["car"].metrics[count_key] + per_class_reports["pedestrian"].metrics[count_key]
        )
    for rate_key in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "sMOTA"):
        expected = 0.5 * (
            per_class_reports["car"].metrics[rate_key] + per_class_reports["pedestrian"].metrics[rate_key]
        )
        assert report.metrics[rate_key] == pytest.approx(expected, abs=1e-12)
    assert np.array_equal(
        report.curves["HOTA_TP"],
        per_class_reports["car"].curves["HOTA_TP"] + per_class_reports["pedestrian"].curves["HOTA_TP"],
    )
    assert np.allclose(
        report.curves["HOTA"],
        0.5 * (per_class_reports["car"].curves["HOTA"] + per_class_reports["pedestrian"].curves["HOTA"]),
    )


def test_duplicate_class_names_warn_and_disambiguate():
    seq = Sequence(
        Annotations(labels=[1, 2], xywh=[[0, 0, 10, 10], [20, 20, 10, 10]], track_ids=[1, 2], frame_ids=[1, 1]),
        name="seq-a",
        num_frames=1,
        classes=[{"id": 1, "name": "thing"}, {"id": 2, "name": "thing"}],
    )
    pred = Predictions(
        labels=[1, 2], xywh=[[0, 0, 10, 10], [20, 20, 10, 10]], track_ids=[1, 2], frame_ids=[1, 1], scores=[0.9, 0.9]
    )
    ev = TrackingEval()
    ev.update_sequence(seq, pred)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = ev.compute()
    assert any(type(w.message) is DatasetWarning and "disambiguated" in str(w.message) for w in caught)
    assert any(type(w.message) is ReferenceDeviationWarning for w in caught)
    assert sorted(report.per_class) == ["thing (id=1)", "thing (id=2)"]


def test_cross_class_shard_merge_and_pickle_roundtrip():
    m1 = _rect_mask(12, 12, 0, 0, 4, 4)
    m2 = _rect_mask(12, 12, 6, 6, 10, 10)
    seq_a = Sequence(
        Annotations(labels=[1], masks=m1, track_ids=[1], frame_ids=[1]),
        name="seq-a",
        num_frames=2,
        classes=[{"id": 1, "name": "car"}],
    )
    seq_b = Sequence(
        Annotations(labels=[2], masks=m2, track_ids=[2], frame_ids=[1]),
        name="seq-b",
        num_frames=2,
        classes=[{"id": 2, "name": "pedestrian"}],
    )
    pred_a = Predictions(labels=[1], masks=m1, track_ids=[10], frame_ids=[1], scores=[0.9])
    pred_b = Predictions(labels=[2], masks=m2, track_ids=[20], frame_ids=[1], scores=[0.9])

    shard1 = TrackingEval(geometry="mask")
    shard1.update_sequence(seq_a, pred_a)
    shard2 = TrackingEval(geometry="mask")
    shard2.update_sequence(seq_b, pred_b)

    shard1 = pickle.loads(pickle.dumps(shard1))
    shard2 = pickle.loads(pickle.dumps(shard2))
    shard1.merge(shard2)

    whole = TrackingEval(geometry="mask")
    whole.update_sequence(seq_a, pred_a)
    whole.update_sequence(seq_b, pred_b)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReferenceDeviationWarning)
        assert shard1.compute().to_dict() == whole.compute().to_dict()


def test_update_dataset_is_atomic_and_reports_first_failing_sequence_in_name_order():
    classes = [{"id": 2, "name": "pedestrian"}]
    m_ok = _rect_mask(10, 10, 0, 0, 4, 4)
    m_other = _rect_mask(10, 10, 5, 5, 9, 9)

    ev = TrackingEval("MOTS")
    seq_ok = Sequence(
        Annotations(labels=[2], masks=m_ok, track_ids=[1], frame_ids=[1]), name="seq-ok", num_frames=1, classes=classes
    )
    ev.update_sequence(seq_ok, Predictions(labels=[2], masks=m_ok, track_ids=[1], frame_ids=[1]))

    # Both seq-b and seq-a fail (duplicate track_id=1 in frame 1), inserted as [seq-b, seq-a].
    bad_anns = Annotations(
        labels=[2, 2], masks=Masks.from_arrays(np.concatenate([m_ok, m_other])), track_ids=[1, 1], frame_ids=[1, 1]
    )
    seq_b = Sequence(bad_anns, name="seq-b", num_frames=1, classes=classes)
    seq_a = Sequence(bad_anns, name="seq-a", num_frames=1, classes=classes)
    bad_ds = Dataset.from_sequences([seq_b, seq_a])
    empty_pred = Predictions(
        labels=[], masks=Masks.from_arrays(np.zeros((0, 10, 10), dtype=bool)), track_ids=[], frame_ids=[]
    )

    with pytest.raises(ValueError, match="seq-a"):
        ev.update_dataset(bad_ds, empty_pred)

    # Evaluator state remains untouched with only seq-ok.
    report = ev.compute()
    assert list(report.per_group) == ["seq-ok"]
    assert report.metrics["CLR_TP"] == 1.0


def test_mots_ignore_row_exposes_minus_one_track_id(tmp_path):
    from hotcoco import io, mask

    seq_dir = tmp_path / "gt" / "m1"
    (seq_dir / "gt").mkdir(parents=True)
    (seq_dir / "seqinfo.ini").write_text("[Sequence]\nname=m1\nimWidth=4\nimHeight=4\nseqLength=1\n")
    arr = np.zeros((4, 4), dtype=np.uint8, order="F")
    arr[0:2, 0:2] = 1
    rle = mask.encode(arr)["counts"].decode("ascii")
    (seq_dir / "gt" / "gt.txt").write_text(f"1 -1 10 4 4 {rle}\n")

    ds = io.load_mots(tmp_path / "gt")
    assert ds.annotations.track_ids is not None
    assert ds.annotations.track_ids.tolist() == [-1]


def test_load_mots_car_only_does_not_seed_pedestrian(tmp_path):
    from hotcoco import io, mask

    seq_dir = tmp_path / "gt" / "c1"
    pred_dir = tmp_path / "pred"
    (seq_dir / "gt").mkdir(parents=True)
    pred_dir.mkdir(parents=True)
    (seq_dir / "seqinfo.ini").write_text("[Sequence]\nname=c1\nimWidth=4\nimHeight=4\nseqLength=1\n")
    arr = np.zeros((4, 4), dtype=np.uint8, order="F")
    arr[0:2, 0:2] = 1
    rle = mask.encode(arr)["counts"].decode("ascii")
    row = f"1 1 1 4 4 {rle}\n"
    (seq_dir / "gt" / "gt.txt").write_text(row)
    (pred_dir / "c1.txt").write_text(row)

    ds = io.load_mots(tmp_path / "gt")
    pred = io.load_mots_predictions(pred_dir, gt=ds)
    assert ds.classes.keys() == [1]
    assert ds.classes[1].name == "car"

    ev = TrackingEval(geometry="mask")
    ev.update_dataset(ds, pred)
    report = ev.compute()
    assert report.metrics["HOTA"] == pytest.approx(1.0)
    assert list(report.per_class) == ["car"]

    ev_mots = TrackingEval("MOTS")
    ev_mots.update_dataset(ds, pred)
    mots_report = ev_mots.compute()
    assert list(mots_report.per_class) == ["pedestrian"]
    assert mots_report.per_class["pedestrian"]["GT_Dets"] == 0.0


def test_custom_mask_tracking_rejects_overlap_and_sums_motp():
    m = _rect_mask(10, 10, 0, 0, 5, 5)
    seq_overlap = Sequence(
        Annotations(labels=[1, 1], masks=Masks.from_arrays(np.concatenate([m, m])), track_ids=[1, 2], frame_ids=[1, 1]),
        name="ov",
        num_frames=1,
    )
    empty_pred = Predictions(
        labels=[], masks=Masks.from_arrays(np.zeros((0, 10, 10), dtype=bool)), track_ids=[], frame_ids=[]
    )
    ev = TrackingEval(geometry="mask")
    with pytest.raises(ValueError, match="overlapping masks"):
        ev.update_sequence(seq_overlap, empty_pred)

    classes = [{"id": 1, "name": "car"}, {"id": 2, "name": "ped"}]
    seq_mc = Sequence(
        Annotations(labels=[1, 2], xywh=[[0, 0, 10, 10], [40, 40, 10, 10]], track_ids=[1, 2], frame_ids=[1, 1]),
        name="mc",
        num_frames=1,
        classes=classes,
    )
    pred_mc = Predictions(
        labels=[1, 2], xywh=[[0, 0, 10, 10], [40, 40, 10, 10]], track_ids=[1, 2], frame_ids=[1, 1], scores=[1.0, 1.0]
    )
    ev_mc = TrackingEval()
    ev_mc.update_sequence(seq_mc, pred_mc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReferenceDeviationWarning)
        rep = ev_mc.compute()
    assert rep.metrics["MOTP_sum"] == 2.0


# ---------------------------------------------------------------------------
# One answer, whatever order the sequences arrive in
# ---------------------------------------------------------------------------

NEAR, AWAY, FAR = [0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0], [90.0, 90.0, 10.0, 10.0]
CAR, BIKE = {"id": 1, "name": "car"}, {"id": 2, "name": "bike"}


def _boxes(cls, rows, **extra):
    """`Annotations` or `Predictions` in frame 1 from `(label, box)` rows, each its own track."""
    if cls is Predictions:
        extra["scores"] = [0.9] * len(rows)
    return cls(
        labels=[label for label, _ in rows],
        xywh=np.array([box for _, box in rows], dtype=float).reshape(-1, 4),
        track_ids=list(range(1, len(rows) + 1)),
        frame_ids=[1] * len(rows),
        **extra,
    )


def _box_seq(name, gt, pred, *, classes=None, crowd=None):
    extra = {} if crowd is None else {"crowd": crowd}
    listed = {} if classes is None else {"classes": classes}
    return Sequence(_boxes(Annotations, gt, **extra), name=name, num_frames=1, **listed), _boxes(Predictions, pred)


def _run(*pairs, benchmark=None):
    ev = TrackingEval(benchmark)
    for seq, pred in pairs:
        ev.update_sequence(seq, pred)
    return ev


def _dict(ev):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReferenceDeviationWarning)
        return ev.compute().to_dict()


ORDER_CASES = {
    # A class only the second sequence has ground truth for: the first one's
    # prediction of it is a false positive.
    "stray prediction": [_box_seq("a", [(1, NEAR)], [(1, NEAR), (2, AWAY)]), _box_seq("b", [(2, NEAR)], [(2, NEAR)])],
    # Class 2 is an ignore row here and an ordinary class there.
    "ignore row of a class another sequence has": [
        _box_seq("a", [(1, NEAR), (2, AWAY)], [(1, NEAR), (1, AWAY), (2, FAR)], crowd=[False, True]),
        _box_seq("b", [(2, NEAR)], [(2, NEAR)]),
    ],
    "ignore row of a listed class nobody has": [
        _box_seq("a", [(1, NEAR), (2, AWAY)], [(1, NEAR), (2, FAR)], classes=[CAR, BIKE], crowd=[False, True]),
        _box_seq("b", [(1, NEAR)], [(1, NEAR), (2, FAR)], classes=[CAR, BIKE]),
    ],
    # With no ground truth and no class list, the predictions' classes stand in
    # until a sequence names a class.
    "predictions only": [_box_seq("a", [], [(2, NEAR)]), _box_seq("b", [(1, NEAR)], [(1, NEAR)])],
    "no rows at all": [_box_seq("a", [], []), _box_seq("b", [(2, NEAR)], [(2, NEAR)])],
    "one sequence names its class": [
        _box_seq("a", [(1, NEAR)], [(1, NEAR), (2, AWAY)], classes=[CAR]),
        _box_seq("b", [(1, NEAR)], [(1, AWAY)]),
    ],
    # The list of one is no statement about the other's ground truth.
    "one sequence has a class list and the other has another class": [
        _box_seq("a", [(1, NEAR)], [(1, NEAR)], classes=[CAR]),
        _box_seq("b", [(2, NEAR)], [(2, NEAR), (2, AWAY)]),
    ],
}


@pytest.mark.parametrize("name", ORDER_CASES)
def test_scores_do_not_depend_on_the_order_sequences_arrive(name):
    a, b = ORDER_CASES[name]
    c = _box_seq("c", [], [])
    want = _dict(_run(a, b, c))

    for order in ((b, a, c), (c, b, a), (c, a, b)):
        assert _dict(_run(*order)) == want, [seq.name for seq, _ in order]

    for left, right in (([a], [b, c]), ([b], [a, c]), ([c], [a, b]), ([a, b], [c])):
        ev = pickle.loads(pickle.dumps(_run(*left)))
        ev.merge(pickle.loads(pickle.dumps(_run(*right))))
        assert _dict(ev) == want, [seq.name for seq, _ in left]

    ds = Dataset.from_sequences([seq for seq, _ in (a, b, c)])
    image_ids = [i for i, (_, pred) in enumerate((a, b, c), start=1) for _ in range(len(pred))]
    rows = [(int(label), box) for _, pred in (a, b, c) for label, box in zip(pred.labels, pred.xywh)]
    routed = Predictions(
        labels=[label for label, _ in rows],
        xywh=np.array([box for _, box in rows], dtype=float).reshape(-1, 4),
        track_ids=[int(t) for _, pred in (a, b, c) for t in pred.track_ids],
        image_ids=image_ids,
        scores=[0.9] * len(rows),
    )
    datasets = {
        "as built": ds,
        "pickled": pickle.loads(pickle.dumps(ds)),
        "filtered": ds.filter(lambda anns: np.ones(len(anns), dtype=bool)),
        "reversed": ds[::-1],
    }
    for how, dataset in datasets.items():
        ev = TrackingEval()
        ev.update_dataset(dataset, routed)
        assert _dict(ev) == want, how
    assert _dict(_run(*zip(ds.sequences, (a[1], b[1], c[1])))) == want, "the dataset's own sequences"


def test_an_explicit_class_list_is_every_sequences_list():
    pairs = ORDER_CASES["one sequence has a class list and the other has another class"]
    ds = Dataset.from_sequences([seq for seq, _ in pairs], classes=[CAR])
    assert _dict(_run(*zip(ds.sequences, (pred for _, pred in pairs))))["metrics"]["GT_Dets"] == 1.0


def test_a_prediction_of_a_class_another_sequence_has_is_a_false_positive():
    a, b = ORDER_CASES["stray prediction"]
    assert _dict(_run(a, b))["metrics"]["CLR_FP"] == 1.0


def test_repeated_ids_in_a_class_nobody_counts_are_an_error_only_once_it_counts():
    pred = Predictions(
        labels=[1, 2, 2], xywh=[NEAR, AWAY, FAR], track_ids=[1, 5, 5], frame_ids=[1, 1, 1], scores=[0.9] * 3
    )
    a = (_box_seq("a", [(1, NEAR)], [])[0], pred)
    b = _box_seq("b", [(2, NEAR)], [(2, NEAR)])

    ev = _run(a)
    before = _dict(ev)
    assert before["metrics"]["CLR_FP"] == 0.0
    with pytest.raises(ValueError, match="sequence a, frame 1: prediction track id"):
        ev.update_sequence(*b)
    with pytest.raises(ValueError, match="sequence a, frame 1: prediction track id"):
        ev.merge(_run(b))
    assert _dict(ev) == before, "nothing is kept on an error"
    with pytest.raises(ValueError, match="sequence a, frame 1: prediction track id"):
        _run(b, a)


@pytest.mark.parametrize("listed", [[CAR], [CAR, {"id": 9, "name": "ignore"}]], ids=["unlisted", "listed"])
def test_an_ignore_row_covers_every_class_unless_its_own_is_listed(listed):
    seq = _box_seq("a", [(1, NEAR), (9, AWAY)], [(1, NEAR), (1, AWAY)], classes=listed, crowd=[False, True])
    assert _dict(_run(seq))["metrics"]["CLR_FP"] == (0.0 if len(listed) == 1 else 1.0)


def test_a_listed_class_with_no_rows_counts_in_the_average():
    """TrackEval's class average keeps empty classes too (`ignore_empty_classes=False`)."""
    report = _dict(_run(_box_seq("a", [(1, NEAR)], [(1, NEAR)], classes=[CAR, BIKE])))
    assert report["per_class"]["car"]["MOTA"] == 1.0
    assert report["metrics"]["MOTA"] == report["metrics"]["HOTA"] == 0.5


def test_array_rows_and_typed_rows_mix_in_either_order():
    def rows(ev):
        ev.update("rows", [[1, 1, *NEAR, 1, 1, 1]], [[1, 1, *NEAR, 1]], num_frames=1)
        return ev

    typed = _box_seq("typed", [(1, NEAR)], [(1, NEAR)], classes=[CAR])
    want = _dict(rows(_run(typed)))
    assert list(want["per_class"]) == ["car"] and want["metrics"]["GT_Dets"] == 2.0

    ev = rows(TrackingEval())
    ev.update_sequence(*typed)
    assert _dict(ev) == want
    for left, right in ((rows(TrackingEval()), _run(typed)), (_run(typed), rows(TrackingEval()))):
        left.merge(right)
        assert _dict(left) == want


def test_a_pickle_from_1_8_loads_and_takes_typed_sequences():
    """1.8 stored the settings, `sequences`, and `kept_zero_marked`, and nothing about classes."""
    ev = TrackingEval()
    ev.update("rows", [[1, 1, *NEAR, 1, 1, 1]], [[1, 1, *NEAR, 1]], num_frames=1)
    kept = ("benchmark", "clear_threshold", "identity_threshold", "sequences", "kept_zero_marked")
    state = json.loads(ev.__getstate__())
    old = TrackingEval()
    old.__setstate__(json.dumps({key: state[key] for key in kept}).encode())
    assert _dict(old) == _dict(ev)

    typed = _box_seq("typed", [(1, NEAR)], [(1, NEAR)], classes=[CAR])
    for each in (old, ev):
        each.update_sequence(*typed)
    assert _dict(old) == _dict(ev)


def test_a_crowd_row_is_not_evaluated_on_a_mot_benchmark():
    seq = _box_seq("a", [(1, NEAR), (1, AWAY)], [(1, NEAR), (1, AWAY)], crowd=[False, True])
    got = _dict(_run(seq, benchmark="MOT17"))["metrics"]
    # As a ground-truth row whose `conf` is 0: not scored, and a prediction on it stays.
    assert (got["GT_Dets"], got["CLR_FN"], got["CLR_FP"]) == (1.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# seqinfo.ini
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line", ["imWidth=1920.0", "imWidth=", "imHeight=tall", "frameRate=30000/1001", "seqLength=later"]
)
def test_update_folders_reads_only_the_frame_count(tmp_path, line):
    gt_root, pred_root = _write_mot_folders(tmp_path, MOT_CASES[next(iter(MOT_CASES))])
    benchmark = MOT_CASES[next(iter(MOT_CASES))].get("benchmark")
    want = TrackingEval(benchmark)
    want.update_folders(gt_root, pred_root)
    for ini in gt_root.glob("*/seqinfo.ini"):
        ini.write_text(ini.read_text() + line + "\n")
    got = TrackingEval(benchmark)
    got.update_folders(gt_root, pred_root)
    assert _dict(got) == _dict(want)
    # The loader returns the size and the rate, so it does read them.
    if not line.startswith("seqLength"):
        with pytest.raises(ValueError, match=line.split("=")[0]):
            io.load_mot(gt_root)


# ---------------------------------------------------------------------------
# TAO / BURST native tracking evaluator
# ---------------------------------------------------------------------------


TAO_FIXTURE = json.loads((FIXTURES_DIR / "tao_expected.json").read_text())
TAO_CASES = TAO_FIXTURE["cases"]


def test_tao_case_insensitive_and_defaults():
    ev = TrackingEval("tao")
    assert ev.benchmark == "TAO"
    assert ev.geometry == "box"
    ev_mask = TrackingEval("TAO", geometry="segm")
    assert ev_mask.benchmark == "TAO"
    assert ev_mask.geometry == "mask"


@pytest.mark.parametrize(
    "case_name", ["federated_neg_categories", "burst_mask_3d_iou", "empty_pred_and_multi_video_merge"]
)
def test_tao_reverse_merge_and_pickle_roundtrip(tmp_path, case_name):
    case = TAO_CASES[case_name]
    geometry = case["geometry"]
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    gt_path.write_text(json.dumps(case["gt"]))
    pred_path.write_text(json.dumps(case["pred"]))

    gt = io.load_tao(gt_path)
    pred = io.load_tao_predictions(pred_path, gt=gt)

    ev_ds = TrackingEval("TAO", geometry=geometry)
    ev_ds.update_dataset(gt, pred)
    want = ev_ds.compute().to_dict()
    assert want["provenance"] == "parity_verified"
    assert want["deviations"] == []

    # Merge shards in reverse sequence order.
    ev_rev = TrackingEval("TAO", geometry=geometry)
    seq_names = pred.sequence_names or []
    for seq in reversed(gt.sequences):
        mask = [name == seq.name for name in seq_names]
        if any(mask):
            seq_pred = pred.filter(mask)
        elif geometry == "mask":
            seq_pred = Predictions(labels=[], masks=[], track_ids=[], frame_ids=[], scores=[])
        else:
            seq_pred = Predictions(labels=[], xywh=[], track_ids=[], frame_ids=[], scores=[])
        shard = TrackingEval("TAO", geometry=geometry)
        shard.update_sequence(seq, seq_pred)
        ev_rev.merge(shard)
    assert ev_rev.compute().to_dict() == want

    # Pickle round-trip preserves full TrackMAP & BURST mask state.
    restored = pickle.loads(pickle.dumps(ev_ds))
    assert restored.compute().to_dict() == want


def test_tao_frequency_buckets_and_gt_empty_frame():
    seq = Sequence(
        Annotations(labels=[1], xywh=[[0.0, 0.0, 10.0, 10.0]], track_ids=[1], frame_ids=[1]),
        name="v1",
        num_frames=2,
        classes=[{"id": 1, "name": "rare_cat", "frequency": "r"}],
    )
    # Track 1 matches GT on frame 1; Track 2 appears only on GT-empty frame 2.
    pred = Predictions(
        labels=[1, 1],
        xywh=[[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]],
        track_ids=[1, 2],
        frame_ids=[1, 2],
        scores=[0.9, 0.99],
    )
    ev = TrackingEval("TAO")
    ev.update_sequence(seq, pred)
    rep = ev.compute()
    assert rep.provenance == "parity_verified"
    assert rep.metrics["CLR_FP"] == 0.0
    assert rep.metrics["HOTA"] == 1.0
    assert rep.metrics["TrackAP50"] == pytest.approx(0.5, abs=1e-15)
    assert "TrackAPr" in rep.metrics
    assert "TrackAPc" not in rep.metrics
    assert "TrackAPf" not in rep.metrics
