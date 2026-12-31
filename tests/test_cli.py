"""CLI surface checks that need no data: flags every user tries first."""

from __future__ import annotations

import importlib.metadata
import json
import sys

import pytest
from hotcoco import cli


def test_version_flag_prints_installed_version(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["coco", "--version"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"coco {importlib.metadata.version('hotcoco')}"


@pytest.mark.parametrize(
    ("to_fmt", "output", "detail"),
    [
        ("yolo", "labels", "skipped (no bbox): 1"),
        ("voc", "voc", "skipped (no bbox): 1"),
        ("oid", "boxes.csv", "skipped (no bbox): 1"),
        ("cvat", "annotations.xml", "skipped (no geometry): 1"),
        ("dota", "dota", "skipped (no obb):  2"),
    ],
)
def test_convert_from_coco_prints_skip_counts(tmp_path, capsys, monkeypatch, to_fmt, output, detail):
    # The human-readable path reads detail rows out of the converter's stats;
    # `--json` skips them, so a stat key the converter does not return only
    # fails here. One annotation has no geometry so a "skipped" row prints.
    gt = tmp_path / "gt.json"
    gt.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 40], "area": 2000, "iscrowd": 0},
                    {"id": 2, "image_id": 1, "category_id": 1, "area": 0, "iscrowd": 0},
                ],
                "categories": [{"id": 1, "name": "car"}],
            }
        )
    )
    out = tmp_path / output
    argv = ["coco", "convert", "--from", "coco", "--to", to_fmt, "--input", str(gt), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (None, 0), capsys.readouterr()
    captured = capsys.readouterr()
    assert "error" not in captured.out + captured.err
    assert detail in captured.out


def _write_compare_files(tmp_path):
    gt = tmp_path / "gt.json"
    dt_a = tmp_path / "dt_a.json"
    dt_b = tmp_path / "dt_b.json"
    gt.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "a.jpg", "width": 200, "height": 200},
                    {"id": 2, "file_name": "b.jpg", "width": 200, "height": 200},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0},
                    {"id": 2, "image_id": 2, "category_id": 1, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0},
                ],
                "categories": [{"id": 1, "name": "car"}],
            }
        )
    )
    dt_a.write_text(
        json.dumps(
            [
                {"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},
                {"image_id": 2, "category_id": 1, "bbox": [20, 20, 40, 40], "score": 0.8},
            ]
        )
    )
    dt_b.write_text(
        json.dumps(
            [
                {"image_id": 1, "category_id": 1, "bbox": [12, 10, 40, 40], "score": 0.85},
                {"image_id": 2, "category_id": 1, "bbox": [20, 20, 40, 40], "score": 0.75},
            ]
        )
    )
    return gt, dt_a, dt_b


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_happy_path_exits_zero(tmp_path, capsys, monkeypatch, as_json):
    gt, dt_a, dt_b = _write_compare_files(tmp_path)
    argv = ["coco", "compare", "--gt", str(gt), "--dt-a", str(dt_a), "--dt-b", str(dt_b), "--bootstrap", "20"]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (None, 0)
    out = capsys.readouterr().out
    if as_json:
        payload = json.loads(out)
        assert payload["num_images"] == 2
        assert payload["ci"] is not None
    else:
        assert "Model Comparison" in out


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_missing_gt_exits_two(tmp_path, capsys, monkeypatch, as_json):
    _, dt_a, dt_b = _write_compare_files(tmp_path)
    argv = ["coco", "compare", "--gt", str(tmp_path / "missing.json"), "--dt-a", str(dt_a), "--dt-b", str(dt_b)]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    if as_json:
        assert "error" in json.loads(captured.out)
    else:
        assert "error" in captured.err.lower()


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_invalid_confidence_exits_two(tmp_path, capsys, monkeypatch, as_json):
    gt, dt_a, dt_b = _write_compare_files(tmp_path)
    argv = [
        "coco",
        "compare",
        "--gt",
        str(gt),
        "--dt-a",
        str(dt_a),
        "--dt-b",
        str(dt_b),
        "--bootstrap",
        "20",
        "--confidence",
        "1.5",
    ]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    if as_json:
        assert "confidence" in json.loads(captured.out)["error"]
    else:
        assert "confidence" in captured.err.lower()


def test_compare_malformed_dt_exits_two(tmp_path, capsys, monkeypatch):
    gt, _, dt_b = _write_compare_files(tmp_path)
    bad_dt = tmp_path / "bad.json"
    bad_dt.write_text("{not valid json")
    argv = ["coco", "compare", "--gt", str(gt), "--dt-a", str(bad_dt), "--dt-b", str(dt_b)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "error" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    ("confidence", "heading"), [("0.95", "95% CI"), ("0.975", "97.5% CI"), ("0.999", "99.9% CI"), ("0.29", "29% CI")]
)
def test_compare_heads_the_interval_column_with_its_level(tmp_path, capsys, monkeypatch, confidence, heading):
    gt, dt_a, dt_b = _write_compare_files(tmp_path)
    argv = ["coco", "compare", "--gt", str(gt), "--dt-a", str(dt_a), "--dt-b", str(dt_b), "--bootstrap", "20"]
    monkeypatch.setattr(sys, "argv", [*argv, "--confidence", confidence])
    cli.main()
    assert f" {heading}" in capsys.readouterr().out


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_html_flag_writes_report(tmp_path, capsys, monkeypatch, as_json):
    gt, dt_a, dt_b = _write_compare_files(tmp_path)
    html_out = tmp_path / "diff.html"
    argv = [
        "coco",
        "compare",
        "--gt",
        str(gt),
        "--dt-a",
        str(dt_a),
        "--dt-b",
        str(dt_b),
        "--bootstrap",
        "20",
        "--html",
        str(html_out),
        "--theme",
        "light",
    ]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    captured = capsys.readouterr()
    assert html_out.is_file()
    doc = html_out.read_text(encoding="utf-8")
    assert doc.startswith("<!DOCTYPE html>")
    assert 'data-theme="light"' in doc
    if as_json:
        payload = json.loads(captured.out)
        assert payload["num_images"] == 2
    else:
        assert "Saved" in captured.err


@pytest.mark.parametrize("as_json", [False, True])
def test_compare_images_dir_without_html_exits_two(tmp_path, capsys, monkeypatch, as_json):
    gt, dt_a, dt_b = _write_compare_files(tmp_path)
    argv = ["coco", "compare", "--gt", str(gt), "--dt-a", str(dt_a), "--dt-b", str(dt_b), "--images-dir", str(tmp_path)]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    if as_json:
        assert "--images-dir requires --html" in json.loads(captured.out)["error"]
    else:
        assert "--images-dir requires --html" in captured.err


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        (["--html", ""], "--html path must not be empty"),
        (["--html", "out.html", "--images-dir", ""], "--images-dir path must not be empty"),
        (["--html", "out.html", "--max-crops", "-1"], "--max-crops must be non-negative"),
    ],
)
def test_compare_early_html_validation_exits_two(tmp_path, capsys, monkeypatch, extra_args, expected):
    missing = tmp_path / "does_not_exist.json"
    argv = ["coco", "compare", "--gt", str(missing), "--dt-a", str(missing), "--dt-b", str(missing), *extra_args]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err


def test_compare_missing_images_dir_fails_before_loading(tmp_path, capsys, monkeypatch):
    missing = tmp_path / "does_not_exist.json"
    missing_dir = tmp_path / "no_such_dir"
    argv = [
        "coco",
        "compare",
        "--gt",
        str(missing),
        "--dt-a",
        str(missing),
        "--dt-b",
        str(missing),
        "--html",
        str(tmp_path / "out.html"),
        "--images-dir",
        str(missing_dir),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "images_dir does not exist" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# `coco track` CLI integration tests
# ---------------------------------------------------------------------------


def _write_mot_cli_dirs(tmp_path):
    gt_dir = tmp_path / "mot_gt"
    pred_dir = tmp_path / "mot_pred"
    (gt_dir / "seq1" / "gt").mkdir(parents=True)
    pred_dir.mkdir(parents=True)
    (gt_dir / "seq1" / "seqinfo.ini").write_text("[Sequence]\nname=seq1\nseqLength=2\n")
    (gt_dir / "seq1" / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n2,1,0,0,10,10,1,1,1\n")
    (pred_dir / "seq1.txt").write_text("1,10,0,0,10,10,0.9\n2,10,0,0,10,10,0.8\n")
    seqmap = tmp_path / "seqmap.txt"
    seqmap.write_text("name\nseq1\n")
    return gt_dir, pred_dir, seqmap


def _write_mots_cli_dirs(tmp_path):
    import numpy as np
    from hotcoco import mask as mask_utils

    m = np.zeros((8, 8), dtype=np.uint8, order="F")
    m[1:5, 1:5] = 1
    rle = mask_utils.encode(m)["counts"].decode("ascii")

    gt_dir = tmp_path / "mots_gt"
    pred_dir = tmp_path / "mots_pred"
    (gt_dir / "seq1" / "gt").mkdir(parents=True)
    pred_dir.mkdir(parents=True)
    (gt_dir / "seq1" / "seqinfo.ini").write_text("[Sequence]\nname=seq1\nseqLength=1\n")
    (gt_dir / "seq1" / "gt" / "gt.txt").write_text(f"1 1 2 8 8 {rle}\n")
    (pred_dir / "seq1.txt").write_text(f"1 5 2 8 8 {rle}\n")
    return gt_dir, pred_dir


def _write_tao_cli_files(tmp_path):
    gt = tmp_path / "tao_gt.json"
    pred = tmp_path / "tao_pred.json"
    gt.write_text(
        json.dumps(
            {
                "videos": [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}],
                "images": [{"id": 11, "video_id": 1, "frame_index": 0, "width": 20, "height": 20}],
                "categories": [{"id": 1, "name": "car", "frequency": "r"}],
                "annotations": [
                    {"id": 1, "image_id": 11, "video_id": 1, "category_id": 1, "track_id": 1, "bbox": [0, 0, 10, 10]}
                ],
            }
        )
    )
    pred.write_text(
        json.dumps(
            [{"image_id": 11, "video_id": 1, "category_id": 1, "track_id": 5, "score": 0.9, "bbox": [0, 0, 10, 10]}]
        )
    )
    return gt, pred


def _write_ytvis_cli_files(tmp_path):
    import numpy as np
    from hotcoco import mask as mask_utils

    m = np.zeros((16, 16), dtype=np.uint8, order="F")
    m[2:10, 2:10] = 1
    rle = {"size": [16, 16], "counts": mask_utils.encode(m)["counts"].decode("ascii")}

    gt = tmp_path / "ytvis_gt.json"
    pred = tmp_path / "ytvis_pred.json"
    gt.write_text(
        json.dumps(
            {
                "videos": [{"id": 1, "width": 16, "height": 16, "file_names": ["v1/0.jpg", "v1/1.jpg"]}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [
                    {
                        "id": 1,
                        "video_id": 1,
                        "category_id": 1,
                        "iscrowd": 0,
                        "bboxes": [[2, 2, 8, 8], [2, 2, 8, 8]],
                        "areas": [64.0, 64.0],
                        "segmentations": [rle, rle],
                    }
                ],
            }
        )
    )
    pred.write_text(
        json.dumps(
            [
                {
                    "video_id": 1,
                    "category_id": 1,
                    "score": 0.95,
                    "bboxes": [[2, 2, 8, 8], [2, 2, 8, 8]],
                    "segmentations": [rle, rle],
                }
            ]
        )
    )
    return gt, pred


@pytest.mark.parametrize("benchmark", ["MOT", "MOTS", "TAO", "YouTubeVIS"])
@pytest.mark.parametrize("as_json", [False, True])
def test_track_cli_happy_path(tmp_path, capsys, monkeypatch, benchmark, as_json):
    if benchmark == "MOT":
        gt, pred, seqmap = _write_mot_cli_dirs(tmp_path)
        extra = ["--seqmap", str(seqmap), "--clear-threshold", "0.5", "--identity-threshold", "0.5"]
    elif benchmark == "MOTS":
        gt, pred = _write_mots_cli_dirs(tmp_path)
        extra = ["--geometry", "mask"]
    elif benchmark == "TAO":
        gt, pred = _write_tao_cli_files(tmp_path)
        extra = ["--geometry", "box"]
    else:
        gt, pred = _write_ytvis_cli_files(tmp_path)
        extra = []

    argv = ["coco", "track", "--benchmark", benchmark, "--gt", str(gt), "--pred", str(pred), *extra]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (None, 0), capsys.readouterr()

    out = capsys.readouterr().out
    if as_json:
        payload = json.loads(out)
        assert payload["task"] == "tracking"
        assert payload["provenance"] == "parity_verified"
        assert payload["metrics"]["HOTA"] == pytest.approx(1.0)
        if benchmark in ("TAO", "YouTubeVIS"):
            assert payload["metrics"]["TrackAP50"] == pytest.approx(1.0)
        if benchmark == "YouTubeVIS":
            assert {"TrackAPs", "TrackAR1", "TrackAR10"} <= set(payload["metrics"])
    else:
        assert "HOTA" in out
        if benchmark in ("TAO", "YouTubeVIS"):
            assert "TrackAP" in out


def test_track_cli_ytvis_bbox_geometry_and_thresholds(tmp_path, capsys, monkeypatch):
    gt, pred = _write_ytvis_cli_files(tmp_path)
    argv = [
        "coco",
        "track",
        "--benchmark",
        "YouTubeVIS",
        "--gt",
        str(gt),
        "--pred",
        str(pred),
        "--geometry",
        "bbox",
        "--clear-threshold",
        "0.6",
        "--identity-threshold",
        "0.6",
        "--json",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["params"]["geometry"] == "box"
    assert payload["params"]["clear_threshold"] == pytest.approx(0.6)
    assert payload["params"]["identity_threshold"] == pytest.approx(0.6)
    assert payload["metrics"]["TrackAP50"] == pytest.approx(1.0)


@pytest.mark.parametrize("benchmark", ["TAO", "YouTubeVIS"])
@pytest.mark.parametrize("as_json", [False, True])
def test_track_cli_rejects_seqmap_on_json_benchmarks(tmp_path, capsys, monkeypatch, benchmark, as_json):
    gt, pred = _write_tao_cli_files(tmp_path) if benchmark == "TAO" else _write_ytvis_cli_files(tmp_path)
    seqmap = tmp_path / "seqmap.txt"
    seqmap.write_text("name\nv1\n")
    argv = ["coco", "track", "--benchmark", benchmark, "--gt", str(gt), "--pred", str(pred), "--seqmap", str(seqmap)]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    if as_json:
        assert "seqmap" in json.loads(captured.out)["error"].lower()
    else:
        assert "seqmap" in captured.err.lower()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--benchmark", "YouTubeVIS", "--clear-threshold", "1.5"],
        ["--benchmark", "MOT17", "--geometry", "mask"],
        ["--benchmark", "YouTubeVIS", "--gt", "/nonexistent/gt.json", "--pred", "/nonexistent/pred.json"],
    ],
)
def test_track_cli_errors_exit_one(tmp_path, capsys, monkeypatch, extra_args):
    gt, pred = _write_ytvis_cli_files(tmp_path)
    base = ["coco", "track"]
    if "--gt" not in extra_args:
        base += ["--gt", str(gt), "--pred", str(pred)]
    monkeypatch.setattr(sys, "argv", [*base, *extra_args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "error" in capsys.readouterr().err.lower()


def test_track_cli_trims_geometry_whitespace(tmp_path, capsys, monkeypatch):
    gt, pred = _write_ytvis_cli_files(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco",
            "track",
            "--benchmark",
            "YouTubeVIS",
            "--gt",
            str(gt),
            "--pred",
            str(pred),
            "--geometry",
            " bbox ",
            "--json",
        ],
    )
    cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["params"]["geometry"] == "box"


@pytest.mark.parametrize("as_json", [False, True])
def test_track_cli_captures_dataset_warning(tmp_path, capsys, monkeypatch, as_json):
    gt, pred = _write_ytvis_cli_files(tmp_path)
    data = json.loads(gt.read_text())
    # Two categories share display name "person" to trigger DatasetWarning on compute().
    data["categories"] = [{"id": 1, "name": "person"}, {"id": 2, "name": "person"}]
    gt.write_text(json.dumps(data))

    argv = ["coco", "track", "--benchmark", "YouTubeVIS", "--gt", str(gt), "--pred", str(pred), "--geometry", "box"]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    captured = capsys.readouterr()
    if as_json:
        payload = json.loads(captured.out)
        assert payload["task"] == "tracking"
        assert captured.err == ""
    else:
        assert "disambiguated" in captured.out.lower() or "disambiguated" in captured.err.lower()
        assert "UserWarning" not in captured.err and "DatasetWarning" not in captured.err
