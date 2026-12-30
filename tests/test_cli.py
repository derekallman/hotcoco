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
