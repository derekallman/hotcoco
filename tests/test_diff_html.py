"""Tests for hotcoco.compare_html — single-file Cyanotype detection diff."""

from __future__ import annotations

import builtins
import re
import subprocess
import sys

import hotcoco
import pytest
from hotcoco import COCO, COCOeval, compare, compare_html


def _make_pair(*, cat_names=("cat", "dog"), custom_iou_thrs=None, evaluated=True):
    gt = COCO(
        {
            "images": [
                {"id": 1, "file_name": "img1.jpg", "width": 120, "height": 100},
                {"id": 2, "file_name": "img2.jpg", "width": 120, "height": 100},
                {"id": 3, "file_name": "img3.jpg", "width": 120, "height": 100},
            ],
            "categories": [{"id": 1, "name": cat_names[0]}, {"id": 2, "name": cat_names[1]}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0},
                {"id": 2, "image_id": 2, "category_id": 2, "bbox": [20, 20, 35, 35], "area": 1225, "iscrowd": 0},
                {"id": 3, "image_id": 3, "category_id": 1, "bbox": [30, 15, 30, 30], "area": 900, "iscrowd": 0},
            ],
        }
    )
    dt_a = gt.load_res(
        [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},
            {"image_id": 2, "category_id": 2, "bbox": [25, 20, 35, 35], "score": 0.7},
            {"image_id": 3, "category_id": 1, "bbox": [70, 50, 25, 25], "score": 0.8},
        ]
    )
    dt_b = gt.load_res(
        [
            {"image_id": 1, "category_id": 1, "bbox": [12, 10, 40, 40], "score": 0.95},
            {"image_id": 2, "category_id": 2, "bbox": [20, 20, 35, 35], "score": 0.92},
            {"image_id": 3, "category_id": 1, "bbox": [30, 15, 30, 30], "score": 0.88},
        ]
    )
    ev_a = COCOeval(gt, dt_a, "bbox")
    ev_b = COCOeval(gt, dt_b, "bbox")
    if custom_iou_thrs is not None:
        ev_a.params.iou_thrs = custom_iou_thrs
        ev_b.params.iou_thrs = custom_iou_thrs
    if evaluated:
        ev_a.evaluate()
        ev_b.evaluate()
    return ev_a, ev_b


def test_happy_path_self_contained_html_and_file_write(tmp_path):
    ev_a, ev_b = _make_pair()
    out_path = tmp_path / "diff.html"
    doc = compare_html(ev_a, ev_b, out_path, name_a="Baseline", name_b="Candidate")

    assert out_path.read_text(encoding="utf-8") == doc
    assert doc.startswith("<!DOCTYPE html>")
    assert "Baseline" in doc
    assert "Candidate" in doc
    assert "<svg" in doc
    assert 'id="cat-table"' in doc
    assert "@media print" in doc
    # Zero external script/stylesheet/font requests.
    assert not re.search(r'<(script|link)[^>]+(src|href)=["\']https?://', doc, re.I)
    # Standard COCO run shows no provenance caveat banner and uses calm protocol text.
    assert '<div class="caveat-banner"' not in doc
    assert "Benchmark-standard" in doc
    assert "pill-accent" not in doc
    assert 'data-provenance="parity_verified"' in doc


def test_bootstrap_cis_and_precomputed_comparison():
    ev_a, ev_b = _make_pair()
    comp = compare(ev_a, ev_b, n_bootstrap=30, seed=7, confidence=0.95)
    doc_pre = compare_html(ev_a, ev_b, comparison=comp, name_a="A", name_b="B")
    doc_fresh = compare_html(ev_a, ev_b, n_bootstrap=30, seed=7, confidence=0.95, name_a="A", name_b="B")

    assert doc_pre == doc_fresh
    assert "30 bootstrap" in doc_pre
    assert "P(B&gt;A)" in doc_pre
    assert "95% CI" in doc_pre


def test_provenance_caveat_banner_on_non_standard_params():
    ev_a, ev_b = _make_pair(custom_iou_thrs=[0.5, 0.75])
    doc = compare_html(ev_a, ev_b)

    assert '<div class="caveat-banner"' in doc
    assert "not leaderboard-comparable" in doc
    assert "non-standard" in doc
    assert 'data-provenance="extension"' in doc


def test_html_and_script_json_escaping():
    malicious_name = '<script>alert("xss")</script>'
    malicious_cat = "a</script><img src=x onerror=alert(1)>"
    ev_a, ev_b = _make_pair(cat_names=(malicious_cat, "ok"))
    doc = compare_html(ev_a, ev_b, name_a=malicious_name, name_b="Safe")

    assert malicious_name not in doc
    assert malicious_cat not in doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in doc
    assert "\\u003c/script\\u003e" in doc


def test_images_dir_embeds_crops_and_respects_max_crops(tmp_path):
    pil_image = pytest.importorskip("PIL.Image")
    for fname in ("img1.jpg", "img2.jpg", "img3.jpg"):
        pil_image.new("RGB", (120, 100), color=(90, 110, 130)).save(tmp_path / fname)

    ev_a, ev_b = _make_pair()
    doc = compare_html(ev_a, ev_b, images_dir=tmp_path, max_crops=2)
    assert 'id="gallery"' in doc
    assert "data:image/jpeg;base64," in doc
    assert doc.count('class="crop-card"') == 2
    assert 'class="box-tp"' in doc or 'class="box-fp"' in doc or 'class="box-fn"' in doc

    doc_zero = compare_html(ev_a, ev_b, images_dir=tmp_path, max_crops=0)
    assert 'id="gallery"' not in doc_zero
    assert "data:image/jpeg;base64," not in doc_zero


def test_images_dir_errors(tmp_path):
    pytest.importorskip("PIL.Image")
    ev_a, ev_b = _make_pair()
    with pytest.raises(FileNotFoundError):
        compare_html(ev_a, ev_b, images_dir=tmp_path / "missing")
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi")
    with pytest.raises(NotADirectoryError):
        compare_html(ev_a, ev_b, images_dir=file_path)


def test_images_dir_missing_pillow_raises_import_error(tmp_path, monkeypatch):
    ev_a, ev_b = _make_pair()
    real_import = builtins.__import__

    def block_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pil)
    with pytest.raises(ImportError, match="Pillow is required"):
        compare_html(ev_a, ev_b, images_dir=tmp_path)
    # max_crops=0 must not require Pillow.
    doc_zero = compare_html(ev_a, ev_b, images_dir=tmp_path, max_crops=0)
    assert 'id="gallery"' not in doc_zero


def test_error_kinds():
    ev_a, ev_b = _make_pair(evaluated=False)
    with pytest.raises(RuntimeError):
        compare_html(ev_a, ev_b)
    # Even with a precomputed comparison dict, unevaluated evaluators must raise RuntimeError.
    with pytest.raises(RuntimeError):
        compare_html(
            ev_a,
            ev_b,
            comparison={
                "metric_keys": [],
                "metrics_a": {},
                "metrics_b": {},
                "deltas": {},
                "per_category": [],
                "num_images": 3,
            },
        )

    ev_a, ev_b = _make_pair(evaluated=True)
    with pytest.raises(TypeError):
        compare_html("not_an_eval", ev_b)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compare_html(ev_a, ev_b, max_crops=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="crop_iou_thr"):
        compare_html(ev_a, ev_b, crop_iou_thr=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="crop_score_thr"):
        compare_html(ev_a, ev_b, crop_score_thr=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="theme"):
        compare_html(ev_a, ev_b, theme="sepia")
    with pytest.raises(ValueError, match="max_crops"):
        compare_html(ev_a, ev_b, max_crops=-1)
    with pytest.raises(ValueError, match="crop_iou_thr"):
        compare_html(ev_a, ev_b, crop_iou_thr=0.0)
    with pytest.raises(ValueError, match="crop_score_thr"):
        compare_html(ev_a, ev_b, crop_score_thr=1.5)
    with pytest.raises(ValueError, match="missing required key"):
        compare_html(ev_a, ev_b, comparison={"metric_keys": []})
    stale_comp = compare(ev_a, ev_b)
    stale_comp["num_images"] = 999
    with pytest.raises(ValueError, match="num_images"):
        compare_html(ev_a, ev_b, comparison=stale_comp)


def test_import_has_no_optional_dependencies():
    code = (
        "import sys, hotcoco; "
        "assert 'hotcoco.plot' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules; "
        "assert 'PIL' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert hasattr(hotcoco, "compare_html")


def test_sig_badge_aligned_in_kpi_head():
    ev_a, ev_b = _make_pair()
    comp = compare(ev_a, ev_b, n_bootstrap=30, seed=42)
    # Force a significant positive CI on AP so sig + renders deterministically.
    comp["ci"]["AP"] = {"lower": 0.01, "upper": 0.05, "confidence": 0.95, "prob_positive": 1.0, "std_err": 0.01}
    doc = compare_html(ev_a, ev_b, comparison=comp)
    assert re.search(
        r'<div class="kpi-head"><span class="kpi-label">AP</span><span class="sig-badge sig-up">sig \+</span></div>',
        doc,
    )


def test_partial_overlap_is_non_mutating_and_matches_shared_run():
    ev_a, ev_b = _make_pair()
    ev_a.params.img_ids = [1, 2]
    ev_b.params.img_ids = [2, 3]
    ev_a.evaluate()
    ev_b.evaluate()
    assert ev_a.eval is None and ev_b.eval is None

    doc_overlap = compare_html(ev_a, ev_b)
    # Neither evaluator is mutated (ev.eval stays None).
    assert ev_a.eval is None and ev_b.eval is None

    # Compare against evaluators restricted strictly to shared image [2].
    ev_a_s, ev_b_s = _make_pair(evaluated=False)
    ev_a_s.params.img_ids = [2]
    ev_b_s.params.img_ids = [2]
    ev_a_s.evaluate()
    ev_b_s.evaluate()
    doc_shared = compare_html(ev_a_s, ev_b_s)

    def extract_payload(html_doc: str) -> str:
        m = re.search(r"const data = (\{.*?\});", html_doc)
        assert m
        return m.group(1)

    assert extract_payload(doc_overlap) == extract_payload(doc_shared)
    # TIDE SVG bars and labels match too.
    tide_a = re.search(r"TIDE Error Impact Diff.*?</section>", doc_overlap, re.S)
    tide_b = re.search(r"TIDE Error Impact Diff.*?</section>", doc_shared, re.S)
    assert tide_a and tide_b and tide_a.group(0) == tide_b.group(0)


def test_post_evaluate_param_sync_and_self_compare():
    ev_a, ev_b = _make_pair()
    ev_a.params.iou_thrs = [0.5]
    with pytest.raises(ValueError, match="iou_thrs mismatch"):
        compare_html(ev_a, ev_b)
    with pytest.raises(ValueError, match="iou_thrs mismatch"):
        compare(ev_a, ev_b)
    # Self-comparison must work without borrow conflicts.
    doc_self = compare_html(ev_b, ev_b)
    assert "Benchmark-standard" in doc_self


def test_snapped_tide_and_gallery_iou_and_score_filtered_counts(tmp_path):
    pil_image = pytest.importorskip("PIL.Image")
    for fname in ("img1.jpg", "img2.jpg", "img3.jpg"):
        pil_image.new("RGB", (120, 100), color=(90, 110, 130)).save(tmp_path / fname)

    ev_a, ev_b = _make_pair(custom_iou_thrs=[0.75])
    doc = compare_html(ev_a, ev_b, images_dir=tmp_path, crop_iou_thr=0.5, crop_score_thr=0.85)
    assert "(IoU 0.75)" in doc
    assert "IoU 0.75 · score ≥ 0.85" in doc
    # On img2, model A has only score 0.7 (filtered out at 0.85), so its pane shows 0 TP / 0 FP / 1 FN.
    assert "TP 0 · FP 0 · FN 1" in doc


def test_gallery_path_traversal_symlink_escape_and_filename_escaping(tmp_path):
    pil_image = pytest.importorskip("PIL.Image")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    outside = tmp_path / "outside.jpg"
    pil_image.new("RGB", (60, 60), color=(200, 10, 10)).save(outside)
    pil_image.new("RGB", (60, 60), color=(10, 10, 200)).save(img_dir / "safe_<b>.jpg")
    symlink_path = img_dir / "escape.jpg"
    symlink_path.symlink_to(outside)

    gt = COCO(
        {
            "images": [
                {"id": 1, "file_name": "../outside.jpg", "width": 60, "height": 60},
                {"id": 2, "file_name": str(outside), "width": 60, "height": 60},
                {"id": 3, "file_name": "escape.jpg", "width": 60, "height": 60},
                {"id": 4, "file_name": "safe_<b>.jpg", "width": 60, "height": 60},
            ],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [
                {"id": i, "image_id": i, "category_id": 1, "bbox": [5, 5, 20, 20], "area": 400, "iscrowd": 0}
                for i in (1, 2, 3, 4)
            ],
        }
    )
    dt_a = gt.load_res(
        [{"image_id": i, "category_id": 1, "bbox": [35, 35, 20, 20], "score": 0.9} for i in (1, 2, 3, 4)]
    )
    dt_b = gt.load_res([{"image_id": i, "category_id": 1, "bbox": [5, 5, 20, 20], "score": 0.9} for i in (1, 2, 3, 4)])
    ev_a = COCOeval(gt, dt_a, "bbox")
    ev_b = COCOeval(gt, dt_b, "bbox")
    ev_a.evaluate()
    ev_b.evaluate()

    doc = compare_html(ev_a, ev_b, images_dir=img_dir, max_crops=4)
    assert doc.count('class="crop-card"') == 1
    assert "safe_&lt;b&gt;.jpg" in doc
    assert "safe_<b>.jpg" not in doc
    assert "outside.jpg" not in doc
    assert "escape.jpg" not in doc


def test_gallery_backfills_corrupt_image(tmp_path):
    pil_image = pytest.importorskip("PIL.Image")
    (tmp_path / "img1.jpg").write_bytes(b"not a jpeg")
    (tmp_path / "img2.jpg").write_bytes(b"also corrupt")
    pil_image.new("RGB", (120, 100), color=(90, 110, 130)).save(tmp_path / "img3.jpg")

    ev_a, ev_b = _make_pair()
    doc = compare_html(ev_a, ev_b, images_dir=tmp_path, max_crops=1)
    assert doc.count('class="crop-card"') == 1
    assert "img3.jpg" in doc


def test_gallery_equal_f1_extra_error_badged_regression(tmp_path):
    pil_image = pytest.importorskip("PIL.Image")
    pil_image.new("RGB", (100, 100), color=(100, 100, 100)).save(tmp_path / "zero.jpg")

    gt = COCO(
        {
            "images": [{"id": 1, "file_name": "zero.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}
            ],
        }
    )
    dt_a = gt.load_res([{"image_id": 1, "category_id": 1, "bbox": [70, 70, 20, 20], "score": 0.9}])
    dt_b = gt.load_res(
        [
            {"image_id": 1, "category_id": 1, "bbox": [70, 70, 20, 20], "score": 0.9},
            {"image_id": 1, "category_id": 1, "bbox": [40, 40, 20, 20], "score": 0.8},
        ]
    )
    ev_a = COCOeval(gt, dt_a, "bbox")
    ev_b = COCOeval(gt, dt_b, "bbox")
    ev_a.evaluate()
    ev_b.evaluate()

    doc = compare_html(ev_a, ev_b, images_dir=tmp_path, max_crops=1)
    assert "Regression · Δerr +1" in doc
    assert "Tie ·" not in doc


def test_diff_html_css_tokens_match_cyanotype():
    """compare_html derives both light and dark CSS tokens from theme.py."""
    from hotcoco.diff_html import _build_css
    from hotcoco.plot.theme import CHROME, CHROME_DARK, EVAL_COLORS, EVAL_COLORS_DARK, SERIES_COLORS, SERIES_COLORS_DARK

    def same(a: str, b: str) -> bool:
        return a.strip().lstrip("#").lower() == b.strip().lstrip("#").lower()

    css = _build_css()
    root_block = re.search(r":root\s*\{(.*?)\n\}", css, re.S)
    dark_block = re.search(r'\[data-theme="dark"\]\s*\{(.*?)\n\}', css, re.S)
    assert root_block and dark_block

    def parse(text: str) -> dict[str, str]:
        return {m.group(1): m.group(2).strip() for m in re.finditer(r"(--[\w-]+)\s*:\s*([^;]+);", text)}

    light, dark = parse(root_block.group(1)), parse(dark_block.group(1))
    assert same(light["--bg-base"], CHROME["background"])
    assert same(light["--bg-surface"], CHROME["plot_bg"])
    assert same(light["--accent"], SERIES_COLORS[0])
    assert same(light["--down"], SERIES_COLORS[1])
    assert same(light["--caveat"], SERIES_COLORS[4])
    assert same(light["--up"], SERIES_COLORS[8])
    assert same(light["--baseline"], SERIES_COLORS[9])
    for state in ("tp", "fp", "fn"):
        assert same(light[f"--{state}"], EVAL_COLORS[state])

    assert same(dark["--bg-base"], CHROME_DARK["background"])
    assert same(dark["--bg-surface"], CHROME_DARK["plot_bg"])
    assert same(dark["--accent"], SERIES_COLORS_DARK[0])
    assert same(dark["--down"], SERIES_COLORS_DARK[1])
    assert same(dark["--caveat"], SERIES_COLORS_DARK[4])
    assert same(dark["--up"], SERIES_COLORS_DARK[8])
    assert same(dark["--baseline"], SERIES_COLORS_DARK[9])
    for state in ("tp", "fp", "fn"):
        assert same(dark[f"--{state}"], EVAL_COLORS_DARK[state])

    assert not same(light["--accent"], EVAL_COLORS["fp"])
    assert not same(light["--caveat"], EVAL_COLORS["fp"])
    assert not same(dark["--accent"], EVAL_COLORS_DARK["fp"])
    assert not same(dark["--caveat"], EVAL_COLORS_DARK["fp"])
