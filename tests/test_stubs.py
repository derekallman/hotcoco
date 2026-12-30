"""Verify that __init__.pyi covers every public symbol in the hotcoco module.

Run with: uv run pytest tests/test_stubs.py -v
"""

from __future__ import annotations

import ast
import functools
import math
import sys
from pathlib import Path
from types import ModuleType

import hotcoco
import numpy as np
import pytest

STUB_PATH = Path(__file__).resolve().parent.parent / "python" / "hotcoco" / "__init__.pyi"


@functools.cache
def _parse_stub_names() -> dict[str, set[str]]:
    """Parse __init__.pyi: {class_name: {method_names}} plus top-level names."""
    return _parse_stub_file(STUB_PATH.name)


@functools.cache
def _parse_stub_file(filename: str) -> dict[str, set[str]]:
    """Parse a sibling .pyi file into {class_name: {member names}} plus "__top__"."""
    source = (STUB_PATH.parent / filename).read_text()
    tree = ast.parse(source)

    top_level: set[str] = set()
    classes: dict[str, set[str]] = {}

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_level.add(node.name)
        elif isinstance(node, ast.ClassDef):
            top_level.add(node.name)
            members: set[str] = set()
            for item in ast.iter_child_nodes(node):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
            classes[node.name] = members
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_level.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            # `NAME: type` — how a stub declares a module constant.
            top_level.add(node.target.id)

    return {"__top__": top_level, **classes}


def _public_names(obj: object) -> set[str]:
    """Public attribute names (no underscore prefix), excluding submodules.

    A submodule becomes an attribute of its package the moment anything
    imports it, so `hotcoco.cli` is a name here only if some earlier test
    happened to import it. Enumerating them in a skip-list made this check
    depend on test ordering — it passed file-by-file and failed on the full
    suite. Submodules carry their own stubs (checked below) or are pure
    Python that pyright reads from source, so none of them belong to the
    top-level stub contract.
    """
    return {
        name for name in dir(obj) if not name.startswith("_") and not isinstance(getattr(obj, name, None), ModuleType)
    }


def test_stub_file_exists():
    assert STUB_PATH.exists(), f"Missing stub file: {STUB_PATH}"


def test_py_typed_exists():
    py_typed = STUB_PATH.parent / "py.typed"
    assert py_typed.exists(), "Missing py.typed marker"


def test_top_level_exports_covered():
    """Every public name in hotcoco should appear in the stub."""
    stub_names = _parse_stub_names()["__top__"]
    runtime_names = _public_names(hotcoco)

    # Submodules (detection, metrics, primitives, mask, plot, browse, cli, ...)
    # are already excluded by _public_names; their contents are checked by the
    # tests below, or read from source by pyright for the pure-Python ones.
    #
    # "annotations" is the _Feature object bound by `from __future__ import
    # annotations` in __init__.py — a language directive, not public API.
    # The LVIS drop-in surface (LVIS, LVISEval, LVISeval, LVISResults) and the
    # torchvision one (CocoDetection, CocoEvaluator) are deliberately NOT here:
    # they are documented imports, so the stub must carry them or pyright
    # rejects `from hotcoco import LVISEval` in every LVIS example.
    skip = {"annotations"}
    runtime_names -= skip

    missing = runtime_names - stub_names
    assert not missing, f"Public names missing from stubs: {sorted(missing)}"


# pycocotools' and lvis-api's index maps on `COCO` are looked up in
# `__getattr__`, not declared as properties, so that a subclass may assign them
# (MMDetection's wrapper does: `self.img_ann_map = self.imgToAnns`).
FALLBACK_ATTRIBUTES = {"COCO": {"imgToAnns", "catToImgs", "img_ann_map", "cat_img_map"}}


@pytest.mark.parametrize(
    "name",
    [
        "COCO",
        "COCOeval",
        "Params",
        "Hierarchy",
        "Masks",
        "Class",
        "Classes",
        "Annotations",
        "Predictions",
        "Image",
        "Dataset",
        "Sequence",
    ],
)
def test_members_covered(name):
    """Each stubbed top-level object and its stub must list the same members.

    One parametrized case per object rather than identical functions: adding
    a class to the stub should be a one-line edit here, not a copy-paste that
    invites a drifting message. (`mask` moved to its own module stub — see
    test_mask_stub_matches_runtime.)

    Both directions are checked, and the second is the one that bites. A member
    missing from the stub is merely invisible to autocomplete; a member the stub
    invents that the extension never defines is worse, because an IDE offers it
    and the call raises `AttributeError` at runtime.
    """
    stub_members = _parse_stub_names().get(name, set())
    runtime_members = _public_names(getattr(hotcoco, name))

    missing = runtime_members - stub_members
    assert not missing, f"{name} members missing from stubs: {sorted(missing)}"

    # `_public_names` drops underscore-prefixed names, so compare like with like —
    # otherwise every stubbed `__init__` reads as a phantom.
    phantom = {m for m in stub_members if not m.startswith("_")} - runtime_members
    # Served by `__getattr__` and so absent from `dir()`; each must still read.
    fallback = FALLBACK_ATTRIBUTES.get(name, set())
    unreadable = sorted(m for m in fallback if not hasattr(getattr(hotcoco, name)(), m))
    assert not unreadable, f"{name} fallback attributes that do not read: {unreadable}"
    phantom -= fallback
    assert not phantom, f"{name} members stubbed but not defined: {sorted(phantom)}"


@pytest.mark.parametrize("name", ["LVISeval", "LVISResults", "CocoDetection", "CocoEvaluator"])
def test_dropin_class_methods_covered(name):
    """The LVIS / torchvision drop-in classes must be stubbed with their methods.

    Only the missing direction: these stubs also declare instance attributes
    (``self.coco``, ``self.ids``, ...) that ``dir()`` on the class cannot see,
    so the phantom check that works for the PyO3 classes would false-positive.
    The presence of the name itself is enforced by
    test_top_level_exports_covered, which no longer skip-lists this surface.
    """
    stub_members = _parse_stub_names().get(name)
    assert stub_members is not None, f"{name} missing from __init__.pyi"
    runtime_members = _public_names(getattr(hotcoco, name))
    missing = runtime_members - stub_members
    assert not missing, f"{name} members missing from stubs: {sorted(missing)}"


def test_mask_stub_matches_runtime():
    """mask.pyi must list exactly the runtime `hotcoco.mask` functions.

    The mask surface is stubbed as a submodule (mask.pyi) rather than a class
    in __init__.pyi, so `import hotcoco.mask` — the pycocotools migration
    form — type-checks. Both directions, same reasoning as
    test_members_covered.
    """
    stub_names = _stub_function_names("mask.pyi")
    runtime_members = _public_names(hotcoco.mask)

    missing = runtime_members - stub_names
    assert not missing, f"mask members missing from mask.pyi: {sorted(missing)}"

    phantom = {m for m in stub_names if not m.startswith("_")} - runtime_members
    assert not phantom, f"mask members stubbed but not defined: {sorted(phantom)}"


# ---------------------------------------------------------------------------
# Family namespaces
# ---------------------------------------------------------------------------


def test_detection_namespace_importable_both_ways():
    """`import hotcoco.detection` and `from hotcoco import detection` must agree.

    PyO3's `add_submodule` makes a submodule reachable as an *attribute* without
    registering it in `sys.modules`, so the `import x.y` form fails while
    `from x import y` works. That bit `hotcoco.mask`; this test keeps it from
    biting the family namespaces as panoptic, tracking, and concepts land.
    """

    import hotcoco.detection
    from hotcoco import detection

    assert "hotcoco.detection" in sys.modules
    assert detection is hotcoco.detection


@pytest.mark.parametrize("family", sorted(p.stem for p in STUB_PATH.parent.glob("*.pyi") if p.stem != "__init__"))
def test_a_stubbed_namespace_is_an_attribute_of_the_package_stub(family):
    """``hotcoco.semantic.SemanticEval`` type-checks only if ``__init__.pyi`` re-exports
    ``semantic``: a stub package shadows the runtime ``__init__.py``, so a checker sees
    only what the stub declares. Every sibling stub must be re-exported there."""
    reexported = {
        alias.name
        for node in ast.walk(ast.parse(STUB_PATH.read_text()))
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None
        for alias in node.names
        if alias.asname == alias.name
    }
    assert family in reexported, f"{family} is not re-exported by __init__.pyi"
    assert isinstance(getattr(hotcoco, family), ModuleType), family


def test_mask_importable_both_ways():
    """The regression that motivated the check above."""
    import hotcoco.mask
    from hotcoco import mask

    assert mask is hotcoco.mask
    assert hasattr(hotcoco.mask, "iou")


# The names the detection namespace defines itself, as every family namespace
# defines its evaluator. The rest are the top-level objects, re-exported.
DETECTION_OWN = {"DetectionEval"}


def test_detection_namespace_reexports_are_the_same_objects():
    """A re-export is the top-level object, not a parallel implementation."""
    from hotcoco import detection

    for name in set(detection.__all__) - DETECTION_OWN:
        assert getattr(detection, name) is getattr(hotcoco, name), f"hotcoco.detection.{name} is not hotcoco.{name}"
    for name in DETECTION_OWN:
        assert not hasattr(hotcoco, name), f"{name} belongs to hotcoco.detection, not the top level"


def test_detection_stub_matches_runtime():
    stub = ast.parse((STUB_PATH.parent / "detection.pyi").read_text())
    stubbed: set[str] = set()
    for node in ast.iter_child_nodes(stub):
        if isinstance(node, ast.ImportFrom):
            stubbed.update(alias.asname or alias.name for alias in node.names if alias.asname)
        elif isinstance(node, ast.ClassDef):
            stubbed.add(node.name)

    from hotcoco import detection

    missing = set(detection.__all__) - stubbed
    assert not missing, f"Names missing from detection.pyi: {sorted(missing)}"
    phantom = stubbed - set(detection.__all__)
    assert not phantom, f"Names stubbed in detection.pyi but not exported: {sorted(phantom)}"

    for cls in DETECTION_OWN:
        runtime_members = _public_names(getattr(detection, cls))
        stub_members = _parse_stub_file("detection.pyi")[cls]
        missing = runtime_members - stub_members
        assert not missing, f"{cls} members missing from stub: {sorted(missing)}"
        phantom = {m for m in stub_members if not m.startswith("_")} - runtime_members
        assert not phantom, f"{cls} members stubbed but not defined: {sorted(phantom)}"


# ---------------------------------------------------------------------------
# The functional layer
# ---------------------------------------------------------------------------


@functools.cache
def _stub_function_names(filename: str) -> set[str]:
    """Top-level `def` names declared in a sibling stub file."""
    tree = ast.parse((STUB_PATH.parent / filename).read_text())
    return {n.name for n in ast.iter_child_nodes(tree) if isinstance(n, ast.FunctionDef)}


def test_functional_layer_importable_both_ways():
    """`import hotcoco.metrics` must work, not only `from hotcoco import metrics`."""

    import hotcoco.metrics
    import hotcoco.primitives
    from hotcoco import metrics, primitives

    assert "hotcoco.metrics" in sys.modules
    assert "hotcoco.primitives" in sys.modules
    assert metrics is hotcoco.metrics
    assert primitives is hotcoco.primitives


def test_metrics_stub_matches_runtime():
    from hotcoco import metrics

    missing = set(metrics.__all__) - _stub_function_names("metrics.pyi")
    assert not missing, f"Names missing from metrics.pyi: {sorted(missing)}"


def test_metrics_facade_reexports_every_extension_function():
    """The facade is hand-maintained, so check the *other* direction too.

    `test_metrics_stub_matches_runtime` asserts stub >= __all__. Without this,
    adding a #[pyfunction] to crates/hotcoco-pyo3/src/metrics.rs and forgetting
    the two-line edit in metrics.py leaves it unreachable from Python with the
    whole suite green.
    """
    from hotcoco import metrics
    from hotcoco.hotcoco import metrics as _ext

    exported = {n for n in dir(_ext) if not n.startswith("_")}
    missing = exported - set(metrics.__all__)
    assert not missing, f"In the extension but not re-exported by metrics.py: {sorted(missing)}"


def test_primitives_stub_matches_runtime():
    from hotcoco import primitives

    missing = set(primitives.__all__) - _stub_function_names("primitives.pyi")
    assert not missing, f"Names missing from primitives.pyi: {sorted(missing)}"


def test_io_namespace_importable_both_ways_and_stub_matches_runtime():
    """`hotcoco.io` must be importable both ways, match `io.pyi` in both
    directions, and re-export every extension function."""
    import hotcoco.io
    from hotcoco import io
    from hotcoco.hotcoco import io as _ext

    assert "hotcoco.io" in sys.modules
    assert io is hotcoco.io

    stub_names = _parse_stub_file("io.pyi")["__top__"]
    missing_from_stub = set(io.__all__) - stub_names
    assert not missing_from_stub, f"Names missing from io.pyi: {sorted(missing_from_stub)}"
    phantom_in_stub = {n for n in stub_names if not n.startswith("_")} - set(io.__all__)
    assert not phantom_in_stub, f"Names stubbed in io.pyi but not exported: {sorted(phantom_in_stub)}"

    exported = {n for n in dir(_ext) if not n.startswith("_")}
    missing_from_facade = exported - set(io.__all__)
    assert not missing_from_facade, f"In the extension but not re-exported by io.py: {sorted(missing_from_facade)}"


FAMILIES = [("panoptic", "PanopticEval"), ("semantic", "SemanticEval"), ("tracking", "TrackingEval")]


@pytest.mark.parametrize(("family", "_cls"), FAMILIES)
def test_family_namespace_importable_both_ways(family, _cls):
    """Same check as for `detection`, for every family the extension adds."""
    import importlib

    module = importlib.import_module(f"hotcoco.{family}")
    assert f"hotcoco.{family}" in sys.modules
    assert module is getattr(hotcoco, family)


@pytest.mark.parametrize(("family", "cls"), FAMILIES)
def test_family_stub_matches_runtime(family, cls):
    """`<family>.pyi` lists every name the facade exports, and nothing more, and
    the evaluator class's members both ways."""
    import importlib

    module = importlib.import_module(f"hotcoco.{family}")
    stub = _parse_stub_file(f"{family}.pyi")
    missing = set(module.__all__) - stub["__top__"]
    assert not missing, f"Names missing from {family}.pyi: {sorted(missing)}"
    phantom = {n for n in stub["__top__"] if not n.startswith("_")} - set(module.__all__)
    assert not phantom, f"Names stubbed in {family}.pyi but not exported: {sorted(phantom)}"

    runtime_members = _public_names(getattr(module, cls))
    stub_members = stub[cls]
    missing = runtime_members - stub_members
    assert not missing, f"{cls} members missing from stub: {sorted(missing)}"
    phantom = {m for m in stub_members if not m.startswith("_")} - runtime_members
    assert not phantom, f"{cls} members stubbed but not defined: {sorted(phantom)}"


@pytest.mark.parametrize(("family", "_cls"), FAMILIES)
def test_family_facade_reexports_every_extension_name(family, _cls):
    import importlib

    module = importlib.import_module(f"hotcoco.{family}")
    ext = getattr(importlib.import_module("hotcoco.hotcoco"), family)
    exported = {n for n in dir(ext) if not n.startswith("_")}
    missing = exported - set(module.__all__)
    assert not missing, f"In the extension but not re-exported by {family}.py: {sorted(missing)}"


def test_functional_layer_needs_no_evaluator():
    """The whole point: metric functions callable on bare arrays.

    If these ever start requiring a COCOeval, the functional layer has collapsed
    back into the god object 1.0 pulled them out of.
    """
    from hotcoco import metrics, primitives

    assert metrics.average_precision([0.9, 0.1], [True, False], num_gt=2) > 0.0
    ece, mce = metrics.calibration_error([0.9] * 10, [True] * 5 + [False] * 5)
    assert ece == mce  # single occupied bin
    assert metrics.confusion_matrix([0, None], [0, 1], num_classes=2).shape == (3, 3)
    assert len(metrics.calibration_curve([0.5], [True], n_bins=4)) == 4
    pq, sq, rq = metrics.panoptic_quality(1.6, tp=2, fp=1, fn_=1)
    assert abs(pq - sq * rq) < 1e-12 and abs(sq - 0.8) < 1e-12
    assert metrics.panoptic_quality(0.0, 0, 0, 0) == (-1.0, -1.0, -1.0)
    assert metrics.mean_or_missing(1.5, 2) == 0.75
    assert metrics.mean_or_missing(0.0, 0) == -1.0
    assert metrics.is_missing(metrics.mean_or_missing(0.0, 0))
    rows, _ = primitives.lsap([[1.0, 2.0], [3.0, 4.0]])
    assert len(rows) == 2


def test_metric_functions_accept_numpy_arrays():
    """The module docstring advertises "lists or numpy arrays" — hold it to that.

    float64/bool arrays take the fast path in the bindings, and other numeric
    arrays (float32 from a detector) are cast by numpy in one pass. Strided
    views must be read too. Each must produce exactly the answer the list
    path produces for the same values.
    """
    from hotcoco import metrics

    scores = [0.9, 0.8, 0.7, 0.3]
    matched = [True, False, True, True]
    expected_ap = metrics.average_precision(scores, matched, num_gt=4)
    expected_cal = metrics.calibration_error(scores, matched)

    # Fast path: float64 and bool ndarrays.
    np_scores = np.array(scores)
    np_matched = np.array(matched)
    assert metrics.average_precision(np_scores, np_matched, num_gt=4) == expected_ap
    assert metrics.calibration_error(np_scores, np_matched) == expected_cal

    # float32 is cast by numpy. The calibration error reads the scores'
    # values, not only their order, so a lossy cast would show.
    f32 = np_scores.astype(np.float32)
    assert metrics.average_precision(f32, np_matched, num_gt=4) == expected_ap
    assert metrics.calibration_error(f32, np_matched) == metrics.calibration_error(f32.tolist(), matched)

    # Strided views must be read honestly, not rejected or miscopied.
    every_other = metrics.average_precision(np_scores[::2], np_matched[::2], num_gt=2)
    assert every_other == metrics.average_precision(scores[::2], matched[::2], num_gt=2)

    # Optional array parameters go through the same conversion.
    ig = np.array([False, True, False, False])
    assert metrics.average_precision(np_scores, np_matched, num_gt=4, ignored=ig) == metrics.average_precision(
        scores, matched, num_gt=4, ignored=ig.tolist()
    )

    curve_list = metrics.precision_recall_curve([1.0, 2.0], [0.0, 1.0], num_gt=3)
    curve_np = metrics.precision_recall_curve(np.array([1.0, 2.0]), np.array([0.0, 1.0]), num_gt=3)
    assert curve_list == curve_np

    # A 2-D array is not a flat argument list — it must raise, not flatten.

    with pytest.raises(TypeError):
        metrics.average_precision(np.zeros((2, 2)), np_matched, num_gt=4)


def test_metric_functions_reject_mismatched_arrays():
    """Parallel arrays of different lengths are a caller bug, not a silent truncation."""
    from hotcoco import metrics

    with pytest.raises(ValueError):
        metrics.average_precision([0.9, 0.8], [True], num_gt=1)
    with pytest.raises(ValueError):
        metrics.calibration_error([0.9, 0.8], [True])
    with pytest.raises(ValueError):
        metrics.confusion_matrix([0, 1], [0], num_classes=2)


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_lsap_takes_any_numeric_array(dtype):
    from hotcoco import primitives

    cost = np.array([[3.0, 1.0, 9.0], [2.0, 8.0, 4.0]])
    for got, want in zip(primitives.lsap(cost.astype(dtype)), primitives.lsap(cost)):
        np.testing.assert_array_equal(got, want)


def test_lsap_rejects_ragged_and_nan():

    from hotcoco import primitives

    with pytest.raises(ValueError):
        primitives.lsap([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError):
        primitives.lsap([[1.0, math.nan], [3.0, 4.0]])


def test_lvis_dropin_matches_lvis_api_spelling():
    """`from lvis import LVISEval` must work — capital E, as lvis-api spells it.

    hotcoco names the class `LVISeval` after pycocotools' `COCOeval`, but
    lvis-api exports `LVISEval`, and that is what Detectron2 and MMDetection
    import. Without the alias, `init_as_lvis()` registered a `lvis` module that
    the canonical import could not use.
    """

    saved = {name: mod for name, mod in sys.modules.items() if name.split(".")[0] == "lvis"}
    for name in saved:
        del sys.modules[name]  # the documented order: the shim before any import
    try:
        hotcoco.init_as_lvis()
        from lvis import LVIS, LVISEval, LVISResults

        assert LVISEval is hotcoco.LVISeval
        assert LVIS is hotcoco.COCO
        assert LVISResults is hotcoco.LVISResults
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == "lvis"]:
            del sys.modules[name]
        sys.modules.update(saved)


def test_dropin_supports_the_import_as_binding_form():
    """`import pycocotools.coco as pc` must work, not only `from … import`.

    The `import a.b as x` form binds via `getattr(a, "b")`, not
    `sys.modules["a.b"]`, so the sys.modules patch alone leaves it broken —
    found by the 1.0 third-party-consumer smoke test. The patch functions now
    also set the submodule names as attributes on the hotcoco module.

    The patch is undone on exit: unlike `lvis`, `pycocotools` is really
    installed in this venv, and the differential-parity tests in this same
    pytest process must keep importing the real one.
    """

    saved = {name: sys.modules.get(name) for name in list(sys.modules) if name.split(".")[0] in ("pycocotools", "lvis")}
    for name in saved:
        del sys.modules[name]  # the documented order: the shim before any import
    try:
        hotcoco.init_as_pycocotools()
        import pycocotools.coco as pc
        import pycocotools.cocoeval as pce
        import pycocotools.mask as pm

        assert pc.COCO is hotcoco.COCO
        assert pce.COCOeval is hotcoco.COCOeval
        assert pm.encode is hotcoco.mask.encode

        hotcoco.init_as_lvis()
        import lvis.eval as le

        assert le.LVISEval is hotcoco.LVISeval
    finally:
        for name in list(sys.modules):
            if name.split(".")[0] in ("pycocotools", "lvis"):
                del sys.modules[name]
        for name, mod in saved.items():
            if mod is not None:
                sys.modules[name] = mod


def _tiny_dataset():
    return {
        "images": [{"id": 1, "width": 100, "height": 100, "file_name": "a.jpg"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "area": 900, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
    }


def test_query_methods_accept_scalar_ids_like_pycocotools():
    """`coco.getAnnIds(img_id)` with a bare int must work — `_isArrayLike` parity.

    torchvision's ``CocoDetection`` calls exactly that; found by the 1.0
    third-party-consumer smoke test.
    """

    coco = hotcoco.COCO(_tiny_dataset())
    assert coco.get_ann_ids(1) == coco.get_ann_ids([1]) == [1, 2]
    assert coco.getAnnIds(1) == [1, 2]
    assert coco.get_img_ids(1, 1) == [1]
    assert coco.load_anns(1)[0]["id"] == 1
    assert coco.loadImgs(1)[0]["id"] == 1
    # A bare string must not be split into characters.
    assert coco.get_cat_ids("person") == [1]
    assert coco.getCatIds(catNms="dog") == [2]
    # The camelCase aliases must accept pycocotools' *keyword* spellings —
    # Detectron2 calls `getAnnIds(imgIds=…)`.
    assert coco.getAnnIds(imgIds=1) == [1, 2]
    assert coco.getAnnIds(imgIds=[1], catIds=[2]) == [2]
    assert coco.getImgIds(catIds=1) == [1]


def test_dataset_assignment_construction_flow():
    """`coco = COCO(); coco.dataset = d; coco.createIndex()` must work.

    That is how pycocotools consumers construct in-memory datasets —
    torchmetrics' pycocotools backend uses it verbatim, with image entries
    that carry only an ``id``. Found by the 1.0 smoke test.
    """

    coco = hotcoco.COCO()
    ds = _tiny_dataset()
    ds["images"] = [{"id": 1}]  # torchmetrics builds images as bare ids
    coco.dataset = ds
    coco.createIndex()
    assert coco.get_img_ids() == [1]
    assert coco.get_ann_ids(1) == [1, 2]


def test_cocoeval_accepts_pycocotools_constructor_keywords():
    """`COCOeval(cocoGt=gt, cocoDt=dt, iouType="bbox")` must work.

    pycocotools spells the keywords camelCase and torchmetrics passes
    ``iouType=``; found by the 1.0 smoke test. Mixing both spellings of one
    argument is an error, as is an unknown keyword.
    """

    gt = hotcoco.COCO(_tiny_dataset())
    dt = gt.load_res([{"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9}])

    ev = hotcoco.COCOeval(cocoGt=gt, cocoDt=dt, iouType="bbox")
    ev.run()
    assert ev.stats[0] >= 0.0

    with pytest.raises(TypeError):
        hotcoco.COCOeval(gt, dt, iou_type="bbox", iouType="bbox")
    with pytest.raises(TypeError):
        hotcoco.COCOeval(cocoGt=gt, cocoDt=dt, iouType="bbox", bogus=1)
    with pytest.raises(TypeError):
        hotcoco.COCOeval(cocoGt=gt, cocoDt=dt)


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------

# Stub file -> the module it describes. `detection.pyi` only re-exports.
SIGNATURE_STUBS = {
    "__init__.pyi": "hotcoco",
    "detection.pyi": "hotcoco.detection",
    "mask.pyi": "hotcoco.mask",
    "metrics.pyi": "hotcoco.metrics",
    "primitives.pyi": "hotcoco.primitives",
    "panoptic.pyi": "hotcoco.panoptic",
    "semantic.pyi": "hotcoco.semantic",
    "tracking.pyi": "hotcoco.tracking",
    "io.pyi": "hotcoco.io",
}

# Callables whose stub signature differs from the runtime one on purpose.
SIGNATURE_EXCEPTIONS = {
    # pycocotools' camelCase keywords arrive through **kwargs; the stub names them.
    "hotcoco.COCOeval.__init__"
}


def _stub_signature(fn: ast.FunctionDef) -> list[tuple[str, str, bool]]:
    a = fn.args
    pos = a.posonlyargs + a.args
    has_default = [False] * (len(pos) - len(a.defaults)) + [True] * len(a.defaults)
    params = [(p.arg, "positional", d) for p, d in zip(pos, has_default)]
    if a.vararg:
        params.append(("*" + a.vararg.arg, "var", False))
    params += [(p.arg, "keyword", d is not None) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg:
        params.append(("**" + a.kwarg.arg, "varkw", False))
    return params


def _runtime_signature(obj: object) -> list[tuple[str, str, bool]] | None:
    import inspect

    try:
        sig = inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    params = []
    for p in sig.parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            params.append(("*" + p.name, "var", False))
        elif p.kind is p.VAR_KEYWORD:
            params.append(("**" + p.name, "varkw", False))
        else:
            kind = "keyword" if p.kind is p.KEYWORD_ONLY else "positional"
            params.append((p.name, kind, p.default is not p.empty))
    return params


def _without_receiver(params: list[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    return params[1:] if params and params[0][0] in ("self", "cls") else params


def _signature_pairs(filename: str, module_name: str):
    """(qualified name, stub signature, runtime signature) for every callable in a stub."""
    import importlib
    import inspect

    module = importlib.import_module(module_name)
    for node in ast.parse((STUB_PATH.parent / filename).read_text()).body:
        if isinstance(node, ast.FunctionDef):
            candidates = [(node.name, node, getattr(module, node.name, None))]
        elif isinstance(node, ast.ClassDef) and hasattr(module, node.name):
            cls = getattr(module, node.name)
            candidates = []
            for item in node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                if item.name.startswith("__") and item.name != "__init__":
                    continue
                decorators = {ast.unparse(d) for d in item.decorator_list}
                if "property" in decorators or any(d.endswith((".setter", ".deleter")) for d in decorators):
                    continue
                if item.name == "__init__":
                    runtime = cls
                else:
                    static = inspect.getattr_static(cls, item.name, None)
                    runtime = getattr(cls, item.name) if isinstance(static, (staticmethod, classmethod)) else static
                candidates.append((f"{node.name}.{item.name}", item, runtime))
        else:
            continue
        for name, fn, runtime in candidates:
            if "overload" in {ast.unparse(d) for d in fn.decorator_list} or not callable(runtime):
                continue
            actual = _runtime_signature(runtime)
            if actual is not None:
                yield f"{module_name}.{name}", _without_receiver(_stub_signature(fn)), _without_receiver(actual)


def test_stub_signatures_match_runtime():
    """Every stubbed callable takes the parameters the runtime does: the same names,
    positional or keyword-only alike, with a default on the same ones.

    The tests above check names only, so a signature could drift with the suite
    green — `mask.bbox_iou`'s stub kept `iscrowd` required for a release after the
    function made it optional. Types are pyright's job; this checks the shape.
    """
    compared, drifted = 0, []
    for filename, module_name in SIGNATURE_STUBS.items():
        for name, stub, runtime in _signature_pairs(filename, module_name):
            compared += 1
            if name not in SIGNATURE_EXCEPTIONS and stub != runtime:
                drifted.append(f"{name}\n    stub:    {stub}\n    runtime: {runtime}")
    # A runtime that stopped exposing signatures would make this pass vacuously.
    assert compared > 120, f"only {compared} signatures compared"
    assert not drifted, "Stub signatures differ from the runtime:\n" + "\n".join(drifted)


def test_signature_exceptions_still_differ():
    """An exception that no longer differs is deleted, so the list stays honest."""
    pairs = {
        name: (stub, runtime)
        for filename, module_name in SIGNATURE_STUBS.items()
        for name, stub, runtime in _signature_pairs(filename, module_name)
    }
    stale = sorted(name for name in SIGNATURE_EXCEPTIONS if name in pairs and pairs[name][0] == pairs[name][1])
    missing = sorted(SIGNATURE_EXCEPTIONS - pairs.keys())
    assert not stale, f"no longer differ, delete from SIGNATURE_EXCEPTIONS: {stale}"
    assert not missing, f"not found, delete from SIGNATURE_EXCEPTIONS: {missing}"


# Set on the package by `init_as_pycocotools()` and `init_as_lvis()` so the
# `import pycocotools.coco as ...` binding form resolves. They go when the shims
# get modules of their own.
SHIM_ALIASES = {"coco", "cocoeval", "maskUtils", "eval", "results"}


def test_the_top_level_namespace_is_its_all():
    """Every public name `import hotcoco` binds is in `__all__`, and `__all__`
    holds nothing else: `hotcoco.annotations` was the `__future__` feature
    object, and `panoptic`, `semantic`, and `tracking` were left out."""
    assert set(hotcoco.__all__) <= vars(hotcoco).keys()
    assert {"detection", "io", "mask", "metrics", "panoptic", "primitives", "semantic", "tracking"} <= set(
        hotcoco.__all__
    )
    # A submodule binds on its first import (`hotcoco.plot`, the extension
    # `hotcoco.hotcoco`), so any of those may be present, and nothing else.
    stray = {
        n
        for n, v in vars(hotcoco).items()
        if not n.startswith("_")
        and n not in hotcoco.__all__
        and n not in SHIM_ALIASES
        and not (isinstance(v, ModuleType) and v.__name__.startswith("hotcoco."))
    }
    assert not stray, sorted(stray)


@pytest.mark.parametrize("family", ["detection", "io", "metrics", "panoptic", "primitives", "semantic", "tracking"])
def test_a_family_namespace_is_its_all(family):
    import importlib

    module = importlib.import_module(f"hotcoco.{family}")
    public = {n for n in vars(module) if not n.startswith("_")}
    assert public == set(module.__all__), sorted(public ^ set(module.__all__))
