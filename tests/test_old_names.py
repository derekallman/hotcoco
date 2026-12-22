"""The names that go away in hotcoco 2.0 warn, and no other name does.

In 2.0 a shim has the names its reference has and no others: pycocotools' on ``COCO``,
``COCOeval``, ``Params``, and ``mask``, and lvis-api's on ``LVIS`` and what ``LVISEval``
makes. The names come from the real pycocotools and lvis-api here, so a name one of
them has never warns, and a name hotcoco added is in ``GOES``, with what to use instead,
or in ``STAYS``, with why it does not warn. ``docs/getting-started/`` lists ``GOES`` for
the reader.
"""

from __future__ import annotations

import ast
import builtins
import copy
import inspect
import io
import json
import re
import sys
import textwrap
import warnings

import hotcoco
import numpy as np
import pycocotools.coco
import pycocotools.cocoeval
import pycocotools.mask
import pytest
from helpers import WORKSPACE
from hotcoco import (
    COCO,
    LVIS,
    COCOeval,
    HotcocoDeprecationWarning,
    LVISEval,
    LVISResults,
    Params,
    cli,
    detection,
    mask,
    panoptic,
    semantic,
    tracking,
)

lvis = pytest.importorskip("lvis")

GT = {
    "images": [
        {
            "id": i,
            "file_name": f"{i}.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
        }
        for i in (1, 2)
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [10, 10, 40, 40],
            "area": 1600,
            "iscrowd": 0,
            "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
        }
    ],
    "categories": [{"id": 1, "name": "thing", "frequency": "f", "image_count": 1, "isthing": 1}],
}
DT = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9}]
ANN = GT["annotations"][0]
SQUARE = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.uint8, order="F")


@pytest.fixture(autouse=True)
def quiet_stdout(monkeypatch):
    """Every summary table here is noise."""
    monkeypatch.setattr(sys, "stdout", io.StringIO())


def _gt():
    return COCO(copy.deepcopy(GT))


def _ev():
    """Run through summarize(), so every reader answers."""
    gt = _gt()
    ev = COCOeval(gt, gt.loadRes(copy.deepcopy(DT)), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


def _lvis_ev():
    gt = LVIS(copy.deepcopy(GT))
    ev = LVISEval(gt, LVISResults(gt, copy.deepcopy(DT)), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


def _panoptic():
    segments = {"id": 1, "category_id": 1, "iscrowd": 0, "area": 4}
    ev = panoptic.PanopticEval(classes=[{"id": 1, "name": "thing", "isthing": 1}])
    ev.update(*[[{"segmentation": SQUARE.astype(np.uint32), "segments_info": [dict(segments)]}]] * 2)
    ev.compute()
    return ev


def _semantic():
    ev = semantic.SemanticEval(2)
    ev.update(SQUARE, SQUARE)
    return ev


FRAME = {"boxes": [[0, 0, 10, 10]], "track_ids": [1]}
ROWS_OF_A_FRAME = [[1, 1, 0, 0, 10, 10]]


def _tracking():
    ev = tracking.TrackingEval(protocol="mot17")
    ev.update([{**FRAME, "labels": [1]}], [FRAME], sequence_id="walk")
    return ev


# What makes each surface, by the name its warnings give it.
SURFACES = {
    "COCO": _gt,
    "COCOeval": _ev,
    "Params": Params,
    "mask": lambda: mask,
    "PanopticEval": _panoptic,
    "SemanticEval": _semantic,
    "TrackingEval": _tracking,
}


def _call(*args, **kwargs):
    return lambda member, _: member(*args, **kwargs)


def _call_on_nothing(member, _):
    """Reads a file that is not there. The warning comes first."""
    with pytest.raises((OSError, ValueError)):
        member("missing")


def _call_on_nothing_twice(member, _):
    with pytest.raises(OSError):
        member("missing", "missing")


def _read(member, _):
    return member


# A name that is a method, called with these arguments; `_read` for an attribute.
_FORMAT_OUT = ("to_yolo", "to_voc", "to_cvat", "to_dota", "to_oid")
_FORMAT_IN = ("from_yolo", "from_voc", "from_cvat", "from_dota", "from_oid")
_ANALYSES = {
    "calibration": _call(),
    "confusion_matrix": _call(),
    "f_scores": _call(),
    "image_diagnostics": _call(),
    "slice_by": _call({"all": [1]}),
    "tide_errors": _call(),
}
_CAMEL_PARAMS = {
    "area_rng": "areaRng",
    "area_rng_lbl": "areaRngLbl",
    "cat_ids": "catIds",
    "img_ids": "imgIds",
    "iou_thrs": "iouThrs",
    "iou_type": "iouType",
    "max_dets": "maxDets",
    "rec_thrs": "recThrs",
    "use_cats": "useCats",
}


def _family_readers(cls):
    compute = f"{cls}.compute()"
    return {
        "provenance": (_call(), "Report.provenance"),
        "reference_deviations": (_call(), "Report.deviations"),
        "report": (_call(), compute),
        "results": (_call(), compute),
        "stats": (_read, "Report.metrics"),
        "summarize": (_call(), f"print() on the Report from {compute}"),
        "summary_lines": (_call(), f"str() of the Report from {compute}"),
    }


# surface -> name -> (how to use it, what the warning says to use).
GOES = {
    "COCO": {
        "ann_to_mask": (_call(ANN), "annToMask()"),
        "ann_to_rle": (_call(ANN), "annToRLE()"),
        "cap_detections_per_image": (_call(1), "Predictions.top_k()"),
        "cat_img_map": (_read, "catToImgs"),
        "create_index": (_call(), "createIndex()"),
        "filter": (_call(), "Dataset.filter()"),
        "from_arrays": (
            _call(GT["images"], GT["categories"], image_ids=[1], category_ids=[1], boxes=[[0, 0, 1, 1]]),
            "DetectionEval.update(), which takes the arrays of each image",
        ),
        "get_ann_ids": (_call(), "getAnnIds()"),
        "get_cat_ids": (_call(), "getCatIds()"),
        "get_img_ids": (_call(), "getImgIds()"),
        "healthcheck": (_call(), "Dataset.healthcheck()"),
        "img_ann_map": (_read, "imgToAnns"),
        "load_anns": (_call([1]), "loadAnns()"),
        "load_cats": (_call([1]), "loadCats()"),
        "load_imgs": (_call([1]), "loadImgs()"),
        "load_res": (_call(DT), "loadRes()"),
        "load_res_oid": (_call_on_nothing, "Predictions.from_oid()"),
        "load_warnings": (_read, "warnings.catch_warnings() around the load, which gives each as a DatasetWarning"),
        "merge": (lambda member, _: member([_gt()]), "Dataset.concat()"),
        "sample": (_call(n=1), "Dataset.sample()"),
        "save": (lambda member, tmp_path: member(str(tmp_path / "gt.json")), "Dataset.save()"),
        "split": (_call(), "Dataset.split()"),
        "stats": (_call(), "Dataset.stats()"),
        "update_anns": (_call(ids=[1], area=[2.0]), "the `area` argument of Annotations and Predictions"),
        **{name: (lambda member, tmp_path: member(str(tmp_path / "out")), f"Dataset.{name}()") for name in _FORMAT_OUT},
        **{name: (_call_on_nothing, f"Dataset.{name}()") for name in _FORMAT_IN},
    },
    "COCOeval": {
        **{name: (call, f"DetectionEval.{name}()") for name, call in _ANALYSES.items()},
        "coco_dt": (_read, "cocoDt"),
        "coco_gt": (_read, "cocoGt"),
        "eval_imgs": (_read, "evalImgs, which has None where there is nothing"),
        "get_results": (_call(), "DetectionEval.compute()"),
        "is_benchmark_standard": (_call(), "Report.provenance"),
        "metric_defs": (_call(), "Report.metrics and Report.params"),
        "metric_keys": (_call(), "Report.metrics"),
        "print_results": (_call(), "summarize()"),
        "provenance": (_call(), "Report.provenance"),
        "reference_deviations": (_call(), "Report.deviations"),
        "report": (_call(), "DetectionEval.compute()"),
        "results": (_call(), "DetectionEval.compute()"),
        "run": (_call(), "evaluate(), accumulate(), and summarize()"),
        "save_results": (lambda member, tmp_path: member(str(tmp_path / "r.json")), "Report.save()"),
        "summary_lines": (_call(), "str() of the Report from DetectionEval.compute()"),
        "virtual_cat_names": (_read, "Report.per_class"),
    },
    "Params": {
        **{old: (_read, new) for old, new in _CAMEL_PARAMS.items()},
        "expand_dt": (_read, "DetectionEval(expand_dt=)"),
    },
    "mask": {
        "bbox_iou": (_call([[0, 0, 1, 1]], [[0, 0, 1, 1]]), "hotcoco.primitives.bbox_iou()"),
        "fr_bbox": (_call([0, 0, 2, 2], 4, 4), "frBbox()"),
        "fr_poly": (_call([0, 0, 2, 0, 2, 2], 4, 4), "frPoly()"),
        "fr_py_objects": (_call([[0, 0, 2, 2]], 4, 4), "frPyObjects()"),
        "to_bbox": (_call(mask.encode(SQUARE)), "toBbox()"),
    },
    "PanopticEval": {
        **_family_readers("PanopticEval"),
        "evaluate": (_call(), "PanopticEval.compute()"),
        "run": (_call(), "print() on the Report from PanopticEval.compute()"),
    },
    "SemanticEval": _family_readers("SemanticEval"),
    "TrackingEval": {
        "benchmark": (_read, "TrackingEval.protocol"),
        "update_folders": (
            _call_on_nothing_twice,
            "Dataset.from_mot() and Predictions.from_mot(), and give both to TrackingEval.update()",
        ),
    },
}

# surface -> name -> why it does not warn, though the reference does not have it. The
# classes `StreamingEval`, `Hierarchy`, `CocoDetection`, and `CocoEvaluator` do not warn
# either.
_NATIVE = "the native API"
STAYS = {
    "COCO": {"browse": "experimental, and leaves with the browser's own package", "image_dir": "the browser's"},
    "COCOeval": {},
    "Params": {},
    "mask": {
        "frBbox": "pycocotools._mask has it",
        "frPoly": "pycocotools._mask has it",
        "rle_from_string": "nothing replaces it yet",
        "rle_to_string": "nothing replaces it yet",
    },
    "PanopticEval": {"compute": _NATIVE, "merge": _NATIVE, "update": _NATIVE, "eval_imgs": "nothing replaces it yet"},
    "SemanticEval": dict.fromkeys(
        ["class_names", "compute", "confusion", "merge", "n_images", "num_classes"]
        + ["update", "update_folders", "update_png"],
        _NATIVE,
    ),
    "TrackingEval": dict.fromkeys(
        ["clear_threshold", "compute", "geometry", "identity_threshold", "merge", "protocol"]
        + ["sequence_curves", "update"],
        _NATIVE,
    ),
}

# Forms of a call that go away while the name stays.
FORMS = {
    "loadRes(segmentation=)": (
        lambda: _gt().loadRes(np.array([[1, 0, 0, 1, 1, 0.5, 1]]), segmentation=[mask.encode(SQUARE)]),
        "Predictions(masks=)",
    ),
    "COCOeval(lvis_style=True)": (lambda: COCOeval(_gt(), _gt(), "bbox", lvis_style=True), "LVISEval()"),
    "COCOeval(oid_style=, hierarchy=)": (
        lambda: COCOeval(_gt(), _gt(), "bbox", oid_style=True),
        'DetectionEval(protocol="openimages")',
    ),
    "compare() on two COCOeval": (lambda: hotcoco.compare(_ev(), _ev()), "it on two DetectionEval"),
    "TrackingEval(benchmark=)": (
        lambda: tracking.TrackingEval(benchmark="MOT17"),
        'TrackingEval(protocol=), such as protocol="mot17"',
    ),
    "TrackingEval.update(name, gt, pred, num_frames=)": (
        lambda: tracking.TrackingEval().update("walk", ROWS_OF_A_FRAME, ROWS_OF_A_FRAME, num_frames=1),
        "TrackingEval.update(gt, pred), with a Dataset and Predictions or a list of each frame's objects",
    ),
}


def _public(obj):
    # `COCO` serves its index maps through `__getattr__`, which `dir` does not list.
    maps = {"imgToAnns", "catToImgs", "img_ann_map", "cat_img_map"} if isinstance(obj, COCO) else set()
    return {name for name in dir(obj) if not name.startswith("_")} | maps


def _reference(surface, tmp_path):
    """The reference's own object, with what its `__init__` sets."""
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(GT))
    if surface == "COCO":
        return pycocotools.coco.COCO(str(path))
    if surface == "COCOeval":
        return pycocotools.cocoeval.COCOeval(iouType="bbox")
    if surface == "Params":
        return pycocotools.cocoeval.Params(iouType="keypoints")
    if surface == "mask":
        return pycocotools.mask
    gt = lvis.LVIS(str(path))
    if surface == "LVIS":
        return gt
    ev = lvis.LVISEval(gt, lvis.LVISResults(gt, copy.deepcopy(DT)), "bbox")
    return ev if surface == "LVISEval" else ev.params


def _old_name_warnings(use):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        use()
    return [w for w in caught if issubclass(w.category, HotcocoDeprecationWarning)]


ROWS = [(surface, name) for surface, names in GOES.items() for name in names]


@pytest.mark.parametrize(("surface", "name"), ROWS, ids=[f"{s}.{n}" for s, n in ROWS])
def test_a_name_that_goes_away_says_what_to_use(surface, name, tmp_path):
    use, instead = GOES[surface][name]
    obj = SURFACES[surface]()
    seen = _old_name_warnings(lambda: use(getattr(obj, name), tmp_path))
    old = f"{surface}.{name}" + ("" if use is _read else "()")
    assert [str(w.message) for w in seen] == [f"hotcoco: {old} goes away in hotcoco 2.0; use {instead}"]
    # Reported on the caller's line, so the reader finds the call to change.
    assert seen[0].filename == __file__
    # Assigning is a use too.
    if surface == "Params":
        value = getattr(obj, _CAMEL_PARAMS.get(name, "useCats"))
        assert len(_old_name_warnings(lambda: setattr(obj, name, value))) == 1


@pytest.mark.parametrize("form", FORMS)
def test_a_form_that_goes_away_says_what_to_use(form):
    use, instead = FORMS[form]
    seen = _old_name_warnings(use)
    assert {str(w.message) for w in seen} == {f"hotcoco: {form} goes away in hotcoco 2.0; use {instead}"}
    assert {w.filename for w in seen} == {__file__}


@pytest.mark.parametrize("surface", ["COCO", "COCOeval", "Params", "mask"])
def test_every_name_pycocotools_does_not_have_is_decided(surface, tmp_path):
    ours = _public(SURFACES[surface]())
    added = ours - _public(_reference(surface, tmp_path))
    assert added == set(GOES[surface]) | set(STAYS[surface]), "put the new name in GOES or in STAYS"


@pytest.mark.parametrize("first", ["MOT17", "mot17", None])
def test_a_benchmark_by_position_is_the_old_form(first):
    """It came first, where the geometry is now."""
    form = "TrackingEval(benchmark=)"
    (seen,) = _old_name_warnings(lambda: tracking.TrackingEval(first))
    assert str(seen.message) == f"hotcoco: {form} goes away in hotcoco 2.0; use {FORMS[form][1]}"
    assert _old_name_warnings(lambda: tracking.TrackingEval("box", protocol="mot17")) == []


@pytest.mark.parametrize("surface", ["PanopticEval", "SemanticEval", "TrackingEval"])
def test_every_name_of_a_family_evaluator_is_decided(surface):
    assert _public(SURFACES[surface]()) == set(GOES[surface]) | set(STAYS[surface])


# How to call each method a reference and hotcoco both have.
CALLS = {
    "COCO": {
        "annToMask": (ANN,),
        "annToRLE": (ANN,),
        "createIndex": (),
        "getAnnIds": (),
        "getCatIds": (),
        "getImgIds": (),
        "info": (),
        "loadAnns": ([1],),
        "loadCats": ([1],),
        "loadImgs": ([1],),
        "loadNumpyAnnotations": (np.array([[1, 0, 0, 1, 1, 0.5, 1]]),),
        "loadRes": (DT,),
        "showAnns": ([],),
        "download": (),
    },
    "COCOeval": {"evaluate": (), "accumulate": (), "summarize": (), "computeIoU": (1, 1), "computeOks": (1, 1)},
    "Params": {"setDetParams": (), "setKpParams": ()},
    "mask": {
        "area": (mask.encode(SQUARE),),
        "decode": (mask.encode(SQUARE),),
        "encode": (SQUARE,),
        "frPyObjects": ([[0, 0, 2, 2]], 4, 4),
        "iou": ([[0, 0, 1, 1]], [[0, 0, 1, 1]], [0]),
        "merge": ([mask.encode(SQUARE)],),
        "toBbox": (mask.encode(SQUARE),),
    },
    "LVIS": {
        "ann_to_mask": (ANN,),
        "ann_to_rle": (ANN,),
        "download": (),
        "get_ann_ids": (),
        "get_cat_ids": (),
        "get_img_ids": (),
        "load_anns": ([1],),
        "load_cats": ([1],),
        "load_imgs": ([1],),
    },
    "LVISEval": {"evaluate": (), "accumulate": (), "summarize": (), "run": (), "get_results": (), "print_results": ()},
    "LVISEval.params": {},
}
OURS = {
    **SURFACES,
    "LVIS": lambda: LVIS(copy.deepcopy(GT)),
    "LVISEval": _lvis_ev,
    "LVISEval.params": lambda: _lvis_ev().params,
}


@pytest.mark.parametrize("surface", CALLS)
def test_no_name_a_reference_has_warns(surface, tmp_path):
    ours, theirs = OURS[surface](), _reference(surface, tmp_path)
    shared = _public(ours) & _public(theirs)
    # A comparison that found no names would pass for nothing.
    assert len(shared) >= 7
    methods = {name for name in shared if inspect.isroutine(getattr(theirs, name))}
    assert methods <= set(CALLS[surface]), "say how to call the new method"

    def use_all():
        for name in sorted(shared):
            member = getattr(ours, name)
            if name in methods:
                member(*copy.deepcopy(CALLS[surface][name]))
            elif surface.endswith("arams"):
                setattr(ours, name, member)

    assert [str(w.message) for w in _old_name_warnings(use_all)] == []


def test_the_lvis_names_stay_on_everything_lvis_makes():
    """lvis-api's datasets and params, however they are reached or copied."""

    def session():
        ev = _lvis_ev()
        for coco in (ev.cocoGt, ev.cocoDt, copy.deepcopy(LVIS(copy.deepcopy(GT))), LVISResults(LVIS(GT), DT)):
            assert coco.get_img_ids() == [1, 2]
        for copied in (ev, copy.deepcopy(ev)):
            copied.params.max_dets = [100]
            assert copied.params.max_dets == [100]
            copied.eval["params"].iou_thrs
        ev.params = Params("bbox")
        ev.params.img_ids = [1]
        copy.deepcopy(ev.params).img_ids

    assert [str(w.message) for w in _old_name_warnings(session)] == []
    # An extra is no more lvis-api's than it is pycocotools', and results load
    # through the class lvis-api has.
    assert len(_old_name_warnings(lambda: LVIS(GT).filter())) == 1
    (seen,) = _old_name_warnings(lambda: LVIS(GT).load_res(DT))
    assert "use LVISResults()" in str(seen.message)


def test_hotcocos_own_calls_say_nothing(tmp_path, monkeypatch):
    """The command line reads results through names that go away. Its user has no
    call to change."""
    gt, dt = tmp_path / "gt.json", tmp_path / "dt.json"
    gt.write_text(json.dumps(GT))
    dt.write_text(json.dumps(DT))
    files = ["--gt", str(gt), "--dt", str(dt)]
    seen = []
    for argv in (
        ["eval", *files, "--iou-type", "bbox", "--tide", "--calibration"],
        ["eval", *files, "--iou-type", "bbox", "--lvis"],
        ["stats", str(gt)],
        ["filter", str(gt), "--cat-ids", "1", "-o", str(tmp_path / "out.json")],
    ):
        monkeypatch.setattr(sys, "argv", ["coco", *argv])

        def main():
            try:
                cli.main()
            except SystemExit as exc:
                assert exc.code in (None, 0), argv

        seen += _old_name_warnings(main)
    assert [str(w.message) for w in seen] == []

    # By package, not by prefix: another project may be called hotcoco_something.
    for package, warned in (("hotcoco", 0), ("hotcoco.plot", 0), ("hotcoco_tools", 1), ("mine", 1), (None, 1), ("", 1)):
        code = compile("coco.get_ann_ids()", "caller.py", "exec")
        got = _old_name_warnings(lambda c=code, p=package: exec(c, {"__package__": p, "coco": _gt()}))
        assert len(got) == warned, package


def test_python_shows_it_to_the_one_who_can_change_the_call():
    """A ``DeprecationWarning``: shown in ``__main__`` and in tests, hidden in a library.
    And a ``HotcocoWarning``, so a filter on that catches it with the rest."""
    assert issubclass(HotcocoDeprecationWarning, hotcoco.HotcocoWarning)
    assert issubclass(HotcocoDeprecationWarning, DeprecationWarning)
    with warnings.catch_warnings(record=True) as seen:
        warnings.resetwarnings()
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("default", category=DeprecationWarning, module="__main__")
        for module in ("a_library", "__main__"):
            exec("coco.get_ann_ids()", {"__name__": module, "coco": _gt()})
    assert len(seen) == 1


def _resolve(dotted, surface):
    """What a name in a message refers to: on the class it names, or on the surface."""
    first, _, rest = dotted.partition(".")
    if first in ("hotcoco", "warnings"):
        obj = {"hotcoco": hotcoco, "warnings": warnings}[first]
        for part in rest.split("."):
            obj = getattr(obj, part)
        return obj
    for space in (hotcoco, detection, panoptic, semantic, tracking, builtins):
        if hasattr(space, first):
            obj = getattr(space, first)
            return getattr(obj, rest) if rest else obj
    return getattr(SURFACES[surface](), dotted)


def test_what_a_message_says_to_use_exists():
    messages = [(s, instead) for s, names in GOES.items() for _, instead in names.values()]
    messages += [("COCO", instead) for _, instead in FORMS.values()]
    checked = 0
    for surface, instead in messages:
        # `X.y`, `f(`, or a bare camelCase attribute.
        names = re.findall(r"[A-Za-z_]\w*(?:\.\w+)+|[A-Za-z_]\w*(?=\()|^\w+$", instead)
        for dotted in names:
            assert _resolve(dotted, surface) is not None, (instead, dotted)
        for name, keyword in re.findall(r"(\w+)\((\w+)=", instead):
            assert keyword in inspect.signature(_resolve(name, surface)).parameters, instead
        checked += len(names)
    assert checked >= len(messages)
    for cls in (hotcoco.Annotations, hotcoco.Predictions):
        assert "area" in inspect.signature(cls).parameters


def _is_a_copy(name, instead):
    """Whether the replacement is the reference's own name for the same thing."""
    word = re.match(r"\w+", instead).group()
    return name.replace("_", "").lower() == word.lower() or name in ("img_ann_map", "cat_img_map")


def test_the_docs_list_the_names_that_go_away():
    """Each name is in one table: a snake_case copy beside the name to use, on the
    migration page, and any other on the stability page. No name that stays is in one."""
    docs = WORKSPACE / "docs" / "getting-started"
    naming = (docs / "migration.md").read_text().split("## Method naming")[1].split("\n## ")[0]
    rows = re.findall(r"^\| `(\w+)` \| `([\w()]+)` \| `(\w+)(?:\(\))?` \|$", naming, re.M)
    copies = {
        (surface, instead.split(",")[0], name)
        for surface, names in GOES.items()
        for name, (_, instead) in names.items()
        if _is_a_copy(name, instead)
    }
    assert len(copies) >= 28 and set(rows) == copies

    section = (docs / "stability.md").read_text().split("## Names that go away in 2.0")[1].split("\n## ")[0]
    listed = {surface: set() for surface in GOES}
    forms = set()
    for surface, cell in re.findall(r"^\| `(\w+)` \| (.+?) \|", section, re.M):
        for quoted in re.findall(r"`([^`]+)`", cell):
            if re.fullmatch(r"\w+(\(\))?", quoted) and quoted not in ("compare()", "COCOeval"):
                listed[surface].add(quoted.removesuffix("()"))
            elif quoted != "COCOeval":
                forms.add(quoted)
    others = {
        surface: {name for name, (_, instead) in names.items() if not _is_a_copy(name, instead)}
        for surface, names in GOES.items()
    }
    assert listed == others
    assert forms == {form.removesuffix(" on two COCOeval") for form in FORMS}


# What a page's examples call these, where nothing on the page assigns them.
_USUAL = {"coco": "COCO", "coco_gt": "COCO", "coco_dt": "COCO", "ev": "COCOeval", "coco_eval": "COCOeval"}
_OLD_ARGUMENTS = {
    "COCOeval": {"lvis_style", "oid_style", "hierarchy"},
    "TrackingEval": {"benchmark"},
    "loadRes": {"segmentation"},
    "update": {"num_frames"},
}
_PAGES = sorted(
    path.relative_to(WORKSPACE).as_posix()
    for path in (WORKSPACE / "README.md", *(WORKSPACE / "docs").rglob("*.md"))
    if "```python" in path.read_text()
)
_NOTEBOOKS = sorted(path.relative_to(WORKSPACE).as_posix() for path in (WORKSPACE / "examples").glob("*.ipynb"))


class _OldNames(ast.NodeVisitor):
    """The names that go away in a page's examples, told apart by what they are used on.

    `gt.filter()` stays where `gt` is a `Dataset`, and goes away where it is a `COCO`.
    """

    def __init__(self):
        self.names, self.found = dict(_USUAL), set()

    def kind(self, node):
        if isinstance(node, ast.Name):
            return self.names.get(node.id, node.id)
        if isinstance(node, ast.Call):
            return self.kind(node.func)
        if not isinstance(node, ast.Attribute):
            return None
        on = self.kind(node.value)
        if on in ("hotcoco", "panoptic", "semantic", "tracking"):
            return node.attr
        if on == "COCOeval":
            return {"params": "Params", "cocoGt": "COCO", "cocoDt": "COCO"}.get(node.attr)
        return on if on == "COCO" else None  # `COCO.from_yolo()` and `coco.loadRes()` give another

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.names[target.id] = self.kind(node.value)

    def visit_Attribute(self, node):
        on = self.kind(node.value)
        if node.attr in GOES.get(on, ()):
            self.found.add((on, node.attr))
        self.generic_visit(node)

    def visit_Call(self, node):
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        old = _OLD_ARGUMENTS.get(name, set()) & {keyword.arg for keyword in node.keywords}
        self.found |= {(name, argument) for argument in old}
        # A benchmark by position, where the geometry is now.
        if name == "TrackingEval" and node.args and getattr(node.args[0], "value", None) != "box":
            self.found.add((name, "benchmark"))
        self.generic_visit(node)


def _old_names(page, text):
    """The names that go away in the Python examples of a page.

    A page under `docs/api/` documents such a name until it is gone. Its examples may use
    one in a section that has said so. The signatures on those pages are not Python.
    """
    reference = page.startswith("docs/api/")
    names, found, said, fence = _OldNames(), set(), {}, None
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if fence and fence[0].strip() == "```python":
                try:
                    tree = ast.parse(textwrap.dedent("\n".join(fence[1:])))
                except SyntaxError:
                    assert reference, f"{page}: an example that is not Python: {fence[1]}"
                    tree = ast.Module([], [])
                names.found = set()
                names.visit(tree)
                if not (reference and any(said.values())):
                    found |= names.found
            fence = None if fence else [line]
        elif fence:
            fence.append(line)
        elif heading := re.match(r"#+ ", line):
            said = {level: it for level, it in said.items() if level < len(heading[0])}
            said[len(heading[0])] = False
        elif said and re.search(r'#names-that-go-away-in-20|!!! warning ".* away .*2\.0"', line):
            said[max(said)] = True
    return found


def _code_of(notebook):
    """The code cells of a notebook, as a page has them, without the `%pip` lines."""
    cells = (cell for cell in json.loads(notebook)["cells"] if cell["cell_type"] == "code")
    return "".join(f"```python\n{re.sub('^%.*', '', ''.join(cell['source']), flags=re.M)}\n```\n" for cell in cells)


@pytest.mark.parametrize("page", [*_PAGES, *_NOTEBOOKS])
def test_no_example_uses_a_name_that_goes_away(page):
    """What a reader copies would warn on its first run."""
    text = (WORKSPACE / page).read_text()
    assert _old_names(page, _code_of(text) if page in _NOTEBOOKS else text) == set()


@pytest.mark.parametrize(
    ("page", "example", "old"),
    [
        ("README.md", "gt = COCO('a.json')\ngt.filter(cat_ids=[1])", {("COCO", "filter")}),
        ("README.md", "gt = Dataset.load('a.json')\ngt.filter(image_ids=[1])", set()),
        ("README.md", "dt = COCO.from_yolo('a').loadRes('b')\ndt.save('c')", {("COCO", "from_yolo"), ("COCO", "save")}),
        ("README.md", "ev.run()", {("COCOeval", "run")}),
        ("README.md", "ev = DetectionEval('box')\nev.tide_errors()", set()),
        ("README.md", "ev.params.max_dets = [1]", {("Params", "max_dets")}),
        ("README.md", "e = COCOeval(gt, dt, 'bbox', oid_style=True)", {("COCOeval", "oid_style")}),
        ("README.md", "ev.cocoGt.stats()\nev.stats[0]", {("COCO", "stats")}),
        (
            "README.md",
            "t = TrackingEval('MOT17')\nt.update_folders('a', 'b')",
            {("TrackingEval", "benchmark"), ("TrackingEval", "update_folders")},
        ),
        ("README.md", "t = tracking.TrackingEval()\nt.update('a', g, p, num_frames=3)", {("update", "num_frames")}),
        ("README.md", "t = TrackingEval('box', protocol='mot17')\nt.update(g, p, sequence_id='a')", set()),
    ],
)
def test_an_old_name_in_an_example_is_found(page, example, old):
    """`_old_names` tells the objects apart."""
    assert _old_names(page, f"# Page\n\n```python\n{example}\n```\n") == old


def test_a_reference_page_may_show_the_name_it_documents():
    """Only in the section that says it goes away, and only on a reference page."""
    example = "```python\nev.run()\n```\n"
    note = '!!! warning "These go away in 2.0"\n'
    assert _old_names("docs/api/a.md", f"## Old\n{note}### `run`\n{example}") == set()
    assert _old_names("docs/api/a.md", f"## Old\n{note}## New\n{example}") == {("COCOeval", "run")}
    assert _old_names("docs/guide/a.md", f"## Old\n{note}{example}") == {("COCOeval", "run")}
