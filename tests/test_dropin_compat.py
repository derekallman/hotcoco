"""hotcoco as a pycocotools drop-in.

The first part holds spellings hotcoco used to reject: each test calls hotcoco
and pycocotools with the same input and compares the results. The leniency
lives on the compatibility surfaces — ``COCO``'s camelCase getters and
``hotcoco.mask`` — while ``hotcoco.primitives`` stays strict;
``TestPrimitivesStayStrict`` pins that split.

The rest holds the drop-in surface itself: derived datasets keep the full API,
``annToRLE`` returns pycocotools' format, ``stats`` is ``[]`` before
``summarize()``, guards emit real Python warnings, the mask and LVIS objects
match pycocotools' and lvis-api's types, and the printed summary is
pycocotools' text — plus the findings from adopting hotcoco through
TorchMetrics (issue #5) and from ``tests/fuzz_dropin.py``.
"""

import contextlib
import copy
import io
import json
import pathlib
import re
import warnings

import hotcoco
import numpy as np
import pytest
from helpers import tiny_dataset, tiny_dt
from hotcoco import COCO, COCOeval, LVISeval, LVISResults, mask, primitives
from hotcoco import mask as hm

pycocotools = pytest.importorskip("pycocotools")
from pycocotools import mask as pm  # noqa: E402
from pycocotools.coco import COCO as PCOCO  # noqa: E402
from pycocotools.cocoeval import COCOeval as PCOCOeval  # noqa: E402


def dataset():
    # Listed out of id order, so an id-sorted getAnnIds fails the comparisons.
    return {
        "images": [
            {"id": 1, "width": 100, "height": 100, "file_name": "a.jpg"},
            {"id": 2, "width": 100, "height": 100, "file_name": "b.jpg"},
            {"id": 3, "width": 100, "height": 100, "file_name": "c.jpg"},
        ],
        "annotations": [
            {"id": 3, "image_id": 3, "category_id": 1, "bbox": [0, 0, 5, 5], "area": 25, "iscrowd": 0},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "area": 900, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 1},
        ],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
    }


def pycoco(ds, tmp_path):
    """pycocotools' COCO only loads from a file."""
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(ds))
    with contextlib.redirect_stdout(io.StringIO()):
        return PCOCO(str(path))


@pytest.fixture
def both(tmp_path):
    return COCO(dataset()), pycoco(dataset(), tmp_path)


# ---------------------------------------------------------------------------
# 1. COCO(pathlib.Path)
# ---------------------------------------------------------------------------


def test_coco_accepts_pathlike(tmp_path):
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(dataset()))
    assert isinstance(path, pathlib.Path)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = PCOCO(path)
    ours = COCO(path)
    assert ours.getAnnIds() == ref.getAnnIds()
    assert ours.getImgIds() == sorted(ref.getImgIds())


# ---------------------------------------------------------------------------
# 2. Integer flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", [0, 1, False, True, np.int64(0), np.int64(1), np.bool_(True)])
def test_get_ann_ids_iscrowd_int(both, flag):
    ours, ref = both
    assert ours.getAnnIds(iscrowd=flag) == ref.getAnnIds(iscrowd=flag)


@pytest.mark.parametrize("intersect", [0, 1, np.int64(1)])
def test_mask_merge_int_intersect(intersect):
    boxes = np.array([[0, 0, 10, 10], [5, 5, 10, 10]], dtype=np.float64)
    rles = pm.frPyObjects(boxes, 20, 20)
    assert hm.merge(rles, intersect) == pm.merge(rles, intersect)


# ---------------------------------------------------------------------------
# 3. areaRng=[] means "no range filter"
# ---------------------------------------------------------------------------


def test_get_ann_ids_empty_area_rng(both):
    ours, ref = both
    assert ours.getAnnIds(areaRng=[]) == ref.getAnnIds(areaRng=[])
    assert ours.getAnnIds(areaRng=()) == ours.getAnnIds()


# ---------------------------------------------------------------------------
# 3a. getAnnIds returns pycocotools' order
# ---------------------------------------------------------------------------


def unordered_dataset():
    """Several annotations per image, listed in neither id nor image order. Two areas
    sit exactly on bounds the queries use (20 and 1000), where pycocotools' strict
    ``<`` leaves them out."""
    rows = [  # id, image, category, area, iscrowd
        (7, 3, 2, 500, 0),
        (2, 1, 1, 50, 0),
        (9, 3, 1, 2000, 1),
        (4, 2, 2, 300, 0),
        (1, 3, 1, 80, 0),
        (8, 1, 2, 1200, 0),
        (3, 2, 1, 700, 1),
        (6, 1, 1, 10, 0),
        (5, 4, 2, 150, 0),
        (11, 2, 1, 1000, 0),
        (10, 4, 1, 20, 0),
    ]
    return {
        "images": [{"id": i, "width": 100, "height": 100} for i in (1, 2, 3, 4)],
        "annotations": [
            {"id": a, "image_id": i, "category_id": c, "bbox": [0, 0, 10, 10], "area": area, "iscrowd": crowd}
            for a, i, c, area, crowd in rows
        ],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
    }


ORDER_QUERIES = [
    {},
    {"imgIds": [3, 1]},
    {"imgIds": [2]},
    {"imgIds": [99]},
    {"catIds": [2]},
    {"catIds": [2, 1]},
    {"areaRng": [100, 1000]},
    {"iscrowd": 0},
    {"iscrowd": 1},
    {"imgIds": [3, 1], "catIds": [1]},
    {"imgIds": [1, 3], "areaRng": [20, 1500], "iscrowd": 0},
    {"catIds": [1], "areaRng": [20, 1500]},
    {"catIds": [2], "iscrowd": 0},
    {"imgIds": [3, 1, 2], "catIds": [1, 2], "areaRng": [20, 2500], "iscrowd": 0},
]
SNAKE_CASE = {"imgIds": "img_ids", "catIds": "cat_ids", "areaRng": "area_rng", "iscrowd": "iscrowd"}


@pytest.mark.parametrize("source", ["dict", "file"])
@pytest.mark.parametrize("query", ORDER_QUERIES, ids=lambda q: " ".join(f"{k}={v}" for k, v in q.items()) or "all")
def test_get_ann_ids_keeps_pycocotools_order(tmp_path, source, query):
    """Dataset order, image by image in ``imgIds`` order when that is given — through
    both loaders and both spellings."""
    ref = pycoco(unordered_dataset(), tmp_path)
    ours = COCO(unordered_dataset() if source == "dict" else str(tmp_path / "ref.json"))
    want = ref.getAnnIds(**query)
    assert ours.getAnnIds(**query) == want
    snake = {SNAKE_CASE[k]: bool(v) if k == "iscrowd" else v for k, v in query.items()}
    assert ours.get_ann_ids(**snake) == want


# ---------------------------------------------------------------------------
# 4. Id lists: any iterable of ints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [set, frozenset, lambda ids: dict.fromkeys(ids).keys(), tuple, list, np.array],
    ids=["set", "frozenset", "dict_keys", "tuple", "list", "ndarray"],
)
def test_id_lists_accept_any_iterable(both, make):
    ours, ref = both
    ids = make([1, 2])
    assert ours.getAnnIds(imgIds=ids) == ref.getAnnIds(imgIds=ids)
    assert ours.getAnnIds(catIds=ids) == ref.getAnnIds(catIds=ids)
    assert sorted(ours.getImgIds(imgIds=ids)) == sorted(ref.getImgIds(imgIds=ids))
    assert sorted(ours.getImgIds(catIds=make([1]))) == sorted(ref.getImgIds(catIds=make([1])))
    assert sorted(ours.getCatIds(catIds=ids)) == sorted(ref.getCatIds(catIds=ids))
    by_id = lambda xs: sorted(xs, key=lambda x: x["id"])  # noqa: E731
    assert by_id(ours.loadAnns(ids)) == by_id(ref.loadAnns(ids))
    assert by_id(ours.loadImgs(ids)) == by_id(ref.loadImgs(ids))
    assert by_id(ours.loadCats(ids)) == by_id(ref.loadCats(ids))
    # The snake_case methods share the extractor.
    assert ours.get_ann_ids(img_ids=ids) == ref.getAnnIds(imgIds=ids)


def test_id_list_rejects_non_int_items(both):
    ours, _ = both
    with pytest.raises(TypeError):
        ours.getAnnIds(imgIds=["a"])


# ---------------------------------------------------------------------------
# 5. mask.iou on boxes
# ---------------------------------------------------------------------------

BOXES = [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 10.0, 10.0], [50.0, 50.0, 4.0, 4.0]]


@pytest.mark.parametrize(
    "dt, gt",
    [
        (BOXES, BOXES[:2]),
        (np.array(BOXES), np.array(BOXES[:2])),
        (np.array(BOXES, dtype=np.int64), np.array(BOXES[:2], dtype=np.int64)),
        (np.array(BOXES, dtype=np.float32), np.array(BOXES[:2], dtype=np.float32)),
        (np.array(BOXES), BOXES[:2]),  # pycocotools converts a box list to an array first
        ([np.array(b) for b in BOXES], BOXES[:2]),
    ],
    ids=["lists", "float-arrays", "int-arrays", "float32-arrays", "array-and-list", "list-of-arrays"],
)
@pytest.mark.parametrize("iscrowd", [[0, 0], [0, 1], [False, True], np.array([1, 0])])
def test_mask_iou_on_boxes(dt, gt, iscrowd):
    ours = hm.iou(dt, gt, iscrowd)
    ref = pm.iou(dt, gt, iscrowd)
    assert isinstance(ours, np.ndarray)
    assert ours.dtype == np.float64
    np.testing.assert_array_equal(ours, ref)


def test_mask_iou_on_rles_unchanged():
    rles = pm.frPyObjects(np.array(BOXES), 64, 64)
    ours = hm.iou(rles, rles[:2], [0, 1])
    assert isinstance(ours, np.ndarray)
    np.testing.assert_array_equal(ours, pm.iou(rles, rles[:2], [0, 1]))


def test_mask_iou_rejects_mixed_kinds():
    rles = pm.frPyObjects(np.array(BOXES), 64, 64)
    with pytest.raises(Exception, match="same data type"):
        pm.iou(BOXES, rles, [0, 0, 0])
    with pytest.raises(TypeError, match="same kind"):
        hm.iou(BOXES, rles, [0, 0, 0])


def test_mask_iou_rejects_unrecognized_list():
    with pytest.raises(Exception, match="bounding box"):
        pm.iou([[1.0, 2.0]], BOXES, [0, 0, 0])
    with pytest.raises(TypeError, match="boxes"):
        hm.iou([[1.0, 2.0]], BOXES, [0, 0, 0])


def test_mask_iou_reads_a_generator_once():
    # The dispatch collects the argument once; re-iterating would see an
    # exhausted generator and return zero rows.
    ours = hm.iou((b for b in BOXES), BOXES[:2], [0, 1])
    np.testing.assert_array_equal(ours, pm.iou(BOXES, BOXES[:2], [0, 1]))


def test_mask_iou_empty_list_takes_other_kind():
    rles = pm.frPyObjects(np.array(BOXES), 64, 64)
    assert hm.iou([], BOXES, [0, 0, 0]).shape == (0, 3)
    assert hm.iou(rles, [], []).shape == (3, 0)


def test_mask_iou_takes_float_iscrowd():
    # A flag column read back from pandas is float.
    ours = hm.iou(BOXES, BOXES[:2], np.array([0.0, 1.0]))
    np.testing.assert_array_equal(ours, pm.iou(BOXES, BOXES[:2], [0, 1]))


def test_mask_iou_empty_side_is_empty():
    # pycocotools returns `[]`; hotcoco returns a (D, G) array with a zero
    # dimension. Both have length zero and iterate as empty.
    assert len(pm.iou([], BOXES, [0, 0, 0])) == 0
    out = hm.iou([], BOXES, [0, 0, 0])
    assert out.shape == (0, 3)
    assert hm.iou(BOXES, [], []).shape == (3, 0)


# ---------------------------------------------------------------------------
# 6. run() and print_results() go through sys.stdout
# ---------------------------------------------------------------------------


def _eval(lvis=False):
    gt = COCO(dataset())
    dt = gt.loadRes([{"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9}])
    return COCOeval(gt, dt, "bbox", lvis_style=lvis) if lvis else COCOeval(gt, dt, "bbox")


def test_run_table_reaches_redirect_stdout():
    ev = _eval()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.run()
    lines = buf.getvalue().splitlines()
    assert len(lines) == 12
    assert lines == ev.summary_lines()


def test_run_then_print_results_reach_capsys(capsys):
    ev = _eval()
    ev.run()
    capsys.readouterr()
    ev.print_results()
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 12
    assert out[0].split() == ["AP", "=", f"{ev.stats[0]:.3f}"]


def test_print_results_before_summarize_goes_through_python(capfd):
    ev = _eval()
    with pytest.warns(UserWarning, match="No results to print"):
        ev.print_results()
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "No results" not in captured.err


def test_run_matches_pycocotools_stats(tmp_path):
    gt_ds = dataset()
    dets = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9}]
    from pycocotools.cocoeval import COCOeval as PCOCOeval

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ref_gt = pycoco(gt_ds, tmp_path)
        ref = PCOCOeval(ref_gt, ref_gt.loadRes(dets), "bbox")
        ref.evaluate()
        ref.accumulate()
        ref.summarize()
    ref_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(" Average")]

    gt = COCO(gt_ds)
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.run()
    ours = buf.getvalue().splitlines()
    # Values, not whole lines: the label padding differs ("Precision (AP)" vs
    # pycocotools' "Precision  (AP)"), which is a separate question.
    assert [ln.rsplit("=", 1)[1] for ln in ours] == [ln.rsplit("=", 1)[1] for ln in ref_lines]
    assert [ln.split("@")[1] for ln in ours] == [ln.split("@")[1] for ln in ref_lines]


# ---------------------------------------------------------------------------
# The canonical layer stays strict
# ---------------------------------------------------------------------------


class TestPrimitivesStayStrict:
    def test_mask_iou_rejects_boxes(self):
        with pytest.raises(TypeError):
            primitives.mask_iou(BOXES, BOXES, [False] * 3)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
    def test_bbox_iou_takes_arrays(self, dtype):
        out = primitives.bbox_iou(np.array(BOXES, dtype=dtype), np.array(BOXES[:2], dtype=dtype), [False, True])
        np.testing.assert_array_equal(out, pm.iou(BOXES, BOXES[:2], [0, 1]))

    def test_bbox_iou_rejects_rles(self):
        rles = pm.frPyObjects(np.array(BOXES), 64, 64)
        with pytest.raises(TypeError):
            primitives.bbox_iou(rles, rles, [False] * 3)

    def test_snake_case_getter_keeps_bool_flag(self):
        coco = COCO(dataset())
        assert coco.get_ann_ids(iscrowd=True) == [2]
        with pytest.raises(TypeError):
            coco.get_ann_ids(iscrowd=0)
        with pytest.raises((TypeError, ValueError)):
            coco.get_ann_ids(area_rng=[])

    def test_mask_bbox_iou_is_the_primitive(self):
        dt, gt = [[0, 0, 4, 4], [2, 2, 4, 4]], [[0, 0, 4, 4], [1, 1, 2, 2]]
        got = hotcoco.mask.bbox_iou(dt, gt, [False, True])
        assert np.array_equal(got, primitives.bbox_iou(dt, gt, [False, True])) and got.dtype == np.float64


# ---------------------------------------------------------------------------
# evalImgs is pycocotools' K * A * I list
# ---------------------------------------------------------------------------


def _eval_imgs_dataset():
    """Three images, two categories; image 3 is empty and image 2 has no dog,
    so the list has holes in more than one row."""
    gt = {
        "images": [{"id": i, "width": 100, "height": 100} for i in (3, 1, 2)],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "area": 900, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5, 5, 40, 40], "area": 1600, "iscrowd": 0},
        ],
        "categories": [{"id": 2, "name": "dog"}, {"id": 1, "name": "person"}],
    }
    dt = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9},
        {"image_id": 2, "category_id": 2, "bbox": [50, 50, 20, 20], "score": 0.8},
    ]
    return gt, dt


@pytest.mark.parametrize("use_cats", [1, 0])
def test_eval_imgs_has_pycocotools_layout(tmp_path, use_cats):
    """torchvision reshapes `evalImgs` to (K, A, I); the holes have to be where
    pycocotools leaves them."""
    gt, dt = _eval_imgs_dataset()
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(gt))
    lists = []
    for coco_cls, eval_cls in ((COCO, COCOeval), (PCOCO, PCOCOeval)):
        with contextlib.redirect_stdout(io.StringIO()):
            coco = coco_cls(str(path))
            ev = eval_cls(coco, coco.loadRes([dict(d) for d in dt]), "bbox")
            ev.params.useCats = use_cats
            ev.evaluate()
        lists.append(ev.evalImgs)
    ours, theirs = lists
    assert len(ours) == len(theirs) == (2 if use_cats else 1) * 4 * 3
    assert [e is None for e in ours] == [e is None for e in theirs]
    assert any(e is None for e in ours) and any(e is not None for e in ours)
    for mine, ref in zip(ours, theirs):
        if ref is None:
            continue
        assert mine["image_id"] == ref["image_id"]
        assert mine["category_id"] == ref["category_id"]  # -1 with `useCats` off
        assert list(mine["aRng"]) == list(ref["aRng"])
        assert list(mine["dtIds"]) == list(ref["dtIds"]) and list(mine["gtIds"]) == list(ref["gtIds"])
    grid = np.asarray(ours).reshape(-1, 4, 3)
    assert grid.shape[0] == (2 if use_cats else 1)


def test_eval_imgs_snake_case_leaves_the_holes_out():
    gt, dt = _eval_imgs_dataset()
    coco = COCO(gt)
    ev = COCOeval(coco, coco.loadRes(dt), "bbox")
    assert ev.evalImgs == [] and ev.eval_imgs == []
    ev.evaluate()
    assert None not in ev.eval_imgs

    def by_slot(records):
        return sorted(records, key=lambda e: (e["category_id"], e["aRng"], e["image_id"]))

    assert by_slot(ev.eval_imgs) == by_slot(e for e in ev.evalImgs if e is not None)


# ---------------------------------------------------------------------------
# pycocotools.mask keyword names
# ---------------------------------------------------------------------------


def _same(a, b):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return np.array_equal(np.asarray(a), np.asarray(b))


def _mask_keyword_calls(m):
    bimask = np.asfortranarray(np.pad(np.ones((4, 6), np.uint8), 3))
    rle = m.encode(bimask)
    return {
        "encode": lambda: m.encode(bimask=bimask),
        "decode": lambda: m.decode(rleObjs=rle),
        "decode-list": lambda: m.decode(rleObjs=[rle, rle]),
        "area": lambda: m.area(rleObjs=rle),
        "toBbox": lambda: m.toBbox(rleObjs=[rle]),
        "merge": lambda: m.merge(rleObjs=[rle, rle], intersect=1),
        "iou": lambda: m.iou(dt=[rle], gt=[rle, rle], pyiscrowd=[0, 1]),
        "frPyObjects": lambda: m.frPyObjects(pyobj=[[1.0, 1.0, 8.0, 1.0, 8.0, 8.0]], h=10, w=12),
    }


@pytest.mark.parametrize("name", list(_mask_keyword_calls(pm)))
def test_mask_functions_take_pycocotools_keyword_names(name):
    assert _same(_mask_keyword_calls(hm)[name](), _mask_keyword_calls(pm)[name]())


def test_mask_functions_refuse_both_names_for_one_argument():
    rle = hm.encode(np.ones((3, 3), np.uint8))
    with pytest.raises(TypeError, match="got both 'rle' and 'rleObjs'"):
        hm.decode(rle, rleObjs=rle)
    with pytest.raises(TypeError, match="got both 'iscrowd' and 'pyiscrowd'"):
        hm.iou([rle], [rle], [0], pyiscrowd=[0])
    with pytest.raises(TypeError, match="missing 1 required argument: 'h'"):
        hm.frPyObjects(pyobj=rle)


# ---------------------------------------------------------------------------
# `info` and `licenses`: nothing evaluates them, and pycocotools reads any shape
# ---------------------------------------------------------------------------

_BLANK_INFO = dict.fromkeys(("year", "version", "description", "contributor", "url", "date_created"))

INFO_BLOCKS = [
    # Roboflow's exports write the year and version as strings.
    ({"year": "2017", "version": "1"}, {"year": 2017, "version": "1"}),
    ({"version": 1.0, "year": 2017.0}, {"year": 2017, "version": "1.0"}),
    ({"year": "unknown", "description": ["a"], "url": None}, {}),
    ({"year": -1, "contributor": True, "date_created": 20200101}, {"contributor": "true", "date_created": "20200101"}),
    ({"custom": {"a": 1}, "description": "kept"}, {"description": "kept"}),
    # Not an object: there is no info block.
    ("not a dict", None),
    ([1, 2], None),
    (7, None),
]
LICENSE_BLOCKS = [
    ([{"id": "3", "name": 5, "url": None}, "junk", {"name": "no id"}], [(3, "5", None), (0, "no id", None)]),
    ({"id": 1}, []),
    ("none", []),
]


def _saved_blocks(source, tmp_path):
    out = tmp_path / "out.json"
    hotcoco.COCO(source).save(str(out))
    saved = json.loads(out.read_text())
    return saved.get("info"), saved.get("licenses", [])


def _with_blocks(tmp_path, **blocks):
    dataset = {"images": [{"id": 1, "width": 10, "height": 10}], "annotations": [], "categories": [], **blocks}
    path = tmp_path / "in.json"
    path.write_text(json.dumps(dataset))
    return str(path), dataset


@pytest.mark.parametrize(("info", "kept"), INFO_BLOCKS, ids=[repr(i)[:30] for i, _ in INFO_BLOCKS])
def test_any_info_block_loads_the_same_from_a_file_and_a_dict(info, kept, tmp_path):
    path, dataset = _with_blocks(tmp_path, info=info)
    pycocotools.coco.COCO(path)  # the reference reads it
    from_file, _ = _saved_blocks(path, tmp_path)
    from_dict, _ = _saved_blocks(dataset, tmp_path)
    assert from_file == from_dict == (None if kept is None else {**_BLANK_INFO, **kept})


@pytest.mark.parametrize(("licenses", "kept"), LICENSE_BLOCKS, ids=[repr(b)[:30] for b, _ in LICENSE_BLOCKS])
def test_any_licenses_block_loads_the_same_from_a_file_and_a_dict(licenses, kept, tmp_path):
    path, dataset = _with_blocks(tmp_path, licenses=licenses)
    pycocotools.coco.COCO(path)
    _, from_file = _saved_blocks(path, tmp_path)
    _, from_dict = _saved_blocks(dataset, tmp_path)
    assert from_file == from_dict == [{"id": i, "name": n, "url": u} for i, n, u in kept]


# ---------------------------------------------------------------------------
# Derived datasets carry the full API (subclass-loss fix)
# ---------------------------------------------------------------------------


class TestDerivedDatasetsKeepFullApi:
    def test_split_results_have_browse(self):
        coco = COCO(tiny_dataset())
        train, val = coco.split(val_frac=0.5)
        assert hasattr(type(train), "browse")
        assert callable(type(val).browse)

    def test_all_derivation_paths_have_browse(self):
        coco = COCO(tiny_dataset())
        derived = [coco.filter(cat_ids=[1]), coco.sample(n=1), tiny_dt(coco), COCO.merge([coco])]
        for d in derived:
            assert hasattr(type(d), "browse"), f"{type(d)} lost browse()"

    def test_browse_without_deps_or_dir_raises_cleanly(self):
        """browse() reaches the Python implementation (not AttributeError)."""
        coco = COCO(tiny_dataset())
        with pytest.raises((ValueError, ImportError)):
            coco.browse()


# ---------------------------------------------------------------------------
# annToRLE returns pycocotools format
# ---------------------------------------------------------------------------


class TestAnnToRle:
    def test_ann_to_rle_pycocotools_format(self):
        ds = tiny_dataset()
        ds["annotations"][0]["segmentation"] = [[10.0, 10.0, 40.0, 10.0, 40.0, 40.0, 10.0, 40.0]]
        coco = COCO(ds)
        rle = coco.ann_to_rle(coco.anns[1])
        assert set(rle) == {"size", "counts"}
        assert rle["size"] == [100, 100]
        assert isinstance(rle["counts"], bytes)
        # Feeds straight back into the mask module, like pycocotools
        assert mask.decode(rle).sum() == mask.area(rle)
        assert coco.annToRLE(coco.anns[1]) == rle


# ---------------------------------------------------------------------------
# ev.stats: [] before summarize, ndarray after — and params copy docs hold
# ---------------------------------------------------------------------------


class TestStatsSemantics:
    def test_stats_empty_list_before_summarize(self):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        assert ev.stats == []

    def test_stats_ndarray_after_summarize(self):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        ev.run()
        stats = ev.stats
        assert isinstance(stats, np.ndarray)
        assert stats.dtype == np.float64
        assert stats.shape == (12,)
        # The pycocotools idiom this shape exists for:
        assert stats[0] >= 0.0

    def test_params_max_dets_is_a_list(self):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        assert ev.params.maxDets == [1, 10, 100]
        assert isinstance(ev.params.maxDets, list)
        # Whole-attribute assignment is the documented mutation path.
        ev.params.maxDets = [1, 10, 100, 200]
        assert ev.params.maxDets == [1, 10, 100, 200]


# ---------------------------------------------------------------------------
# Guards emit real Python warnings, not fd-2 writes
# ---------------------------------------------------------------------------


class TestGuardsWarn:
    """Which warning each guard emits is `tests/test_warning_categories.py`'s, one row per site."""

    def test_f_scores_before_accumulate_is_empty(self):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert ev.f_scores() == {}

    def test_no_warning_on_correct_order(self):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()


# ---------------------------------------------------------------------------
# Error types: converters route through to_pyerr
# ---------------------------------------------------------------------------


class TestErrorTypes:
    def test_from_voc_missing_dir_is_oserror(self):
        with pytest.raises(OSError):
            COCO.from_voc("/nonexistent/voc-dir")

    def test_from_yolo_missing_data_yaml_is_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="data.yaml"):
            COCO.from_yolo(str(tmp_path))

    def test_from_cvat_malformed_xml_is_value_error(self, tmp_path):
        bad = tmp_path / "annotations.xml"
        bad.write_text("<annotations><image name='a.jpg'")
        with pytest.raises(ValueError):
            COCO.from_cvat(str(bad))

    def test_compare_mismatched_params_is_value_error(self):
        gt = COCO(tiny_dataset())
        ev_a = COCOeval(gt, tiny_dt(gt), "bbox")
        ev_a.evaluate()
        ev_b = COCOeval(gt, tiny_dt(gt), "bbox")
        ev_b.params.iouThrs = [0.5]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # deliberate non-reference config
            ev_b.evaluate()
        with pytest.raises(ValueError):
            hotcoco.compare(ev_a, ev_b)


# ---------------------------------------------------------------------------
# mask module round-trip and dict-in/dict-out
# ---------------------------------------------------------------------------


class TestMaskSurface:
    def test_encode_decode_round_trip(self):
        m = np.zeros((10, 12), dtype=np.uint8, order="F")
        m[2:5, 3:7] = 1
        rle = mask.encode(m)
        assert isinstance(rle["counts"], bytes)
        assert (mask.decode(rle) == m).all()

    def test_encode_3d_round_trip(self):
        m = np.zeros((10, 12, 2), dtype=np.uint8, order="F")
        m[2:5, 3:7, 0] = 1
        m[6:9, 1:4, 1] = 1
        rles = mask.encode(m)
        assert isinstance(rles, list) and len(rles) == 2
        assert (mask.decode(rles) == m).all()

    def test_fr_py_objects_dict_in_dict_out(self):
        uncompressed = {"size": [10, 10], "counts": [50, 10, 40]}
        out = mask.frPyObjects(uncompressed, 10, 10)
        assert isinstance(out, dict), "dict input must give dict output (pycocotools parity)"
        outs = mask.frPyObjects([uncompressed], 10, 10)
        assert isinstance(outs, list) and len(outs) == 1


# ---------------------------------------------------------------------------
# LVIS drop-in objects construct the documented types
# ---------------------------------------------------------------------------


class TestLvisDropIn:
    def test_lviseval_returns_cocoeval(self):
        gt = COCO(tiny_dataset())
        ev = LVISeval(gt, tiny_dt(gt), "bbox")
        assert isinstance(ev, COCOeval)

    def test_lvisresults_returns_coco(self):
        gt = COCO(tiny_dataset())
        res = LVISResults(gt, [{"image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5], "score": 0.5}])
        assert isinstance(res, COCO)


# ---------------------------------------------------------------------------
# load_warnings
# ---------------------------------------------------------------------------


class TestLoadWarnings:
    def test_clean_load_has_no_warnings(self):
        assert COCO(tiny_dataset()).load_warnings == []

    def test_duplicate_ann_ids_are_reported(self):
        ds = tiny_dataset()
        ds["annotations"][1]["id"] = 1  # collide with the first
        with pytest.warns(hotcoco.DatasetWarning, match="duplicate annotation id"):
            coco = COCO(ds)
        assert any("annotation" in w for w in coco.load_warnings)

    def test_corner_pair_boxes_are_reported(self):
        # Boxes that fit the 100×100 images as [x1, y1, x2, y2] and run past
        # them as [x, y, w, h]: the mistake the troubleshooting page describes.
        gt = COCO(tiny_dataset())
        dets = [{"image_id": 1, "category_id": 1, "bbox": [60, 60, 90, 90], "score": 0.9}]
        with pytest.warns(hotcoco.DatasetWarning, match=r"1 of 1 detection boxes .* \[x1, y1, x2, y2\]"):
            gt.loadRes(dets)
        # The same box as [x, y, w, h] fits, and a clean load says nothing.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = gt.loadRes([{**dets[0], "bbox": [60, 60, 30, 30]}])
        assert res.load_warnings == []


# ---------------------------------------------------------------------------
# Issue #5: findings from adopting hotcoco through TorchMetrics
# ---------------------------------------------------------------------------


def _one_box_dataset():
    return {
        "images": [{"id": 0, "height": 10, "width": 10}],
        "categories": [{"id": 1, "name": "1"}],
        "annotations": [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 4, 4], "area": 16, "iscrowd": 0}],
    }


def _square_mask(dtype=np.uint8):
    m = np.zeros((10, 10), dtype=dtype)
    m[2:6, 2:6] = 1
    return np.asfortranarray(m)


class TestIssue5BytesCounts:
    """The reported symptom: identical masks scoring segm AP 0.0 when `counts` is bytes.

    The round-trip itself is pinned by `tests/test_parity.py`; this is the
    evaluation-level check that nothing else covers.
    """

    def test_segm_ap_is_one_for_identical_masks(self):
        rle = mask.encode(_square_mask())
        gt_ds, dt_ds = _one_box_dataset(), _one_box_dataset()
        gt_ds["annotations"][0]["segmentation"] = dict(rle)
        dt_ds["annotations"][0]["segmentation"] = dict(rle)
        dt_ds["annotations"][0]["score"] = 0.9
        ev = COCOeval(COCO(gt_ds), COCO(dt_ds), iou_type="segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        # A lone true positive's AP is what ``metrics.average_precision`` says
        # it is (pycocotools' guard term puts it an ulp under 1.0), to within
        # the summary mean's rounding.
        lone_tp = hotcoco.metrics.average_precision([1.0], [True], 1)
        assert ev.stats[0] == pytest.approx(lone_tp, abs=np.finfo(float).eps)


class TestIssue5MaskEncodeDtype:
    """The issue #5 cases end to end. `TestEncodeScan` in
    `tests/test_mask_parity.py` checks every layout and one-byte dtype against
    pycocotools."""

    def test_sliced_view_matches_contiguous(self):
        f_order = _square_mask()
        wide = np.zeros((10, 20), np.uint8)
        wide[:, 5:15] = f_order
        assert mask.encode(wide[:, 5:15]) == mask.encode(f_order)

    def test_int8_is_nonzero_foreground(self):
        m = _square_mask(np.int8)
        m[2, 2] = -1
        assert mask.encode(m) == mask.encode(_square_mask())


class TestIssue5MissingCategoryName:
    def test_missing_name_gets_placeholder_and_warns(self):
        ds = tiny_dataset()
        ds["categories"][0] = {"id": 1}
        with pytest.warns(hotcoco.DatasetWarning, match="without a name"):
            coco = COCO(ds)
        assert coco.loadCats(1)[0]["name"] == "cat_1"
        assert any("without a name" in w for w in coco.load_warnings)


class TestIssue5SummarizeOutput:
    """`summarize()` prints through `sys.stdout`, so Python-level redirection works,
    and its parameter warnings are Python warnings — emitted once, not also on fd 2."""

    @staticmethod
    def _evaluated(max_dets=None):
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        if max_dets:
            ev.params.maxDets = max_dets
        ev.evaluate()
        ev.accumulate()
        return ev

    def test_table_goes_through_sys_stdout(self, capsys):
        # capsys swaps sys.stdout, exactly as contextlib.redirect_stdout does.
        self._evaluated().summarize()
        out = capsys.readouterr().out.splitlines()
        assert len(out) == 12
        assert out[0].startswith(" Average Precision  (AP) @[ IoU=0.50:0.95")

    def test_param_warning_is_a_python_warning_only(self, capfd):
        ev = self._evaluated(max_dets=[1, 10, 500])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ev.summarize()
        assert [w for w in caught if "max_dets" in str(w.message)]
        assert "max_dets" not in capfd.readouterr().err


# ---------------------------------------------------------------------------
# Found by tests/fuzz_dropin.py: spellings pycocotools accepts
# ---------------------------------------------------------------------------


class _IntSub(int):
    pass


def _kp_dataset(num_keypoints=True, as_array=False):
    kps = [0.0] * 51
    for k in range(5):
        kps[k * 3 : k * 3 + 3] = [10.0 + k, 10.0 + k, 2.0]
    ann = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 20, 20], "area": 400, "iscrowd": 0}
    ann["keypoints"] = np.asarray(kps).reshape(-1, 3) if as_array else kps
    if num_keypoints:
        ann["num_keypoints"] = 5
    return {
        "images": [{"id": 1, "width": 64, "height": 64}],
        "categories": [{"id": 1, "name": "person", "keypoints": [f"k{i}" for i in range(17)], "skeleton": []}],
        "annotations": [ann],
    }


def _kp_stats(gt_ds):
    gt = COCO(gt_ds)
    det = dict(gt_ds["annotations"][0])
    det["score"] = 0.9
    det["keypoints"] = np.asarray(det["keypoints"]).ravel().tolist()
    dt = gt.loadRes([det])
    ev = COCOeval(gt, dt, "keypoints")
    ev.evaluate()
    ev.accumulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev.summarize()
    return list(ev.stats)


class TestFuzzDropinFindings:
    """Dict-path spellings only; the `num_keypoints` rule itself is pinned in Rust."""

    def test_keypoints_as_nx3_array(self):
        assert _kp_stats(_kp_dataset(as_array=True)) == _kp_stats(_kp_dataset())

    def test_integral_float_ids_load(self):
        ds = tiny_dataset()
        for img in ds["images"]:
            img["id"] = float(img["id"])
        for ann in ds["annotations"]:
            ann["id"], ann["image_id"], ann["category_id"] = (
                float(ann["id"]),
                float(ann["image_id"]),
                float(ann["category_id"]),
            )
            ann["iscrowd"] = 0.0
        for cat in ds["categories"]:
            cat["id"] = float(cat["id"])
        coco = COCO(ds)
        assert coco.getImgIds() == [1, 2]
        assert coco.loadAnns(1)[0]["category_id"] == 1
        assert coco.loadRes(
            [{"image_id": 1.0, "category_id": 1.0, "bbox": [1, 1, 2, 2], "score": 0.5}]
        ).getAnnIds() == [1]

    def test_fractional_id_is_rejected(self):
        ds = tiny_dataset()
        ds["images"][0]["id"] = 1.5
        with pytest.raises(ValueError, match="images\\[0\\]: field 'id': expected a non-negative integer, got 1.5"):
            COCO(ds)

    def test_out_of_range_int_names_the_overflow(self):
        ds = tiny_dataset()
        ds["images"][0]["height"] = 2**40
        with pytest.raises(ValueError, match="field 'height': integer 1099511627776 is out of range"):
            COCO(ds)

    # convert.rs reads an exact bool or an int in the i64 range first, and
    # everything else by the generic path; the two must agree everywhere.
    FLAGS = [True, False, 0, 1, 2, -1, -(2**63), 2**63 - 1, 2**63, 2**64, -(2**63) - 1, 0.0, 1.0, -0.0]
    FLAGS += [np.bool_(True), np.bool_(False), np.int64(1), np.int64(0), np.float64(1.0), _IntSub(0), _IntSub(3)]

    @pytest.mark.parametrize("value", FLAGS)
    def test_flags_share_one_reader(self, value):
        ds = tiny_dataset()
        ds["annotations"][0]["iscrowd"] = value
        ds["annotations"][0]["is_group_of"] = value
        ann = COCO(ds).loadAnns(1)[0]
        assert ann["iscrowd"] == int(bool(value))
        assert ann["is_group_of"] is bool(value)
        gt = COCO(tiny_dataset())
        ev = COCOeval(gt, tiny_dt(gt), "bbox")
        ev.params.useCats = value
        assert ev.params.useCats is bool(value)
        ev.params.use_cats = value
        assert ev.params.use_cats is bool(value)
        assert gt.getAnnIds(iscrowd=value) == ([] if value else [1, 2])

    # One reader is enough: test_flags_share_one_reader pins that every flag
    # goes through the same one.
    @pytest.mark.parametrize("value", [0.5, -0.5, float("nan"), float("inf"), np.float32(0.5), 2**1024, "0", None, [1]])
    def test_non_flags_are_rejected(self, value):
        ds = tiny_dataset()
        ds["annotations"][0]["iscrowd"] = value
        with pytest.raises(
            ValueError, match=f"field 'iscrowd': expected a bool or 0/1 flag, got {re.escape(repr(value))}$"
        ):
            COCO(ds)


class TestMissingArea:
    """An annotation with no ``area`` is evaluated with a derived one: the mask's
    pixel count, or the box's ``w * h`` without a mask. pycocotools raises
    ``KeyError``; hotcoco used to read it as 0, putting every such object in
    ``small``, while ``StreamingEval`` derived it, so the two disagreed."""

    POLYGON = [[10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0]]

    def gt(self, areas=None):
        anns = [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 10, 10],
                "iscrowd": 0,
                "segmentation": self.POLYGON,
            },
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [100, 100, 50, 50], "iscrowd": 0},
        ]
        if areas is not None:
            for ann, area in zip(anns, areas):
                ann["area"] = area
        return {
            "images": [{"id": 1, "width": 200, "height": 200}],
            "annotations": anns,
            "categories": [{"id": 1, "name": "a"}],
        }

    DTS = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [101, 101, 50, 50], "score": 0.8},
    ]

    def stats(self, dataset):
        gt = COCO(dataset)
        ev = COCOeval(gt, gt.load_res(self.DTS), "bbox")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ev.evaluate()
            ev.accumulate()
            ev.summary_lines()
        return list(ev.stats)

    def test_batch_equals_the_derived_areas_and_streaming(self):
        missing = COCO(self.gt())
        mask_area = float(mask.area(missing.ann_to_rle(missing.load_anns(1)[0])))
        derived = self.stats(self.gt())
        assert derived == self.stats(self.gt(areas=[mask_area, 2500.0]))
        assert derived[4] >= 0, "the 50 x 50 box is medium"

        se = hotcoco.StreamingEval([{"id": 1, "name": "a"}])
        se.update(self.gt()["images"], self.gt()["annotations"], self.DTS)
        ev = se.finalize()
        ev.accumulate()
        ev.summary_lines()
        assert list(ev.stats) == derived


# ---------------------------------------------------------------------------
# The printed summary is pycocotools' text
# ---------------------------------------------------------------------------


def _pycocotools_summary(dataset, dts, iou_thrs):
    """The `Average ...` lines pycocotools prints for this run."""
    import contextlib
    import io

    pc_coco = pytest.importorskip("pycocotools.coco")
    pc_eval = pytest.importorskip("pycocotools.cocoeval")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gt = pc_coco.COCO()
        gt.dataset = copy.deepcopy(dataset)
        gt.createIndex()
        ev = pc_eval.COCOeval(gt, gt.loadRes(copy.deepcopy(dts)), "bbox")
        if iou_thrs is not None:
            ev.params.iouThrs = np.array(iou_thrs)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return [line for line in out.getvalue().splitlines() if line.startswith(" Average")]


@pytest.mark.parametrize("iou_thrs", [None, [0.5, 0.75]], ids=["default", "two-thresholds"])
def test_the_summary_is_pycocotools_text(iou_thrs, capsys):
    """Log parsers read pycocotools' table, and hotcoco printed `Average Precision (AP)`
    with one space and `Average Recall (AR)    @[`, and labeled the IoU sweep
    `0.50:0.95` whatever the thresholds were."""
    dataset = tiny_dataset()
    dts = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9},
        {"image_id": 2, "category_id": 2, "bbox": [52, 50, 20, 20], "score": 0.8},
    ]
    expected = _pycocotools_summary(dataset, dts, iou_thrs)
    gt = COCO(copy.deepcopy(dataset))
    ev = COCOeval(gt, gt.load_res(copy.deepcopy(dts)), "bbox")
    if iou_thrs is not None:
        ev.params.iouThrs = iou_thrs
    ev.evaluate()
    ev.accumulate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hotcoco.ReferenceDeviationWarning)
        ev.summarize()
        lines = ev.summary_lines()
    assert capsys.readouterr().out.splitlines() == expected
    assert lines == expected
