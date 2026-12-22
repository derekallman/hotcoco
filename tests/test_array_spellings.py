"""One array, every in-memory spelling, one answer.

The binding reads an array argument in place when it can and copies it when it
must. Each in-place branch is a fast path, and a fast path skips whatever check
the copy did for free. Every one of them has shipped a bug that way: a
Fortran-order buffer borrowed as row-major, a ``frombuffer`` view at an odd
offset borrowed as a slice of ``uint16``, a ``uint64`` cell of 2^63 that the
``astype(int64)`` copy had refused as negative. A review finds one such corner
per pass; this file is the gate that finds them all at once.

Every integer dtype, in every memory layout numpy can produce, through every
entry point that reads the array, must give exactly what a fresh C-contiguous
``int64`` copy of the same values gives. Every array goes through one reader,
``numpy_array`` in ``crates/hotcoco-pyo3/src/convert.rs``, and this file
reaches it through each caller: ``label_array`` (label maps, for semantic
counts, ``primitives.segment_overlaps``, and ``PanopticEval.update``), ``u64_matrix_arg`` (a confusion
matrix), ``u64_vec`` (an id column), ``f64_vec`` and ``f64_matrix_arg`` (a
float column, a box table, the similarity matrix, scores, and thresholds of
``primitives.greedy_match``, and the MOTChallenge rows of
``TrackingEval.update``), ``anns_from_array`` (a detection table),
``flag_vec`` (``iscrowd``, ``gt_ignore``, ``dt_ignore``), ``bool_vec`` (``matched``),
``mask_stack`` and ``keypoints_arg`` (the mask and keypoint columns of ``Masks``,
``Annotations``, and ``Predictions``), the dict items of ``DetectionEval.update``
(``boxes``, ``labels``, ``scores``, ``masks``, ``iscrowd``, ``area``, ``group_of``, through
``as_array`` and then the readers above) and of ``TrackingEval.update`` (``boxes``,
``labels``, ``track_ids``, ``ignore``), and the numpy scalars that
``extract_int`` reads inside a record.

``fuzz_dropin.py`` does this for a dataset's spellings; this is the array
half, small enough to run in CI. Add a row here for every spelling a review
finds, before fixing it.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from hotcoco import COCO, Annotations, Masks, Predictions, detection, metrics, panoptic, primitives, semantic, tracking

INT_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
FLOAT_DTYPES = [np.float16, np.float32, np.float64]
LAYOUTS = ["contiguous", "fortran", "strided", "transposed", "reversed", "misaligned", "bigendian"]

RNG = np.random.default_rng(7)
GT = RNG.integers(0, 3, (6, 10), dtype=np.int64)
PRED = RNG.integers(0, 3, (6, 10), dtype=np.int64)
IGNORE = 100  # fits every integer dtype, int8 included
GT[0, :3] = IGNORE  # ignored pixels on the ground-truth side only
CONFUSION = RNG.integers(0, 50, (4, 4), dtype=np.int64)

IMAGES = [{"id": i, "width": 100, "height": 100, "file_name": f"{i}.jpg"} for i in (1, 2, 3)]
CATEGORIES = [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}]
IMAGE_IDS = np.array([1, 2, 2, 3], dtype=np.int64)
CATEGORY_IDS = np.array([1, 2, 1, 1], dtype=np.int64)
BOXES = np.array([[10, 10, 30, 30], [50, 50, 20, 20], [0, 0, 40, 40], [5, 5, 10, 10]], dtype=np.int64)
AREAS = np.array([90, 40, 120, 10], dtype=np.int64)  # fits every integer dtype
SCORES = np.array([0.5, 0.25, 0.75, 0.125], dtype=np.float64)  # exact in every float dtype


def spelled(values, dtype, layout):
    """``values`` as a ``dtype`` array in ``layout``, equal to ``values`` element for element.

    Each layout is a view that numpy reports as something other than a fresh array:
    column-major, a step through a wider buffer, the transpose of a transpose,
    negative strides, a byte offset that no element of ``dtype`` can start at, or
    the other byte order, which is the right dtype to Python and the wrong one to
    a Rust slice.
    """
    a = np.ascontiguousarray(values, dtype=dtype)
    if layout == "contiguous":
        return a
    if layout == "fortran":
        return np.asfortranarray(a)
    if layout == "strided":
        wide = np.zeros(a.shape[:-1] + (2 * a.shape[-1],), dtype=dtype)
        wide[..., ::2] = a
        return wide[..., ::2]
    if layout == "transposed":
        return np.ascontiguousarray(a.T).T
    if layout == "reversed":
        flipped = np.ascontiguousarray(a[(slice(None, None, -1),) * a.ndim])
        return flipped[(slice(None, None, -1),) * a.ndim]
    if layout == "misaligned":
        off = np.frombuffer(b"\0" + a.tobytes(), dtype=dtype, offset=1).reshape(a.shape)
        assert off.flags.c_contiguous and off.flags.aligned == (a.itemsize == 1)
        return off
    assert layout == "bigendian"
    swapped = a.astype(a.dtype.newbyteorder(">"))
    assert swapped.dtype.isnative == (a.itemsize == 1)
    return swapped


def test_a_spelling_is_a_view_in_the_named_layout():
    """The matrix is only as strong as its spellings: each must leave the plain path."""
    for layout in LAYOUTS[1:]:
        a = spelled(GT, np.int64, layout)
        assert np.array_equal(a, GT), layout
        assert not (a.flags.c_contiguous and a.flags.aligned and a.dtype.isnative), layout
    a = spelled(GT, np.int64, "fortran")
    assert a.flags.f_contiguous and a.ndim == 2


# --- label maps: SemanticEval.update and metrics.pixel_confusion -------------


def reference_confusion():
    ev = semantic.SemanticEval(3, ignore_index=IGNORE)
    ev.update(GT.copy(), PRED.copy())
    return ev.confusion()


def label_pair(dtype, layout, side, gt=GT, pred=PRED):
    """One side spelled, the other a plain copy.

    Spelling both sides the same way hides the bug this file exists for: two
    Fortran buffers read column-major still pair pixel ``k`` with pixel ``k``, and
    the counts come out right. Against a row-major partner they do not.
    """
    if side == "gt":
        return spelled(gt, dtype, layout), np.ascontiguousarray(pred)
    return np.ascontiguousarray(gt), spelled(pred, dtype, layout)


def reference_overlaps(gt=GT, pred=PRED):
    return primitives.segment_overlaps(gt.tolist(), pred.tolist())


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_label_maps_count_the_same_in_every_spelling(dtype, layout, side):
    gt, pred = label_pair(dtype, layout, side)
    ev = semantic.SemanticEval(3, ignore_index=IGNORE)
    ev.update(gt, pred)
    assert np.array_equal(ev.confusion(), reference_confusion())
    assert np.array_equal(metrics.pixel_confusion(gt, pred, 3, ignore_index=IGNORE), reference_confusion())
    assert primitives.segment_overlaps(gt, pred) == reference_overlaps()


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_bool_label_map_counts_the_same_in_every_spelling(layout, side):
    """A bool map is a two-class map; it takes the ``int64`` copy, never a borrow."""
    gt, pred = (GT % 2).astype(bool), (PRED % 2).astype(bool)
    want = semantic.SemanticEval(2, ignore_index=None)
    want.update(gt.astype(np.int64), pred.astype(np.int64))
    spelled_pair = label_pair(np.bool_, layout, side, gt, pred)
    ev = semantic.SemanticEval(2, ignore_index=None)
    ev.update(*spelled_pair)
    assert np.array_equal(ev.confusion(), want.confusion())
    assert primitives.segment_overlaps(*spelled_pair) == reference_overlaps(gt.astype(np.int64), pred.astype(np.int64))


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_batch_counts_the_same_in_every_spelling(dtype, layout, side):
    gt, pred = label_pair(dtype, layout, side, np.stack([GT, GT]), np.stack([PRED, PRED]))
    ev = semantic.SemanticEval(3, ignore_index=IGNORE)
    ev.update(gt, pred)
    assert np.array_equal(ev.confusion(), 2 * reference_confusion())
    assert primitives.segment_overlaps(gt, pred) == {k: 2 * n for k, n in reference_overlaps().items()}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.int32, np.int64], ids=lambda d: np.dtype(d).name)
def test_a_bad_label_is_named_by_its_row_major_position(dtype, layout):
    """The pixel an error names is ``gt.flat``'s index, whatever order the buffer is in,
    for each signed width read in place."""
    bad = GT.copy()
    bad[2, 3] = -1
    want = f"gt pixel {np.ravel_multi_index((2, 3), GT.shape)} has a negative label"
    with pytest.raises(ValueError, match=want):
        primitives.segment_overlaps(spelled(bad, dtype, layout), PRED)
    with pytest.raises(ValueError, match=want):
        metrics.pixel_confusion(spelled(bad, dtype, layout), PRED, 3, ignore_index=IGNORE)


# --- maps of segment ids: PanopticEval.update ----------------------------------

# Two segments beside void on each side. Read in another order, neither overlaps
# its own prediction enough.
GT_SEGMENTS = np.zeros((6, 10), dtype=np.int64)
GT_SEGMENTS[:3, :4] = 1
GT_SEGMENTS[2:, 5:] = 2
PRED_SEGMENTS = np.zeros((6, 10), dtype=np.int64)
PRED_SEGMENTS[:3, :5] = 1
PRED_SEGMENTS[3:, 6:] = 2


def panoptic_results(gt, pred):
    """The 0 of each map is void, and every other label a segment of its own class."""
    segments = [{"id": i, "category_id": i} for i in (1, 2)]
    ev = panoptic.PanopticEval(classes=[{"id": i, "name": str(i), "isthing": 1} for i in (1, 2)])
    listed = [[s for s in segments if s["id"] in side] for side in (gt, pred)]
    ev.update([(gt, listed[0])], [(pred, listed[1])])
    ev.evaluate()
    return ev.results(), ev.eval_imgs


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_segment_maps_score_the_same_in_every_spelling(dtype, layout, side):
    gt, pred = GT_SEGMENTS, PRED_SEGMENTS
    want = panoptic_results(gt.copy(), pred.copy())
    assert [len(r["matched"]) for r in want[1]] == [2]
    assert panoptic_results(*label_pair(dtype, layout, side, gt, pred)) == want


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64], ids=lambda d: np.dtype(d).name)
def test_minus_one_is_void_in_every_spelling(dtype, layout, side):
    gt, pred = GT_SEGMENTS, PRED_SEGMENTS
    want = panoptic_results(gt.copy(), pred.copy())
    gt, pred = np.where(gt == 0, -1, gt), np.where(pred == 0, -1, pred)
    assert panoptic_results(*label_pair(dtype, layout, side, gt, pred)) == want


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64], ids=lambda d: np.dtype(d).name)
def test_a_float_map_is_read_when_all_of_it_is_void(dtype, layout):
    """Hugging Face's map for an image with nothing found is ``torch.zeros(size) - 1``."""
    gt, nothing = GT_SEGMENTS, np.full(GT_SEGMENTS.shape, -1)
    want = panoptic_results(gt, np.zeros_like(gt))
    assert panoptic_results(gt, spelled(nothing, dtype, layout)) == want
    nothing[2, 3] = 1
    with pytest.raises(TypeError, match=r"pred\[0\]: segmentation has dtype .*; a label map holds integer ids"):
        panoptic_results(gt, spelled(nothing, dtype, layout))


# --- a confusion matrix: metrics.mean_iou -------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_confusion_matrix_scores_the_same_in_every_spelling(dtype, layout):
    assert metrics.mean_iou(spelled(CONFUSION, dtype, layout)) == metrics.mean_iou(CONFUSION.tolist())


# --- columns: COCO.from_arrays and update_anns ---------------------------------

COLUMN_LAYOUTS = [layout for layout in LAYOUTS if layout not in ("fortran", "transposed")] + ["column"]


def spelled_column(values, dtype, layout):
    """A 1-D spelling; ``column`` is one column of a row-major table, the pandas case."""
    if layout == "column":
        table = np.zeros((len(values), 3), dtype=dtype)
        table[:, 1] = values
        return table[:, 1]
    return spelled(values, dtype, layout)


def anns_of(coco):
    return coco.loadAnns(coco.getAnnIds())


REFERENCE = COCO.from_arrays(IMAGES, CATEGORIES, IMAGE_IDS.tolist(), CATEGORY_IDS.tolist(), BOXES.tolist())


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_id_column_reads_the_same_in_every_spelling(dtype, layout):
    coco = COCO.from_arrays(
        IMAGES,
        CATEGORIES,
        spelled_column(IMAGE_IDS, dtype, layout),
        spelled_column(CATEGORY_IDS, dtype, layout),
        BOXES.tolist(),
        ids=spelled_column([7, 8, 9, 10], dtype, layout),
        area=spelled_column(AREAS, dtype, layout),
    )
    assert [a["image_id"] for a in anns_of(coco)] == IMAGE_IDS.tolist()
    assert [a["category_id"] for a in anns_of(coco)] == CATEGORY_IDS.tolist()
    assert coco.getAnnIds() == [7, 8, 9, 10]
    assert [a["area"] for a in anns_of(coco)] == AREAS.tolist()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_box_table_reads_the_same_in_every_spelling(dtype, layout):
    coco = COCO.from_arrays(IMAGES, CATEGORIES, IMAGE_IDS, CATEGORY_IDS, spelled(BOXES, dtype, layout))
    assert [a["bbox"] for a in anns_of(coco)] == [a["bbox"] for a in anns_of(REFERENCE)]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_detection_table_reads_the_same_in_every_spelling(dtype, layout):
    rows = np.column_stack([IMAGE_IDS, BOXES, SCORES, CATEGORY_IDS]).astype(np.float64)
    want = anns_of(REFERENCE.loadRes(rows.copy()))
    got = anns_of(REFERENCE.loadRes(spelled(rows, dtype, layout)))
    assert [(a["image_id"], a["bbox"], a["score"], a["category_id"]) for a in got] == [
        (a["image_id"], a["bbox"], a["score"], a["category_id"]) for a in want
    ]


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_update_anns_columns_read_the_same_in_every_spelling(dtype, layout):
    coco = COCO.from_arrays(IMAGES, CATEGORIES, IMAGE_IDS, CATEGORY_IDS, BOXES)
    coco.update_anns(ids=spelled_column([1, 2, 3, 4], dtype, layout), area=spelled_column(AREAS, dtype, layout))
    assert [a["area"] for a in anns_of(coco)] == AREAS.tolist()


FLAGS = np.array([0, 1, 1, 0], dtype=np.int64)
MATCHED = FLAGS.astype(bool).tolist()


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_flag_column_reads_the_same_in_every_spelling(dtype, layout):
    coco = COCO.from_arrays(
        IMAGES, CATEGORIES, IMAGE_IDS, CATEGORY_IDS, BOXES, iscrowd=spelled_column(FLAGS, dtype, layout)
    )
    assert [a["iscrowd"] for a in anns_of(coco)] == FLAGS.tolist()


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_metric_columns_read_the_same_in_every_spelling(dtype, layout):
    scores = spelled_column(SCORES, dtype, layout)
    matched = spelled_column(FLAGS, np.bool_, layout)
    assert metrics.average_precision(scores, matched, 2) == metrics.average_precision(SCORES.tolist(), MATCHED, 2)
    assert metrics.calibration_error(scores, matched) == metrics.calibration_error(SCORES.tolist(), MATCHED)


# --- greedy_match: a similarity matrix, scores, thresholds, and flags ------------

# Multiples of 1/8, exact in every float dtype. Chosen so that each threshold
# matches differently, and so does the transpose, which is what a column-major
# buffer read row-major would be.
SIM = np.array([[1.0, 0.75, 0.25, 0.0], [0.0, 0.75, 0.125, 0.5], [1.0, 1.0, 0.25, 0.0], [0.5, 0.875, 0.625, 0.0]])
THRESHOLDS = np.array([0.5, 0.625, 0.75])
DT_FLAGS = np.roll(FLAGS, 2)  # a pattern neither ground-truth flag column has


def greedy_reference(**flags):
    return primitives.greedy_match(SIM.tolist(), SCORES.tolist(), THRESHOLDS.tolist(), **flags)


def same_matches(got, want):
    return got.keys() == want.keys() and all(np.array_equal(got[k], want[k]) for k in want)


def test_the_similarity_matrix_tells_its_spellings_apart():
    assert not same_matches(primitives.greedy_match(SIM.T.copy(), SCORES, THRESHOLDS), greedy_reference())
    assert len({tuple(row) for row in greedy_reference()["dt_matches"]}) == len(THRESHOLDS)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_similarity_matrix_matches_the_same_in_every_spelling(dtype, layout):
    got = primitives.greedy_match(spelled(SIM, dtype, layout), SCORES, THRESHOLDS)
    assert same_matches(got, greedy_reference())


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_greedy_match_columns_read_the_same_in_every_spelling(dtype, layout):
    got = primitives.greedy_match(SIM, spelled_column(SCORES, dtype, layout), spelled_column(THRESHOLDS, dtype, layout))
    assert same_matches(got, greedy_reference())


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_greedy_match_flags_read_the_same_in_every_spelling(dtype, layout):
    crowd = np.roll(FLAGS, 1)
    want = greedy_reference(gt_ignore=FLAGS.tolist(), iscrowd=crowd.tolist(), dt_ignore=DT_FLAGS.tolist())
    got = primitives.greedy_match(
        SIM,
        SCORES,
        THRESHOLDS,
        gt_ignore=spelled_column(FLAGS, dtype, layout),
        iscrowd=spelled_column(crowd, dtype, layout),
        dt_ignore=spelled_column(DT_FLAGS, dtype, layout),
    )
    assert same_matches(got, want)
    assert not same_matches(want, greedy_reference()), "the flags must change the matches"
    without_seed = greedy_reference(gt_ignore=FLAGS.tolist(), iscrowd=crowd.tolist())
    assert not same_matches(want, without_seed), "the detection flags must change dt_ignore"


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_greedy_match_group_of_reads_the_same_in_every_spelling(dtype, layout):
    group_of = np.roll(FLAGS, 3)
    want = greedy_reference(group_of=group_of.tolist())
    got = primitives.greedy_match(SIM, SCORES, THRESHOLDS, group_of=spelled_column(group_of, dtype, layout))
    assert same_matches(got, want)
    assert not same_matches(want, greedy_reference()), "the flags must change the matches"
    as_crowd = greedy_reference(iscrowd=group_of.tolist())
    assert not same_matches(want, as_crowd), "a group-of box must match differently from a crowd region"


# --- MOTChallenge rows: TrackingEval.update ------------------------------------

# `frame, id, x, y, w, h, conf, class, visibility`, small whole numbers, exact in
# every dtype. Under MOT17 every column but visibility is read: ground-truth id 2 is
# zero-marked (conf 0) at frame 2, id 3 is a static person (class 7) whose matched
# prediction is removed, and predictions 5 and 6 swap at frame 3.
TRACK_GT = np.array(
    [
        [1, 1, 10, 10, 20, 40, 1, 1, 1],
        [1, 2, 60, 10, 20, 40, 1, 1, 1],
        [1, 3, 100, 60, 20, 20, 1, 7, 1],
        [2, 1, 12, 10, 20, 40, 1, 1, 1],
        [2, 2, 62, 10, 20, 40, 0, 1, 1],
        [2, 3, 100, 60, 20, 20, 1, 7, 1],
        [3, 1, 14, 10, 20, 40, 1, 1, 1],
        [3, 2, 64, 10, 20, 40, 1, 1, 1],
        [4, 2, 66, 10, 20, 40, 1, 1, 1],
    ]
)
TRACK_PRED = np.array(
    [
        [1, 5, 11, 10, 20, 40, 1, 1, 1],
        [1, 6, 60, 12, 20, 40, 1, 1, 1],
        [1, 7, 100, 60, 20, 20, 1, 1, 1],
        [2, 5, 12, 11, 20, 40, 1, 1, 1],
        [2, 6, 62, 10, 20, 40, 1, 1, 1],
        [3, 6, 14, 10, 20, 40, 1, 1, 1],
        [3, 5, 64, 10, 20, 40, 1, 1, 1],
        [4, 8, 90, 90, 10, 10, 1, 1, 1],
    ]
)


def tracked(gt, pred):
    ev = tracking.TrackingEval("MOT17")
    ev.update("seq-a", gt, pred, num_frames=4)
    return ev.compute().per_group


def test_the_track_rows_read_every_column():
    """Each column the clean-up reads must change the answer, or a misread one would pass."""
    want = tracked(TRACK_GT, TRACK_PRED)["seq-a"]
    assert want["GT_Dets"] == len(TRACK_GT) - 3, "the zero-marked row and both distractor rows are dropped"
    assert want["Dets"] == len(TRACK_PRED) - 1, "the prediction on a distractor is removed"
    assert want["IDSW"] > 0 and want["CLR_FP"] > 0
    # The table is square, so a column-major buffer read row-major keeps its shape: it
    # is the transpose, whose third row starts at frame 10 of 4.
    with pytest.raises(ValueError, match="frame 10"):
        tracked(TRACK_GT.T.copy(), TRACK_PRED)


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_track_rows_score_the_same_in_every_spelling(dtype, layout, side):
    gt, pred = TRACK_GT.astype(np.float64), TRACK_PRED.astype(np.float64)
    if side == "gt":
        gt = spelled(TRACK_GT, dtype, layout)
    else:
        pred = spelled(TRACK_PRED, dtype, layout)
    assert tracked(gt, pred) == tracked(TRACK_GT.tolist(), TRACK_PRED.tolist())


@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_empty_track_table_is_a_side_with_no_boxes(dtype):
    empty = np.zeros((0, 9), dtype)
    got = tracked(empty, TRACK_PRED)["seq-a"]
    assert (got["GT_Dets"], got["Dets"], got["CLR_FP"]) == (0, len(TRACK_PRED), len(TRACK_PRED))
    assert tracked(TRACK_GT, empty)["seq-a"]["CLR_FN"] == len(TRACK_GT) - 3


def degenerate(shape, dtype, width=5):
    """A zero-size array, or one with a length-one axis, in ``dtype``. The last is a
    one-row view with an odd row stride, which numpy still flags C-contiguous."""
    if shape == "odd stride":
        a = np.zeros((2, width), dtype)[::2]
        assert a.flags.c_contiguous and a.strides[0] != width * a.itemsize
        return a
    return np.zeros(shape, dtype)


@pytest.mark.parametrize("shape", [(0, 5), (1, 5), (5, 1), (1, 1), "odd stride"], ids=str)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint64, np.int32, np.int64], ids=lambda d: np.dtype(d).name)
def test_a_degenerate_shape_is_one_slice(shape, dtype):
    """Each width read in place trusts that what numpy calls C-contiguous is one slice
    to ndarray, length-one axes and all. The zero-size rows take the copy path instead
    (numpy flags every empty array aligned, so the reader does not borrow one) and pin
    that an empty map counts as nothing."""
    gt = degenerate(shape, dtype)
    ev = semantic.SemanticEval(3)
    ev.update(gt, gt)
    assert ev.confusion()[0, 0] == gt.size
    assert primitives.segment_overlaps(gt, gt) == ({(0, 0): gt.size} if gt.size else {})


@pytest.mark.parametrize("shape", [(0, 6), "odd stride"], ids=str)
def test_a_degenerate_detection_table_is_one_slice(shape):
    rows = degenerate(shape, np.float64, width=6)
    rows[...] = [1, 0, 0, 1, 1, 0.5]
    assert len(anns_of(REFERENCE.loadRes(rows))) == len(rows)


# --- scalars inside a record: extract_int ---------------------------------------

SCALARS = [
    *[(np.dtype(d).name, np.dtype(d).type(1)) for d in INT_DTYPES],
    *[(np.dtype(d).name, np.dtype(d).type(1.0)) for d in FLOAT_DTYPES],
    ("0-d", np.array(1)),
    ("float", 1.0),
]


@pytest.mark.parametrize("value", [v for _, v in SCALARS], ids=[name for name, _ in SCALARS])
def test_a_numpy_scalar_is_an_id_in_a_record(value):
    coco = COCO(
        {
            "images": [{"id": value, "width": 10, "height": 10}],
            "categories": [{"id": value, "name": "x"}],
            "annotations": [{"id": value, "image_id": value, "category_id": value, "bbox": [0, 0, 1, 1]}],
        }
    )
    assert coco.getImgIds() == [1] and coco.getCatIds() == [1] and coco.getAnnIds() == [1]


@pytest.mark.parametrize("value", [np.uint8(IGNORE), np.int64(IGNORE), np.array(IGNORE)], ids=["uint8", "int64", "0-d"])
def test_a_numpy_scalar_option_reads_as_the_int(value):
    ev = semantic.SemanticEval(np.int32(3), ignore_index=value)
    ev.update(GT, PRED)
    assert np.array_equal(ev.confusion(), reference_confusion())


@pytest.mark.parametrize("value", [v for _, v in SCALARS], ids=[name for name, _ in SCALARS])
def test_a_numpy_scalar_frame_count_reads_as_the_int(value):
    ev = tracking.TrackingEval()
    ev.update("seq-a", [[1, 1, 0, 0, 5, 5]], [[1, 1, 0, 0, 5, 5]], num_frames=value)
    assert ev.compute().per_group["seq-a"]["Frames"] == 1


# --- the data model: Annotations, Predictions, and Masks -------------------------

# Each class reads every column through the readers above. A row here holds one
# column in every spelling to what the same values give as plain lists.
OBJECT_CLASSES = [Annotations, Predictions]


def objects(cls, **columns):
    columns.setdefault("labels", CATEGORY_IDS.tolist())
    return cls(**columns)


@pytest.mark.parametrize("keyword", ["xyxy", "xywh", "cxcywh"])
@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_object_boxes_read_the_same_in_every_spelling(dtype, layout, cls, keyword):
    want = objects(cls, **{keyword: BOXES.tolist()})
    got = objects(cls, **{keyword: spelled(BOXES, dtype, layout)})
    assert np.array_equal(getattr(want, keyword), BOXES)
    for name in ("xyxy", "xywh", "cxcywh"):
        assert np.array_equal(getattr(got, name), getattr(want, name))
    assert not np.array_equal(want.xyxy, objects(cls, **{keyword: BOXES.T.copy().tolist()}).xyxy)


@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_object_id_columns_read_the_same_in_every_spelling(dtype, layout, cls):
    got = cls(labels=spelled_column(CATEGORY_IDS, dtype, layout), image_ids=spelled_column(IMAGE_IDS, dtype, layout))
    assert got.labels.dtype == np.int64 and got.labels.tolist() == CATEGORY_IDS.tolist()
    assert got.image_ids.dtype == np.int64 and got.image_ids.tolist() == IMAGE_IDS.tolist()


@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_object_area_column_reads_the_same_in_every_spelling(dtype, layout, cls):
    got = objects(cls, area=spelled_column(AREAS, dtype, layout))
    assert got.area.dtype == np.float64 and got.area.tolist() == AREAS.tolist()


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_prediction_score_column_reads_the_same_in_every_spelling(dtype, layout):
    got = objects(Predictions, scores=spelled_column(SCORES, dtype, layout))
    assert got.scores.dtype == np.float64 and got.scores.tolist() == SCORES.tolist()


@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_object_crowd_column_reads_the_same_in_every_spelling(dtype, layout, cls):
    got = objects(cls, crowd=spelled_column(FLAGS, dtype, layout))
    assert got.crowd.dtype == np.bool_ and got.crowd.tolist() == MATCHED


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_group_of_column_reads_the_same_in_every_spelling(dtype, layout):
    got = objects(Annotations, group_of=spelled_column(FLAGS, dtype, layout))
    assert got.group_of.dtype == np.bool_ and got.group_of.tolist() == MATCHED


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_the_columns_of_a_video_read_the_same_in_every_spelling(dtype, layout):
    place = [[3, 1, 2, 2], [7, 9, 8, 7]]
    for cls in OBJECT_CLASSES:
        got = cls(track_ids=spelled_column(CATEGORY_IDS, dtype, layout))
        assert got.track_ids.dtype == np.int64 and got.track_ids.tolist() == CATEGORY_IDS.tolist()
    sequence_ids, frame_ids = (spelled_column(column, dtype, layout) for column in place)
    got = Predictions(track_ids=[1, 2, 3, 4], sequence_ids=sequence_ids, frame_ids=frame_ids)
    assert got.sequence_ids.dtype == got.frame_ids.dtype == np.int64
    assert [got.sequence_ids.tolist(), got.frame_ids.tolist()] == place
    if dtype in FLOAT_DTYPES:
        got = objects(Annotations, visibility=spelled_column(SCORES, dtype, layout))
        assert got.visibility.dtype == np.float64 and got.visibility.tolist() == SCORES.tolist()


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_ignore_column_reads_the_same_in_every_spelling(dtype, layout):
    got = objects(Annotations, ignore=spelled_column(FLAGS, dtype, layout))
    assert got.ignore.dtype == np.bool_ and got.ignore.tolist() == MATCHED


# Multiples of 1/8, exact in every float dtype; (4, 2, 3) is not square on any
# pair of axes, so a buffer read in the wrong order cannot keep its values.
KEYPOINTS = (np.arange(24, dtype=np.float64) / 8).reshape(4, 2, 3)


@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_object_keypoints_read_the_same_in_every_spelling(dtype, layout, cls):
    got = objects(cls, keypoints=spelled(KEYPOINTS, dtype, layout))
    assert got.keypoints.dtype == np.float64 and np.array_equal(got.keypoints, KEYPOINTS)
    assert np.array_equal(objects(cls, keypoints=KEYPOINTS.tolist()).keypoints, KEYPOINTS)


# Four masks of 5 by 7 pixels: no two axes are the same length, so a stack read
# column-major, or along the wrong axis, is a different set of masks.
MASKS = RNG.integers(0, 2, (4, 5, 7), dtype=np.int64).astype(bool)
MASK_DTYPES = [np.bool_, np.uint8]


def test_the_mask_stack_tells_its_spellings_apart():
    """A buffer read in the wrong order must change the answer, or a misread one would pass."""
    want = Masks.from_arrays(MASKS)
    assert want.to_arrays().dtype == np.bool_ and np.array_equal(want.to_arrays(), MASKS)
    assert want.area.tolist() == MASKS.sum(axis=(1, 2)).tolist()
    column_major = np.ascontiguousarray(MASKS.transpose(0, 2, 1)).reshape(MASKS.shape)
    assert Masks.from_arrays(column_major).to_rle() != want.to_rle()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", MASK_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_mask_stack_reads_the_same_in_every_spelling(dtype, layout):
    want = Masks.from_arrays(MASKS)
    got = Masks.from_arrays(spelled(MASKS, dtype, layout))
    assert got.to_rle() == want.to_rle()
    assert np.array_equal(got.to_arrays(), MASKS)
    # One mask is a batch of one, in every spelling too.
    one = Masks.from_arrays(spelled(MASKS[1], dtype, layout))
    assert one.to_rle() == want[1].to_rle()


@pytest.mark.parametrize("cls", OBJECT_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", MASK_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_object_mask_column_reads_the_same_in_every_spelling(dtype, layout, cls):
    got = objects(cls, masks=spelled(MASKS, dtype, layout))
    assert got.masks.to_rle() == Masks.from_arrays(MASKS).to_rle()


def test_a_uint8_mask_stack_takes_any_nonzero_byte_as_foreground():
    assert np.array_equal(Masks.from_arrays(MASKS.astype(np.uint8) * 255).to_arrays(), MASKS)


@pytest.mark.parametrize("shape", [(0, 5, 7), (3, 0, 7), (3, 5, 0), (0, 0, 0), (1, 1, 1)], ids=str)
@pytest.mark.parametrize("dtype", MASK_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_degenerate_mask_stack_is_that_many_empty_masks(shape, dtype):
    got = Masks.from_arrays(np.zeros(shape, dtype))
    assert len(got) == shape[0] and got.area.tolist() == [0] * shape[0]
    assert got.sizes.tolist() == [list(shape[1:])] * shape[0]


# --- DetectionEval.update with dict items ---------------------------------------

# A training loop's batch is two lists of dicts of arrays, read by the same
# readers as the columns above. A row here holds one key in every spelling to
# the report the same values give as plain lists.
CORNERS = BOXES.copy()
CORNERS[:, 2:] += CORNERS[:, :2]  # [x1, y1, x2, y2]; fits every integer dtype


def dict_report(geometry="box", protocol="coco", **spelled_keys):
    """One image, its four objects predicted exactly, with ``spelled_keys``
    replacing a key of the ground truth (``boxes``, ``labels``, ``masks``) or of
    the predictions (``pred_boxes``, ``pred_labels``, ``pred_masks``, ``scores``)."""
    truth = {"boxes": CORNERS.tolist(), "labels": CATEGORY_IDS.tolist()}
    output = {"boxes": CORNERS.tolist(), "labels": CATEGORY_IDS.tolist(), "scores": SCORES.tolist()}
    if geometry == "mask":
        truth["masks"], output["masks"] = MASKS.copy(), MASKS.copy()
    for key, value in spelled_keys.items():
        if key.startswith("pred_") or key == "scores":
            output[key.removeprefix("pred_")] = value
        else:
            truth[key] = value
    ev = detection.DetectionEval(geometry, protocol=protocol, classes=CATEGORIES)
    ev.update([truth], [output])
    return ev.compute().to_dict()


def test_the_dict_report_tells_its_values_apart():
    """A key read in the wrong order must change the report, or a misread one would pass."""
    want = dict_report()
    assert want["metrics"]["AP"] == 1.0
    assert dict_report(boxes=CORNERS.T.copy().tolist()) != want
    assert dict_report(labels=CATEGORY_IDS[::-1].tolist()) != want
    assert dict_report(scores=SCORES[::-1].tolist()) == want, "every prediction is right, so rank changes nothing"
    assert dict_report(pred_labels=[1, 1, 1, 2], scores=SCORES.tolist()) != dict_report(
        pred_labels=[1, 1, 1, 2], scores=SCORES[::-1].tolist()
    )
    assert dict_report("mask")["metrics"]["AP"] == 1.0
    column_major = np.ascontiguousarray(MASKS.transpose(0, 2, 1)).reshape(MASKS.shape)
    assert dict_report("mask", masks=column_major) != dict_report("mask")


@pytest.mark.parametrize("key", ["boxes", "pred_boxes"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_boxes_read_the_same_in_every_spelling(dtype, layout, key):
    assert dict_report(**{key: spelled(CORNERS, dtype, layout)}) == dict_report()


@pytest.mark.parametrize("key", ["labels", "pred_labels"])
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_labels_read_the_same_in_every_spelling(dtype, layout, key):
    assert dict_report(**{key: spelled_column(CATEGORY_IDS, dtype, layout)}) == dict_report()


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_scores_read_the_same_in_every_spelling(dtype, layout):
    wrong = {"pred_labels": [1, 1, 1, 2]}  # a wrong label, so the ranking decides AP
    got = dict_report(scores=spelled_column(SCORES, dtype, layout), **wrong)
    assert got == dict_report(**wrong)


@pytest.mark.parametrize("key", ["masks", "pred_masks"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", MASK_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_masks_read_the_same_in_every_spelling(dtype, layout, key):
    assert dict_report("mask", **{key: spelled(MASKS, dtype, layout)}) == dict_report("mask")


@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_crowd_flags_and_areas_read_the_same_in_every_spelling(dtype, layout):
    flags = [0, 1, 0, 0]
    want = dict_report(iscrowd=flags, area=AREAS.tolist())
    assert want != dict_report(iscrowd=[1, 0, 0, 0], area=AREAS.tolist())
    got = dict_report(iscrowd=spelled_column(flags, dtype, layout), area=AREAS.tolist())
    assert got == want
    if dtype is not np.bool_:
        assert dict_report(iscrowd=flags, area=spelled_column(AREAS, dtype, layout)) == want


@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", [np.bool_] + INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_dict_group_of_flags_read_the_same_in_every_spelling(dtype, layout):
    # A quarter of each object, which only a group-of box takes for a match.
    corner = CORNERS.copy()
    corner[:, 2:] = (corner[:, :2] + corner[:, 2:]) // 2
    flags, part = [0, 1, 0, 0], {"protocol": "openimages", "pred_boxes": corner}
    want = dict_report(group_of=flags, **part)
    assert want != dict_report(group_of=[1, 0, 0, 0], **part)
    assert dict_report(group_of=spelled_column(flags, dtype, layout), **part) == want


def dict_tracks(side="gt", **columns):
    """A video of two frames, the second given by ``columns`` on ``side``."""
    boxes = [[0, 0, 40, 40], [50, 0, 90, 40], [0, 50, 40, 90], [50, 50, 90, 90]]
    first = {"boxes": boxes, "track_ids": [1, 2, 3, 4], "labels": [1, 1, 1, 1]}
    items = {"gt": {**first, "labels": [1, 1, 7, 1]}, "pred": first}
    items[side] = {**items[side], **columns}
    ev = tracking.TrackingEval(protocol="mot17")
    ev.update([first, items["gt"]], [first, items["pred"]])
    return ev.compute().to_dict()


@pytest.mark.parametrize("side", ["gt", "pred"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", INT_DTYPES + FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_frame_of_tracks_reads_the_same_in_every_spelling(dtype, layout, side):
    """Each value moves the numbers, so one read wrong cannot pass."""
    boxes = np.array([[0, 0, 40, 40], [50, 0, 90, 40], [0, 90, 40, 120], [50, 50, 90, 90]])
    ids, labels = np.array([2, 1, 3, 9]), np.array([1, 1, 1, 7] if side == "gt" else [1, 1, 0, 1])
    want = dict_tracks(side, boxes=boxes.tolist(), track_ids=ids.tolist(), labels=labels.tolist())
    assert want != dict_tracks(side, boxes=boxes.T.tolist(), track_ids=ids.tolist(), labels=labels.tolist())
    assert want != dict_tracks(side, boxes=boxes.tolist(), track_ids=np.roll(ids, 1).tolist(), labels=labels.tolist())
    column = layout if layout in COLUMN_LAYOUTS else "column"
    got = dict_tracks(
        side,
        boxes=spelled(boxes, dtype, layout),
        track_ids=spelled_column(ids, dtype, column),
        labels=spelled_column(labels, dtype, column),
    )
    assert got == want
    if dtype in FLOAT_DTYPES:
        return
    flags = [0, 1, 0, 0]
    want = dict_tracks(ignore=flags)
    assert want != dict_tracks(ignore=flags[::-1])
    assert dict_tracks(ignore=spelled_column(flags, dtype, column)) == want


@pytest.mark.parametrize("name", ["iou_thrs", "rec_thrs", "kpt_oks_sigmas"])
@pytest.mark.parametrize("layout", COLUMN_LAYOUTS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_an_evaluator_option_reads_the_same_in_every_spelling(dtype, layout, name):
    values = [0.125, 0.5, 0.75, 1.0]  # exact in every float dtype

    def state(value):
        return pickle.dumps(detection.DetectionEval("keypoints", **{name: value}))

    assert state(values) != state(values[::-1])
    assert state(spelled_column(values, dtype, layout)) == state(values)
