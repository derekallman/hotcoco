"""``PanopticEval(classes=...)``: panoptic quality in a loop, one image at a time.

``tests/test_parity_panoptic.py`` holds the loop to the run over PNG files, which
it holds to panopticapi. Here: the forms an image comes in, image ids, merging and
pickling, and what is refused.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from helpers import random_panoptic_cases
from hotcoco import Dataset, panoptic

# Cases whose maps and segments_info agree, as one corpus of twenty-odd images.
CASES = [case for case in random_panoptic_cases() if not case.png_only]
CLASSES = CASES[0].categories
IMAGES = [
    (case.gt[image_id], case.pred[image_id]) for case in CASES for image_id in sorted(case.gt)
]  # ((map, segments), (map, segments))


class Tensor:
    """What a CPU tensor is to the reader: no numpy array, but one ``asarray`` reads."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array if dtype is None else self.array.astype(dtype)


def as_dict(side):
    label_map, segments = side
    return {"segmentation": label_map, "segments_info": segments}


def as_huggingface(side):
    """``post_process_panoptic_segmentation``: an int32 tensor, and ``label_id``."""
    label_map, segments = side
    info = [{"id": s["id"], "label_id": s["category_id"], "was_fused": False, "score": 0.9} for s in segments]
    return {"segmentation": Tensor(label_map.astype(np.int32)), "segments_info": info}


def as_detectron2(side):
    """``output["panoptic_seg"]``, with the keys its heads add to a segment."""
    label_map, segments = side
    info = [{"id": s["id"], "category_id": s["category_id"], "isthing": True, "instance_id": 0} for s in segments]
    return Tensor(label_map.astype(np.int32)), info


def as_detectron2_output(side):
    return {"instances": object(), "sem_seg": object(), "panoptic_seg": as_detectron2(side)}


def fed(images, *, pred=lambda side: side, batch=7, classes=CLASSES, first_id=None):
    """An evaluator given ``images``, their predictions in the form ``pred`` makes."""
    ev = panoptic.PanopticEval(classes=classes)
    for start in range(0, len(images), batch):
        part = images[start : start + batch]
        gts = [as_dict(gt) for gt, _ in part]
        if first_id is not None:
            gts = [{**gt, "image_id": first_id + start + i} for i, gt in enumerate(gts)]
        ev.update(gts, [pred(side) for _, side in part])
    return ev


def scores(ev):
    ev.evaluate()
    return ev.results(), ev.eval_imgs


WANT = scores(fed(IMAGES))


def test_the_corpus_scores_something():
    results, eval_imgs = WANT
    assert len(eval_imgs) == len(IMAGES) > 20
    assert 0.1 < results["All"]["pq"] < 0.9
    assert results["Things"]["n"] and results["Stuff"]["n"]


@pytest.mark.parametrize("pred", [as_dict, as_huggingface, as_detectron2, as_detectron2_output, list, tuple])
@pytest.mark.parametrize("batch", [1, 7])
def test_model_outputs_go_in_as_they_are(pred, batch):
    assert scores(fed(IMAGES, pred=pred, batch=batch)) == WANT


def test_nothing_is_written_to_what_was_given():
    gt, pred = copy.deepcopy(IMAGES[0])
    given = [as_dict(gt)], [as_huggingface(pred)]
    before = copy.deepcopy((given[0][0]["segments_info"], given[1][0]["segments_info"]))
    panoptic.PanopticEval(classes=CLASSES).update(*given)
    assert (given[0][0]["segments_info"], given[1][0]["segments_info"]) == before


def test_a_segment_listed_twice_is_one_segment():
    """Hugging Face lists a fused stuff segment once per query it was fused from."""
    images = [(gt, (label_map, segments + segments[:2])) for gt, (label_map, segments) in IMAGES]
    assert scores(fed(images, pred=as_huggingface))[0] == WANT[0]


def test_a_stated_area_is_not_read():
    """Ground truth resized with its map keeps the file's ``area``."""
    images = [((m, [{**s, "area": 10**6} for s in segments]), pred) for (m, segments), pred in IMAGES]
    assert scores(fed(images)) == WANT


def test_classes_are_a_class_list_or_records():
    classes = Dataset.from_dict({"images": [], "annotations": [], "categories": CLASSES}).classes
    assert scores(fed(IMAGES, classes=classes)) == WANT
    ev = fed(IMAGES)
    report = ev.compute()
    assert report.provenance == "parity_verified" and report.deviations == []
    assert report.params["n_images"] == len(IMAGES)
    no_split = [{"id": c["id"], "name": c["name"]} for c in CLASSES]
    ev = fed(IMAGES, classes=no_split)
    assert ev.provenance() == "extension" and "isthing" in ev.reference_deviations()[0]


def test_an_image_seen_again_replaces_its_counts():
    ev = panoptic.PanopticEval(classes=CLASSES)
    gts = [{**as_dict(gt), "image_id": i + 1} for i, (gt, _) in enumerate(IMAGES)]
    ev.update(gts, [gt for gt, _ in IMAGES])  # a first pass, where every prediction is right
    assert ev.compute().metrics["SQ"] == 1.0
    order = np.random.default_rng(3).permutation(len(IMAGES))
    for i in order.tolist():
        ev.update([gts[i]], [IMAGES[i][1]])
    # `compute()` evaluates again: the earlier result is not of these images.
    report = ev.compute()
    assert report.metrics["PQ"] == WANT[0]["All"]["pq"]
    assert scores(ev) == WANT


def test_an_update_drops_the_result_it_outdates():
    ev = fed(IMAGES[:4])
    ev.evaluate()
    ev.update([], [])
    ev.results()  # no image, so still the result
    ev.update([as_dict(IMAGES[4][0])], [IMAGES[4][1]])
    for read in (ev.results, ev.report, ev.summary_lines, lambda: ev.stats, lambda: ev.eval_imgs):
        with pytest.raises(RuntimeError, match=r"evaluate\(\) must be called before"):
            read()


def test_an_image_id_on_either_side_is_the_image_s():
    with_ids = scores(fed(IMAGES, first_id=1))
    assert with_ids == WANT
    ev = panoptic.PanopticEval(classes=CLASSES)
    ids = [np.int64(5), np.array([6]), Tensor(np.array(7))]
    for i, image_id in enumerate(ids):
        gt, pred = IMAGES[i]
        ev.update([as_dict(gt)], [{**as_dict(pred), "image_id": image_id}])
    ev.evaluate()
    assert [r["image_id"] for r in ev.eval_imgs] == [5, 6, 7]


@pytest.mark.parametrize("first_id", [None, 1], ids=["counted", "given"])
@pytest.mark.parametrize("move", [lambda ev: pickle.loads(pickle.dumps(ev)), copy.deepcopy], ids=["pickle", "deepcopy"])
def test_shards_merge_to_the_whole_run(first_id, move):
    n = len(IMAGES) // 3
    parts = [IMAGES[:n], IMAGES[n : 2 * n], IMAGES[2 * n :]]
    shards = [fed(part, first_id=first_id and 1 + i * n) for i, part in enumerate(parts)]
    whole = panoptic.PanopticEval(classes=CLASSES)
    for shard in shards:
        whole.merge(move(shard))
    assert scores(whole) == WANT
    assert len(scores(shards[0])[1]) == n, "merge leaves the other evaluator as it was"


def test_merge_refuses_what_does_not_go_together():
    ev = fed(IMAGES[:3])
    want = scores(ev)
    with pytest.raises(ValueError, match="cannot merge with itself"):
        ev.merge(ev)
    with pytest.raises(ValueError, match="different classes"):
        ev.merge(panoptic.PanopticEval(classes=CLASSES[1:]))
    with pytest.raises(RuntimeError, match="carry ids"):
        ev.merge(fed(IMAGES[3:5], first_id=1))
    with pytest.raises(TypeError):
        ev.merge("shard")
    assert scores(ev) == want


SQUARE = np.ones((4, 4), dtype=np.int64)
PERSON = [{"id": 1, "category_id": 1}]
GOOD = {"segmentation": SQUARE, "segments_info": PERSON}

REFUSED = [
    # A mistake in the call: lists, and what an item is.
    ("a bare dict", GOOD, GOOD, TypeError, "two lists with one item per image, got dict and dict"),
    ("a bare map", SQUARE, SQUARE, TypeError, "two lists with one item per image"),
    ("a bare pair", [GOOD], (SQUARE, PERSON), ValueError, "gt has 1 items and pred has 2"),
    ("two bare pairs", (SQUARE, PERSON), (SQUARE, PERSON), TypeError, r"gt\[0\]: .* One image goes in a list of one"),
    ("a map alone", [GOOD], [SQUARE], TypeError, r"pred\[0\]: expected a dict .* got ndarray"),
    ("no segmentation", [GOOD], [{"segments_info": PERSON}], ValueError, r"pred\[0\]: missing key 'segmentation'"),
    ("no segments_info", [{"segmentation": SQUARE}], [GOOD], ValueError, r"gt\[0\]: missing key 'segments_info'"),
    ("segments_info None", [GOOD], [(SQUARE, None)], ValueError, r"pred\[0\]: segments_info is None"),
    ("segments_info a dict", [GOOD], [(SQUARE, PERSON[0])], TypeError, r"pred\[0\]: segments_info must be a list"),
    ("no category", [GOOD], [(SQUARE, [{"id": 1}])], ValueError, r"pred\[0\]: segments_info\[0\]: .*'category_id'"),
    ("a fractional label_id", [GOOD], [(SQUARE, [{"id": 1, "label_id": 1.5}])], ValueError, r"segments_info\[0\]"),
    # A mistake in the maps.
    ("a float map", [GOOD], [(SQUARE * 1.0, PERSON)], TypeError, r"pred\[0\]: segmentation has dtype float64"),
    ("a nested list", [GOOD], [(SQUARE.tolist(), PERSON)], TypeError, "segmentation must be a numpy integer array"),
    ("PNG colors", [GOOD], [(np.ones((4, 4, 3), np.uint8), PERSON)], ValueError, r"\[4, 4, 3\].*R \+ 256 \* G"),
    ("two sizes", [GOOD], [(np.ones((4, 5), np.int64), PERSON)], ValueError, "4 by 4 and pred.0. one of 4 by 5"),
    ("one size turned", [(np.ones((2, 8), np.int64), PERSON)], [GOOD], ValueError, "2 by 8 and pred.0. one of 4 by 4"),
    (
        "a negative id",
        [GOOD],
        [(SQUARE * -2, PERSON)],
        ValueError,
        r"gt\[0\] and pred\[0\]: predicted pixel 0 has a neg",
    ),
    ("a wide id", [(SQUARE << 32, PERSON)], [GOOD], ValueError, "segment ids must fit in 32 bits"),
    # Maps and segments that disagree.
    ("unlisted, pred", [GOOD], [(SQUARE, [])], ValueError, "predicted segment 1 is in the label map but not in seg"),
    ("unlisted, gt", [(SQUARE, [])], [GOOD], ValueError, "ground-truth segment 1 is in the label map but not in seg"),
    ("no pixels", [GOOD], [(SQUARE * 0, PERSON)], ValueError, "predicted segment 1 is in segments_info but not in the"),
    ("segment 0", [GOOD], [(SQUARE, [*PERSON, {"id": 0, "category_id": 1}])], ValueError, "number the segments from 1"),
    ("an unknown class", [GOOD], [(SQUARE, [{"id": 1, "category_id": 9}])], KeyError, "9"),
    ("an unknown class, gt", [(SQUARE, [{"id": 1, "category_id": 9}])], [GOOD], KeyError, "9"),
    # Image ids.
    ("an id twice", [{**GOOD, "image_id": 3}] * 2, [GOOD] * 2, ValueError, "both image 3"),
    ("an id on some", [{**GOOD, "image_id": 3}, GOOD], [GOOD] * 2, ValueError, "carry no image_id"),
    ("two ids", [{**GOOD, "image_id": 3}], [{**GOOD, "image_id": 4}], ValueError, "name images 3 and 4"),
    ("an id where there were none", [{**GOOD, "image_id": 3}], [GOOD], RuntimeError, "earlier updates gave none"),
]


@pytest.mark.parametrize("gt, pred, error, match", [r[1:] for r in REFUSED], ids=[r[0] for r in REFUSED])
def test_a_refused_update_leaves_the_evaluator_as_it_was(gt, pred, error, match):
    ev = fed(IMAGES[:3])
    ev.evaluate()
    with pytest.raises(error, match=match):
        ev.update(gt, pred)
    results = ev.results()  # still there: nothing was given
    assert (results, ev.eval_imgs) == scores(fed(IMAGES[:3]))


def test_ground_truth_without_pixels_is_a_miss():
    """A small segment can vanish when its map is resized: nothing matched it."""
    ev = panoptic.PanopticEval(classes=CLASSES)
    ev.update([(SQUARE, [*PERSON, {"id": 2, "category_id": 1}])], [GOOD])
    ev.evaluate()
    assert ev.eval_imgs[0]["missed"] == [2]


def test_the_two_kinds_of_evaluator_do_not_mix(tmp_path):
    paths = CASES[0].write(tmp_path)
    whole = panoptic.PanopticEval(paths["gt"][0], paths["pred"][0])
    for call in (
        lambda: whole.update([GOOD], [GOOD]),
        lambda: whole.merge(fed(IMAGES[:1])),
        lambda: fed(IMAGES[:1]).merge(whole),
        lambda: pickle.dumps(whole),
    ):
        with pytest.raises(RuntimeError, match="made with its ground truth and predictions"):
            call()
    whole.evaluate()

    path = paths["gt"][0]
    for args, kwargs in [
        ((), {}),
        ((path,), {}),
        ((), {"pred": path}),
        ((path, path), {"classes": CLASSES}),
        ((), {"classes": CLASSES, "gt_folder": tmp_path}),
    ]:
        with pytest.raises(TypeError, match="a ground truth and predictions, or classes= alone"):
            panoptic.PanopticEval(*args, **kwargs)
    with pytest.raises(TypeError, match="classes must be a Classes or a list of dicts"):
        panoptic.PanopticEval(classes=3)
    with pytest.raises(ValueError, match="invalid PanopticEval state"):
        panoptic.PanopticEval._from_bytes(b"HCDE")
