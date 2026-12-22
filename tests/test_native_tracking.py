"""``TrackingEval.update(gt, pred)``: a dataset of videos, one video, or a loop.

``tests/test_parity_tracking.py`` holds the numbers to TrackEval on every one of these
routes. This file holds what is around them: how a loop names its videos, what an update
refuses and that it then keeps nothing, and the forms that go away in 2.0.
"""

from __future__ import annotations

import copy
import pickle
import re
import warnings

import numpy as np
import pytest
from hotcoco import (
    Annotations,
    Dataset,
    HotcocoDeprecationWarning,
    HotcocoWarning,
    Predictions,
    ReferenceDeviationWarning,
)
from hotcoco.tracking import TrackingEval

BOX = [10, 10, 30, 50]
FAR = [200, 200, 220, 240]


def frame(*objects, **columns):
    """One item of a loop: ``(track, box)`` per object."""
    return {
        "boxes": np.array([box for _, box in objects], dtype=float).reshape(-1, 4),
        "track_ids": [track for track, _ in objects],
        **columns,
    }


# Two tracks over three frames, the last without the second, and a tracker that swaps
# the first one's id in the last frame.
GT = [frame((1, BOX), (2, FAR)), frame((1, BOX), (2, FAR)), frame((1, BOX))]
PRED = [frame((7, BOX), (8, FAR)), frame((7, BOX)), frame((9, BOX))]


def video_dataset(videos=("a", "b"), **row):
    """``GT`` as a dataset, once per video, with ``row`` added to every annotation."""
    images, annotations = [], []
    for v in videos:
        for f, item in enumerate(GT):
            images.append({"id": len(images) + 1, "width": 640, "height": 480, "video_id": v, "frame_index": 5 + f})
            for (x1, y1, x2, y2), track in zip(item["boxes"], item["track_ids"]):
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": len(images),
                        "category_id": 1,
                        "track_id": track,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        **row,
                    }
                )
    return dataset([{"id": v} for v in videos], images, annotations)


def dataset(videos, images, annotations):
    classes = [{"id": 1, "name": "pedestrian"}, {"id": 2, "name": "other"}]
    given = {"images": images, "annotations": annotations, "categories": classes}
    return Dataset.from_dict({**given, "videos": videos} if videos else given)


def predictions(videos=("a", "b"), **columns):
    rows = [
        (v, 5 + f, track, box)
        for v in videos
        for f, item in enumerate(PRED)
        for box, track in zip(item["boxes"], item["track_ids"])
    ]
    sequence_ids, frame_ids, track_ids, boxes = zip(*rows)
    given = {"sequence_ids": sequence_ids, "frame_ids": frame_ids, "track_ids": track_ids, "xyxy": boxes}
    return Predictions(
        **{name: np.array(column) for name, column in {**given, **columns}.items() if column is not None}
    )


def values(report):
    return report.to_dict()


def test_a_loop_a_sequence_and_a_dataset_agree():
    loop, one_by_one, whole = TrackingEval(), TrackingEval(), TrackingEval()
    for name in "ab":
        loop.update(GT, PRED, sequence_id=name)
    gt, pred = video_dataset(), predictions()
    for seq in gt.sequences:
        one_by_one.update(seq, pred.filter(sequence_ids=[seq.id]))
    assert whole.update(gt, pred) is None
    assert values(loop.compute()) == values(whole.compute()) == values(one_by_one.compute())
    report = whole.compute()
    assert sorted(report.per_group) == ["a", "b"]
    assert report.per_group["a"]["Frames"] == 3 and report.metrics["GT_Dets"] == 10
    assert report.per_group["a"]["IDSW"] == 1 and report.per_group["a"]["CLR_FN"] == 1
    assert report.params["protocol"] is None


def test_an_item_is_a_dict_the_types_or_an_image():
    gt = video_dataset(["a"])
    typed = [Annotations(xyxy=item["boxes"], track_ids=item["track_ids"]) for item in GT]
    found = [Predictions(xyxy=item["boxes"], track_ids=item["track_ids"]) for item in PRED]
    want = TrackingEval()
    want.update(GT, PRED, sequence_id="a")
    for targets, outputs in [(typed, found), (list(gt), PRED), (tuple(GT), tuple(found)), (gt.sequences[0][:], found)]:
        ev = TrackingEval()
        ev.update(targets, outputs, sequence_id="a")
        assert values(ev.compute()) == values(want.compute())


def test_what_a_dict_holds_beside_the_columns_is_ignored():
    """A torchvision target has more keys, and a tracker's output has scores and masks."""
    more = {"image_id": object(), "iscrowd": [0.5], "area": "?", "scores": [], "masks": 1, "crowd": 1, "score": 1}
    ev, want = TrackingEval(), TrackingEval()
    ev.update([{**item, **more} for item in GT], [{**item, **more} for item in PRED])
    want.update(GT, PRED)
    assert values(ev.compute()) == values(want.compute())


def test_a_frame_without_objects_counts():
    empty = {"boxes": np.zeros((0, 4)), "track_ids": np.zeros(0, dtype=int)}
    ev = TrackingEval()
    ev.update([*GT, empty, empty], [*PRED, empty, empty])
    assert ev.compute().per_group["1"]["Frames"] == 5


def test_a_video_without_predictions_is_all_misses():
    ev = TrackingEval()
    ev.update(video_dataset(), predictions(["a"]))
    rows = ev.compute().per_group
    assert rows["b"]["CLR_FN"] == rows["b"]["GT_Dets"] == 5 and rows["b"]["Dets"] == 0
    none = TrackingEval()
    none.update(video_dataset(), Predictions(xyxy=np.zeros((0, 4)), track_ids=[]))
    assert none.compute().metrics["CLR_FN"] == 10


def test_videos_without_an_id_are_numbered():
    ev = TrackingEval()
    for _ in range(11):
        ev.update(GT, PRED)
    report = ev.compute()
    assert set(report.per_group) == {str(n) for n in range(1, 12)}
    table = str(report).split("\n\n")[0].splitlines()
    assert [line.split()[0] for line in table[1:]] == [*map(str, range(1, 12)), "COMBINED"], "2 before 10"
    assert ev.sequence_curves(11) == ev.sequence_curves("11") == ev.sequence_curves(np.int64(1))
    back = pickle.loads(pickle.dumps(ev))
    back.update(GT, PRED)
    assert "12" in back.compute().per_group, "a copy counts on"


def test_ids_that_are_numbers_are_read_back_as_text():
    ev = TrackingEval()
    ev.update(GT, PRED, sequence_id=20)
    ev.update(video_dataset([3]), predictions([3]))
    assert set(ev.compute().per_group) == {"3", "20"}
    with pytest.raises(ValueError, match="20"):
        ev.update(GT, PRED, sequence_id="20")
    with pytest.raises(KeyError, match="4"):
        ev.sequence_curves(4)


def test_ids_in_some_updates_and_none_in_others_are_a_runtime_error():
    named, counted = TrackingEval(), TrackingEval()
    named.update(GT, PRED, sequence_id="a")
    counted.update(GT, PRED)
    with pytest.raises(RuntimeError, match="gives no sequence_id, and the evaluator's earlier updates gave one"):
        named.update(GT, PRED)
    for update in [
        lambda: counted.update(GT, PRED, sequence_id="a"),
        lambda: counted.update(video_dataset(), predictions()),
        lambda: counted.update("a", [], [], num_frames=1),
    ]:
        with pytest.raises(RuntimeError, match="gives a sequence_id, and the evaluator's earlier updates gave none"):
            update()
    assert list(named.compute().per_group) == ["a"] and list(counted.compute().per_group) == ["1"]


def test_shards_merge_by_the_id_of_the_video():
    whole, one, two = TrackingEval(), TrackingEval(), TrackingEval()
    whole.update(video_dataset(), predictions())
    one.update(GT, PRED, sequence_id="b")
    two.update(GT, PRED, sequence_id="a")
    one.merge(pickle.loads(pickle.dumps(two)))
    assert values(one.compute()) == values(whole.compute())

    counted, other = TrackingEval(), TrackingEval()
    counted.update(GT, PRED)
    other.update(GT, PRED)
    for left, right in [(counted, other), (counted, whole), (whole, counted)]:
        before = values(left.compute())
        with pytest.raises(ValueError, match="give every update a sequence_id"):
            left.merge(right)
        assert values(left.compute()) == before
    empty = TrackingEval()
    empty.merge(counted)
    empty.update(GT, PRED)
    assert set(empty.compute().per_group) == {"1", "2"}, "an evaluator with nothing yet takes over the count"


def test_an_update_that_fails_keeps_nothing():
    ev = TrackingEval()
    ev.update(GT, PRED, sequence_id="b")
    before = values(ev.compute())
    with pytest.raises(ValueError, match='"?b"?.*already'):
        ev.update(video_dataset(), predictions())
    twice = predictions()
    twice = Predictions(
        xyxy=np.concatenate([twice.xyxy, twice.xyxy[-1:]]),
        track_ids=[*twice.track_ids, twice.track_ids[-1]],
        sequence_ids=["c" if v == "b" else v for v in [*twice.sequence_ids, "b"]],
        frame_ids=[*twice.frame_ids, twice.frame_ids[-1]],
    )
    with pytest.raises(ValueError, match=r"sequence c, frame 7: prediction track id\(s\) 9 appear more than once"):
        ev.update(video_dataset(["a", "c"]), twice)
    assert values(ev.compute()) == before


def test_a_message_has_the_track_id_as_it_was_given():
    twice = [*PRED[:2], frame(("red car", BOX), ("red car", FAR))]
    texts = [{**item, "track_ids": [f"track {t}" for t in item["track_ids"]]} for item in PRED[:2]]
    with pytest.raises(ValueError, match=r'sequence 1, frame 2: prediction track id\(s\) "red car" appear'):
        TrackingEval().update(GT, [*texts, twice[2]])
    broken = frame(("red car", [0, 0, np.inf, 1]))
    with pytest.raises(ValueError, match=r'sequence 1, frame 2: prediction track "red car": '):
        TrackingEval().update(GT, [*texts, broken])


NAN = {"xyxy": np.full((4, 4), np.nan)}
TRACKLESS = {"boxes": [BOX]}
REFUSED = {
    "a prediction on another sequence": (
        lambda ev: ev.update(video_dataset().sequences[1], predictions()),
        'on the sequence "a", and this update is of the sequence "b" alone.*filter\\(sequence_ids=',
    ),
    "a prediction on a sequence the ground truth lacks": (
        lambda ev: ev.update(video_dataset(["a"]), predictions()),
        'on the sequence "b", which the ground truth does not have',
    ),
    "a prediction on a frame the ground truth lacks": (
        lambda ev: ev.update(video_dataset(["a"]), predictions(["a"], frame_ids=[5, 5, 6, 9])),
        'on frame 9 of the sequence "a"',
    ),
    "a prediction on an image the ground truth lacks": (
        lambda ev: ev.update(
            video_dataset(["a"]), predictions(["a"], sequence_ids=None, frame_ids=None, image_ids=[1, 1, 2, 44])
        ),
        "on the image 44, which the ground truth does not have",
    ),
    "predictions that say no place": (
        lambda ev: ev.update(video_dataset(["a"]), predictions(["a"], sequence_ids=None, frame_ids=None)),
        "do not say which images they are on",
    ),
    "a dataset of stills": (
        lambda ev: ev.update(dataset([], [{"id": 1}], []), predictions()),
        "no video dataset.*videos list, and a video_id",
    ),
    "predictions without tracks": (
        lambda ev: ev.update(video_dataset(), predictions(track_ids=None)),
        "the predictions have no track_ids",
    ),
    "one prediction without a track": (
        lambda ev: ev.update(
            video_dataset(["a"]),
            Predictions.from_records(
                [
                    {"image_id": 1, "category_id": 1, "bbox": BOX, "score": 1, "track_id": 1},
                    {"image_id": 1, "category_id": 1, "bbox": BOX, "score": 1},
                ]
            ),
        ),
        "prediction row 1 has no track_id",
    ),
    "one annotation without a track": (
        lambda ev: ev.update(
            dataset(
                [{"id": 1}],
                [{"id": 1, "video_id": 1}],
                [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": BOX, "track_id": 1},
                    {"id": 9, "image_id": 1, "category_id": 1, "bbox": BOX},
                ],
            ),
            predictions([1], frame_ids=[0, 0, 0, 0]),
        ),
        "annotation 9 has no track_id",
    ),
    "a box that is not finite": (
        lambda ev: ev.update(video_dataset(["a"]), predictions(["a"], **NAN)),
        "sequence a, frame 5: prediction track 7: ",
    ),
    "a loop without tracks": (
        lambda ev: ev.update(GT, [*PRED[:2], TRACKLESS]),
        r"pred\[2\]: the objects have no track_ids",
    ),
    "a loop without boxes": (
        lambda ev: ev.update([*GT[:2], {"track_ids": [1]}], PRED),
        r"gt\[2\]: the objects have no boxes",
    ),
    "a misspelled key": (
        lambda ev: ev.update([{"boxes": [BOX], "track_id": [1]}, *GT[1:]], PRED),
        r"gt\[0\]: key 'track_id' is not read from a dict item, which spells it 'track_ids'",
    ),
    "labels in some frames": (
        lambda ev: ev.update([{**GT[0], "labels": [1, 1]}, *GT[1:]], PRED),
        r"gt\[0\] has labels that are numbers and gt\[1\] has no labels",
    ),
    "tracks that are text and numbers": (
        lambda ev: ev.update(GT, [*PRED[:2], frame(("nine", BOX))]),
        "the track ids of pred",
    ),
    "lists of different lengths": (
        lambda ev: ev.update(GT, PRED[:2]),
        "gt has 3 items and pred has 2.*one item per frame",
    ),
    "a sequence_id beside a dataset": (
        lambda ev: ev.update(video_dataset(), predictions(), sequence_id="a"),
        "sequence_id names a video given as two lists",
    ),
    "a sequence_id beside a sequence": (
        lambda ev: ev.update(video_dataset().sequences[0], predictions(["a"]), sequence_id="a"),
        "sequence_id names a video given as two lists",
    ),
    "a sequence_id that is no id": (lambda ev: ev.update(GT, PRED, sequence_id=1.5), "sequence_id"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_an_update_refuses(name):
    call, message = REFUSED[name]
    ev = TrackingEval()
    with pytest.raises(ValueError, match=message):
        call(ev)
    with pytest.raises(RuntimeError, match="update"):
        ev.compute()


WRONG_KIND = {
    "a dataset beside a list": (lambda ev: ev.update(video_dataset(), PRED), "got Dataset and list"),
    "arrays": (lambda ev: ev.update(np.zeros((1, 9)), np.zeros((1, 9))), "got ndarray and ndarray"),
    "swapped types": (lambda ev: ev.update(predictions(), video_dataset()), "got Predictions and Dataset"),
    "swapped items": (
        lambda ev: ev.update([predictions(["a"])], [video_dataset(["a"])[0]]),
        r"gt\[0\]: got a Predictions as ground truth: the two lists look swapped",
    ),
    "an item of rows": (lambda ev: ev.update([[1, 2]], [{}]), r"gt\[0\]: expected an Annotations, an Image, or a dict"),
    "a sequence_id of the wrong kind": (lambda ev: ev.update(GT, PRED, sequence_id=[1]), "sequence_id"),
    "one argument": (lambda ev: ev.update(GT), r"update\(\) missing required argument: 'pred'"),
    "three arguments": (lambda ev: ev.update("a", GT, PRED), r"update\(\) takes gt, pred by position, got 3 arguments"),
    "an argument twice": (lambda ev: ev.update(GT, PRED, gt=GT), "multiple values for argument 'gt'"),
    "an unknown keyword": (lambda ev: ev.update(GT, PRED, sequence="a"), "unexpected keyword argument 'sequence'"),
    "rows without num_frames": (lambda ev: ev.update(name="a", gt=[], pred=[]), "'num_frames'"),
    "a keyword of the other form": (
        lambda ev: ev.update("a", [], [], num_frames=1, sequence_id="b"),
        "unexpected keyword argument 'sequence_id'",
    ),
    "a protocol that is no string": (lambda ev: TrackingEval(protocol=17), "protocol"),
    "a geometry that is no string": (lambda ev: TrackingEval(17), "geometry"),
}


@pytest.mark.parametrize("name", WRONG_KIND)
def test_an_argument_of_the_wrong_kind(name):
    call, message = WRONG_KIND[name]
    with pytest.raises(TypeError, match=message):
        call(TrackingEval())


def test_arguments_go_by_name_too():
    ev, want = TrackingEval(), TrackingEval()
    ev.update(pred=PRED, gt=GT, sequence_id=None)
    want.update(GT, PRED)
    assert values(ev.compute()) == values(want.compute())


# --- protocols ---------------------------------------------------------------------


def test_a_protocol_scores_pedestrians_and_leaves_out_what_is_marked():
    labels = [np.full(len(item["track_ids"]), 1) for item in GT]
    gt = [{**item, "labels": of} for item, of in zip(GT, labels)]
    plain = TrackingEval(protocol="mot17")
    plain.update(gt, PRED)
    assert plain.compute().metrics["GT_Dets"] == 5
    marked = [{**item, "ignore": np.array(item["track_ids"]) == 2} for item in gt]
    other = [{**item, "labels": item["track_ids"]} for item in GT]  # track 2 is a person on a vehicle
    for targets in (marked, other):
        ev = TrackingEval(protocol="mot17")
        ev.update(targets, PRED)
        report = ev.compute()
        assert report.metrics["GT_Dets"] == 3 and report.deviations == []
    assert report.metrics["Dets"] == 3, "a match with a person on a vehicle is no false positive"


def test_without_a_protocol_a_label_is_not_read():
    plain, labeled, texts = TrackingEval(), TrackingEval(), TrackingEval()
    plain.update(GT, PRED)
    labeled.update([{**item, "labels": [5] * len(item["track_ids"])} for item in GT], PRED)
    texts.update(GT, [{**item, "labels": ["dog"] * len(item["track_ids"])} for item in PRED])
    assert values(plain.compute()) == values(labeled.compute()) == values(texts.compute())


def test_marked_ground_truth_is_kept_without_a_protocol_and_says_so():
    ev = TrackingEval()
    ev.update([{**item, "ignore": [1] * len(item["track_ids"])} for item in GT], PRED)
    with pytest.warns(ReferenceDeviationWarning, match="marked ignore"):
        report = ev.compute()
    assert report.metrics["GT_Dets"] == 5 and report.provenance == "extension"
    whole = TrackingEval()
    whole.update(video_dataset(ignore=1), predictions())
    with pytest.warns(ReferenceDeviationWarning, match="marked ignore"):
        assert whole.compute().metrics["GT_Dets"] == 10


def test_labels_a_protocol_cannot_read():
    texts = [{**item, "labels": ["pedestrian"] * len(item["track_ids"])} for item in GT]
    for protocol in ("mot16", "mot17", "mot20"):
        with pytest.raises(ValueError, match=f"ground truth has no labels, and {protocol} scores class 1"):
            TrackingEval(protocol=protocol).update(GT, PRED)
        with pytest.raises(ValueError, match="ground truth labels are strings.*map_labels"):
            TrackingEval(protocol=protocol).update(texts, PRED)
    for targets in (GT, texts):
        TrackingEval(protocol="mot15").update(targets, PRED)  # MOT15 reads no ground-truth class
    outputs = [{**item, "labels": ["pedestrian"] * len(item["track_ids"])} for item in PRED]
    with pytest.raises(ValueError, match="prediction labels are strings"):
        TrackingEval(protocol="mot15").update(GT, outputs)


def test_the_protocol_reads_back_in_lower_case():
    for given in ("mot17", "MOT17", "Mot17"):
        ev = TrackingEval("box", protocol=given)
        assert ev.protocol == "mot17"
        assert copy.copy(ev).protocol == pickle.loads(pickle.dumps(ev)).protocol == "mot17"
    assert TrackingEval().protocol is TrackingEval(protocol=None).protocol is None
    with pytest.raises(ValueError, match='protocol must be "mot15", "mot16", "mot17", or "mot20", got "kitti"'):
        TrackingEval(protocol="kitti")
    with pytest.raises(ValueError, match='geometry must be "box".*got "mask"'):
        TrackingEval("mask")


# --- the forms that go away in 2.0 -------------------------------------------------


def test_the_new_forms_give_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", HotcocoWarning)
        ev = TrackingEval(protocol="mot15")
        ev.update(GT, PRED)
        ev.compute()
        TrackingEval("box").update(video_dataset(), predictions())
        assert ev.protocol == "mot15"


def test_the_earlier_constructor_is_the_new_one():
    for old in (lambda: TrackingEval("MOT17"), lambda: TrackingEval(benchmark="mot17")):
        with pytest.warns(HotcocoDeprecationWarning, match=re.escape('protocol="mot17"')):
            ev = old()
        assert ev.protocol == "mot17"
    with pytest.warns(HotcocoDeprecationWarning):
        assert TrackingEval(None).protocol is None
    with pytest.raises(ValueError, match="earlier name of protocol"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TrackingEval(protocol="mot17", benchmark="mot17")
