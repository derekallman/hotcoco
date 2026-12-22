"""Video in the data model: sequences, frames, and tracks.

A dataset with a ``videos`` list is one of video. Every case that names ids runs twice,
with number ids and with the same ids as strings. ``tests/test_parity_tracking.py`` holds
what an evaluator makes of these to TrackEval.
"""

from __future__ import annotations

import copy
import json
import pickle
import re

import hotcoco
import numpy as np
import pytest
from hotcoco import COCO, Annotations, Dataset, Predictions, detection

NUMBERS = {"v": lambda i: i, "i": lambda i: i, "c": lambda i: i, "t": lambda i: i, "a": lambda i: i}
TEXTS = {
    "v": lambda i: f"MOT-{i:02d}",
    "i": lambda i: f"img/{i}",
    "c": lambda i: f"/m/{i}",
    "t": lambda i: f"track {i}",
    "a": lambda i: f"ann-{i}",
}
IDS = pytest.mark.parametrize("ids", [NUMBERS, TEXTS], ids=["numbers", "texts"])


def data(ids=NUMBERS):
    """Two videos whose frames are interleaved in the file and out of order in time.

    Video 7 has the frames 3, 1, and 2 (images 1, 3, 5) and video 4 the frames 11 and 10
    (images 2 and 4). Track 1 is a different object in each.
    """
    v, i, c, t, a = (ids[k] for k in "victa")
    frames = [(1, 7, 3), (2, 4, 11), (3, 7, 1), (4, 4, 10), (5, 7, 2)]
    # (annotation, image, class, track)
    rows = [(1, 1, 1, 1), (2, 2, 2, 1), (3, 3, 1, 1), (4, 3, 2, 2), (5, 4, 2, 1), (6, 5, 1, 1), (7, 5, 1, None)]
    annotations = []
    for ann, image, label, track in rows:
        record = {
            "id": a(ann),
            "image_id": i(image),
            "category_id": c(label),
            "bbox": [10.0 * ann, 5.0, 20.0, 10.0],
            "area": 200.0,
            "iscrowd": 0,
        }
        if track is not None:
            record["track_id"] = t(track)
        annotations.append(record)
    return {
        "videos": [
            {
                "id": v(7),
                "name": "seven",
                "width": 640,
                "height": 480,
                "frame_rate": 29.97,
                "neg_category_ids": [c(2)],
                "not_exhaustive_category_ids": [c(1)],
                "metadata": {"dataset": "x"},
            },
            {"id": v(4)},
        ],
        "images": [
            {"id": i(image), "width": 640, "height": 480, "video_id": v(video), "frame_index": frame, "blur": 0.5}
            for image, video, frame in frames
        ],
        "annotations": annotations,
        "categories": [{"id": c(1), "name": "person"}, {"id": c(2), "name": "car"}],
    }


@pytest.fixture(params=[NUMBERS, TEXTS], ids=["numbers", "texts"])
def ids(request):
    return request.param


@pytest.fixture
def gt(ids):
    return Dataset.from_dict(data(ids))


def image_ids(images):
    return [image.id for image in images]


def shown(given):
    """An id as a message or a repr writes it."""
    return json.dumps(given)


def test_a_sequence_is_its_frames_in_order_and_its_facts(ids, gt):
    v, i = ids["v"], ids["i"]
    assert [seq.id for seq in gt.sequences] == [v(7), v(4)], "in file order"
    seven, four = gt.sequences
    assert isinstance(seven, hotcoco.Sequence) and len(seven) == 3 and len(four) == 2
    assert image_ids(seven) == [i(3), i(5), i(1)] and [f.frame_id for f in seven] == [1, 2, 3]
    assert image_ids(four) == [i(4), i(2)] and [f.frame_id for f in four] == [10, 11], "the file's numbers"
    assert seven[0].id == i(3) and seven[-1].id == i(1) and seven[np.int64(1)].id == i(5)
    assert isinstance(seven[1:], list) and image_ids(seven[1:]) == [i(5), i(1)] and seven[5:] == []
    assert (seven.name, seven.width, seven.height, seven.frame_rate) == ("seven", 640, 480, 29.97)
    assert (four.name, four.width, four.height, four.frame_rate) == (None, None, None, None)
    assert seven.absent_labels == [ids["c"](2)] and seven.partial_labels == [ids["c"](1)]
    assert four.absent_labels == four.partial_labels == []
    assert seven.extra == {"metadata": {"dataset": "x"}} and four.extra == {}
    assert seven.annotations.ids.tolist() == [ids["a"](n) for n in (1, 3, 4, 6, 7)], "in file order"
    assert repr(four) == f"Sequence(id={shown(v(4))}, 2 frames)"
    assert repr(gt) == "Dataset(2 sequences, 5 images, 7 annotations, 2 classes)"
    with pytest.raises(IndexError, match="index 3 is out of range for 3 rows"):
        seven[3]
    with pytest.raises(TypeError, match="an index is a position or a slice"):
        seven["a"]


def test_an_image_names_its_sequence_and_frame(ids, gt):
    v, i = ids["v"], ids["i"]
    assert image_ids(gt) == [i(n) for n in (1, 2, 3, 4, 5)], "the dataset keeps the file's order"
    assert [f.sequence_id for f in gt] == [v(n) for n in (7, 4, 7, 4, 7)]
    assert [f.frame_id for f in gt] == [3, 11, 1, 10, 2]
    assert type(gt[0].frame_id) is int
    assert gt[0].extra == {"blur": 0.5}, "both keys are attributes"
    assert repr(gt[0]) == f"Image(id={shown(i(1))}, 640x480, frame 3 of {shown(v(7))}, 1 objects)"


def test_the_columns_of_a_video(ids, gt):
    v, t, a = ids["v"], ids["t"], gt.annotations
    tracks = [t(1), t(1), t(1), t(2), t(1), t(1)]
    assert a.track_ids.tolist() == [*tracks, -1 if ids is NUMBERS else None]
    assert a.sequence_ids.tolist() == [v(n) for n in (7, 4, 7, 7, 4, 7, 7)]
    assert a.frame_ids.dtype == np.int64 and a.frame_ids.tolist() == [3, 11, 1, 1, 10, 2, 2]
    assert a.track_ids.dtype == a.sequence_ids.dtype == (np.int64 if ids is NUMBERS else object)
    assert a[1:3].track_ids.tolist() == [t(1), t(1)] and a[1:3].frame_ids.tolist() == [11, 1]
    assert gt[2].annotations.sequence_ids.tolist() == [v(7), v(7)]
    assert "video_id" not in a.to_records()[0], "a record names its image"


def test_a_null_or_negative_track_id_is_no_track(tmp_path):
    """How a tracker's file marks a detection that is in no track."""
    rows = [{"image_id": 1, "score": 0.5, "track_id": track} for track in (3, -1, None)]
    (tmp_path / "pred.json").write_text(json.dumps(rows))
    for pred in (Predictions.from_records(rows), Predictions.load(tmp_path / "pred.json")):
        assert pred.track_ids.tolist() == [3, -1, -1] and pred.to_records() == rows
    spec = data()
    spec["annotations"][3]["track_id"] = -1
    assert Dataset.from_dict(spec).annotations.track_ids.tolist() == [1, 1, 1, -1, 1, 1, -1]


def test_stills_have_no_sequences():
    stills = data()
    del stills["videos"]
    gt = Dataset.from_dict(stills)
    assert gt.sequences == [] and gt[0].sequence_id is None and gt[0].frame_id is None
    assert gt[0].extra == {"video_id": 7, "frame_index": 3, "blur": 0.5}, "keys like any other"
    assert gt.annotations.sequence_ids is None and gt.annotations.frame_ids is None
    assert gt.annotations.track_ids.tolist() == [1, 1, 1, 2, 1, 1, -1], "a track id needs no video"
    assert repr(gt) == "Dataset(5 images, 7 annotations, 2 classes)"
    assert "sequence_count" not in gt.stats()
    for call in (lambda: gt.filter(sequence_ids=7), lambda: gt.filter(sequence_ids=[])):
        with pytest.raises(ValueError, match="this dataset has none"):
            call()
    with pytest.raises(KeyError, match="no sequence has id 7"):
        gt.get(sequence_id=7)
    assert Dataset.from_dict({**stills, "videos": []}).sequences == []


@IDS
def test_frames_without_numbers_are_counted_from_0(ids):
    spec = data(ids)
    for image in spec["images"]:
        del image["frame_index"]
    gt = Dataset.from_dict(spec)
    assert [f.frame_id for f in gt] == [0, 0, 1, 1, 2]
    assert image_ids(gt.sequences[0]) == [ids["i"](n) for n in (1, 3, 5)], "in file order"
    # The number is part of what a frame is, so it outlives the frames before it.
    assert [f.frame_id for f in gt[2:]] == [1, 1, 2]
    assert [f.frame_id for f in Dataset.from_dict(gt[2:].to_dict())] == [1, 1, 2]


def test_get(ids, gt):
    v, i = ids["v"], ids["i"]
    assert gt.get(sequence_id=v(4)) == gt.sequences[1]
    assert gt.get(image_id=i(4)) == gt[3]
    with pytest.raises(KeyError, match=f"no sequence has id {shown(v(9))}"):
        gt.get(sequence_id=v(9))
    for given in ({}, {"image_id": i(1), "sequence_id": v(7)}):
        with pytest.raises(TypeError, match="one of image_id= and sequence_id="):
            gt.get(**given)
    other = TEXTS if ids is NUMBERS else NUMBERS
    with pytest.raises(TypeError if ids is TEXTS else ValueError, match="sequence_id"):
        gt.get(sequence_id=other["v"](4) if ids is TEXTS else -1)


def test_round_trips(ids, gt, tmp_path):
    spec = data(ids)
    path = tmp_path / "video.json"
    path.write_text(json.dumps(spec))
    loaded = Dataset.load(path)
    assert loaded == gt and [*loaded.sequences] == [*gt.sequences]
    assert gt.to_dict() == spec, "key for key what came in"
    gt.save(tmp_path / "saved.json")
    assert json.loads((tmp_path / "saved.json").read_text()) == spec
    for again in (Dataset.load(tmp_path / "saved.json"), pickle.loads(pickle.dumps(gt)), copy.deepcopy(gt)):
        assert again == gt and again.sequences == gt.sequences
        assert again.annotations.track_ids.tolist() == gt.annotations.track_ids.tolist()
        assert again.annotations.frame_ids.tolist() == gt.annotations.frame_ids.tolist()
    rows = pickle.loads(pickle.dumps(gt.annotations))
    assert rows == gt.annotations and rows.sequence_ids.tolist() == gt.annotations.sequence_ids.tolist()
    image = pickle.loads(pickle.dumps(gt[1]))
    assert image == gt[1] and (image.sequence_id, image.frame_id) == (ids["v"](4), 11)
    seven = gt.sequences[0]
    again = pickle.loads(pickle.dumps(seven))
    assert again == seven and again != gt.sequences[1] and image_ids(again) == image_ids(seven)
    assert (again.name, again.extra, len(again[0].annotations)) == (seven.name, seven.extra, 2)


def test_numpy_values_are_numbers():
    spec, plain = data(), Dataset.from_dict(data())
    spec["videos"][0]["id"] = np.int64(7)
    spec["videos"][0]["width"] = np.int32(640)
    spec["videos"][0]["frame_rate"] = np.float64(29.97)
    spec["videos"][0]["neg_category_ids"] = np.array([2])
    spec["videos"][0]["not_exhaustive_category_ids"] = [np.int64(1)]
    for image in spec["images"]:
        image["video_id"], image["frame_index"] = np.int64(image["video_id"]), np.uint8(image["frame_index"])
    for ann in spec["annotations"]:
        if "track_id" in ann:
            ann["track_id"] = np.int32(ann["track_id"])
    gt = Dataset.from_dict(spec)
    assert [*gt] == [*plain] and gt.sequences == plain.sequences
    assert gt.annotations.track_ids.tolist() == plain.annotations.track_ids.tolist()
    rows = [{"video_id": np.int64(7), "frame_index": np.int64(1), "track_id": np.int64(3), "score": 0.5}]
    pred = Predictions.from_records(rows)
    assert (pred.sequence_ids[0], pred.frame_ids[0], pred.track_ids[0]) == (7, 1, 3)


def broken(change):
    spec = data()
    change(spec)
    return spec


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda d: d["images"][1].pop("video_id"), r"images\[1\] \(id 2\) has no video_id"),
        (lambda d: d["images"][1].update(video_id=9), r"images\[1\]: field 'video_id': no video has the id 9"),
        (lambda d: d["images"][1].update(video_id=-4), r"images\[1\]: field 'video_id': .*-4"),
        (lambda d: d["images"][1].update(video_id="4"), r"images\[1\]: field 'video_id': no video has the id .4"),
        (lambda d: d["images"][1].update(frame_index=1.5), r"images\[1\]: field 'frame_index': .*1\.5"),
        (lambda d: d["images"][1].update(frame_index=-1), r"images\[1\]: field 'frame_index': .*-1"),
        (
            lambda d: d["images"][2].pop("frame_index"),
            r"images\[2\] \(id 3\): some frames of video 7 have a frame_index",
        ),
        (lambda d: d["videos"][1].pop("id"), r"videos\[1\]: dict missing 'id'"),
        (lambda d: d["videos"][1].update(id=7), r"videos\[0\] and videos\[1\] both have the id 7"),
        (lambda d: d["videos"][1].update(id=True), r"videos\[1\]: field 'id'"),
        (lambda d: d["videos"][1].update(width="wide"), r"videos\[1\]: field 'width'"),
        (lambda d: d["videos"][1].update(frame_rate="fast"), r"videos\[1\]: field 'frame_rate': expected a number"),
        (lambda d: d["videos"][1].update(name=4), r"videos\[1\]: field 'name': expected a string"),
        (lambda d: d["videos"][1].update(neg_category_ids=3), r"videos\[1\]: field 'neg_category_ids'"),
        (lambda d: d["annotations"][3].update(track_id=1.5), r"annotations\[3\]: field 'track_id': .*1\.5"),
        (lambda d: d["annotations"][3].update(track_id=[1]), r"annotations\[3\]: field 'track_id'"),
        (lambda d: d["annotations"][3].pop("category_id"), r"annotations\[3\]: dict missing 'category_id'"),
        (lambda d: d["annotations"][3].pop("image_id"), r"annotations\[3\]: dict missing 'image_id'"),
    ],
)
def test_a_bad_value_is_named_the_same_from_a_dict_and_a_file(change, error, tmp_path):
    spec = broken(change)
    with pytest.raises(ValueError, match=error):
        Dataset.from_dict(spec)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        Dataset.load(path)
    # pycocotools' data model knows no videos, so nothing here is its business.
    if "category_id" not in error and "image_id" not in error:
        COCO(spec)
        COCO(str(path))


def test_coco_reads_no_videos(tmp_path):
    for videos in ([{"id": 1}], "none", 3, None):
        spec = {**data(), "videos": videos}
        path = tmp_path / "coco.json"
        path.write_text(json.dumps(spec))
        for coco in (COCO(spec), COCO(str(path))):
            assert coco.anns[1]["track_id"] == 1 and coco.imgs[1]["frame_index"] == 3
    with pytest.raises(ValueError, match="'videos' must be a list of dicts"):
        Dataset.from_dict({**data(), "videos": 3})


def test_labels_are_optional_for_tracks(tmp_path):
    spec = data()
    for ann in spec["annotations"]:
        del ann["category_id"]
        ann.setdefault("track_id", 9)
    path = tmp_path / "unlabeled.json"
    path.write_text(json.dumps(spec))
    gt = Dataset.from_dict(spec)
    assert gt == Dataset.load(path) == pickle.loads(pickle.dumps(gt))
    assert gt.annotations.labels is None and gt[0].annotations.labels is None
    assert gt.to_dict() == spec and "category_id" not in gt.annotations.to_records()[0]
    with pytest.raises(ValueError, match="no labels to filter by"):
        gt.filter(labels=1)
    with pytest.raises(ValueError, match="no labels to filter by"):
        gt.annotations.filter(labels=1)
    assert not gt.healthcheck()["errors"]
    pred = Predictions.from_records([{**a, "score": 0.5} for a in gt.annotations.to_records()])
    assert pred.labels is None
    ev = detection.DetectionEval("box")
    labeled = Dataset.from_dict(data())
    with pytest.raises(ValueError, match="the ground truth has no labels"):
        ev.update(gt, predictions(NUMBERS))
    with pytest.raises(ValueError, match="the predictions have no labels"):
        ev.update(labeled, pred)
    with pytest.raises(ValueError, match=r"gt\[0\] has no labels"):
        ev.update([gt[0]], [pred.filter(image_ids=1)])
    with pytest.raises(ValueError, match=r"pred\[0\] has no labels"):
        ev.update([labeled[0]], [pred.filter(image_ids=1)])


@pytest.mark.parametrize("cls", [Annotations, Predictions])
def test_objects_without_labels(cls):
    boxes = [[0, 0, 1, 1], [1, 1, 2, 2]]
    rows = cls(xyxy=boxes, track_ids=[4, 4], image_ids=[1, 2])
    assert rows.labels is None and len(rows) == 2 and rows.track_ids.tolist() == [4, 4]
    assert rows != cls(xyxy=boxes, track_ids=[4, 4], image_ids=[1, 2], labels=[0, 0])
    assert pickle.loads(pickle.dumps(rows)) == rows and rows[1:].labels is None
    assert rows.filter(track_ids=4) == rows and len(rows.filter(track_ids=[5])) == 0
    assert all("category_id" not in record for record in rows.to_records())
    empty = cls(xyxy=np.zeros((0, 4)))
    assert len(empty) == 0 and empty.labels is None and pickle.loads(pickle.dumps(empty)) == empty
    with pytest.raises(TypeError, match=rf"{cls.__name__}\(\) needs labels= or another column"):
        cls()
    with pytest.raises(ValueError, match="track_ids has 1 entries and boxes has 2"):
        cls(xyxy=boxes, track_ids=[4])
    with pytest.raises(ValueError, match="these objects have none"):
        cls(xyxy=boxes).filter(track_ids=1)
    with pytest.raises(ValueError, match=r"track_ids\[1\]"):
        cls(xyxy=boxes, track_ids=[1, -1])
    mapped = cls(labels=[1, 2], track_ids=["b", "a"])
    assert mapped.track_ids.tolist() == ["b", "a"] and mapped.labels.tolist() == [1, 2], "each column has its kind"
    if cls is Predictions:
        with pytest.raises(ValueError, match="no labels"):
            rows.map_labels({1: 2})
        with pytest.raises(ValueError, match="labels"):
            Predictions.concat([rows, cls(xyxy=boxes, track_ids=[4, 4], image_ids=[1, 2], labels=[0, 0])])


def test_visibility_and_ignore_are_ground_truth_columns():
    rows = Annotations(labels=[1, 2], visibility=[0.25, 1], ignore=[1, 0])
    assert rows.visibility.tolist() == [0.25, 1.0] and rows.ignore.tolist() == [True, False]
    assert rows.ignore.dtype == np.bool_ and pickle.loads(pickle.dumps(rows)) == rows
    assert rows.filter(~rows.ignore).labels.tolist() == [2]
    assert Annotations(labels=[1]).visibility is None and Annotations(labels=[1]).ignore is None
    spec = data()
    spec["annotations"][1].update(visibility=0.5, ignore=1)
    gt = Dataset.from_dict(spec)
    assert np.isnan(gt.annotations.visibility[0]) and gt.annotations.visibility[1] == 0.5
    assert gt.annotations.ignore.tolist() == [False, True, False, False, False, False, False]
    assert gt.to_dict() == spec
    with pytest.raises(ValueError, match="0/1 flag"):
        Annotations(labels=[1], ignore=[0.5])
    for column in ("visibility", "ignore"):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{column}'"):
            Predictions(labels=[1], **{column: [1]})
    # Another format's `visibility` or `ignore` is a key like any other.
    spec["annotations"][1].update(visibility=[1, 2], ignore="no")
    gt = Dataset.from_dict(spec)
    assert gt.annotations.visibility is None and gt.annotations.ignore is None and gt.to_dict() == spec


def predictions(ids, **given):
    """One prediction per annotation of `data()`, named by its place in the video."""
    v, c, t = ids["v"], ids["c"], ids["t"]
    rows = {
        "xywh": [[10.0 * n, 5.0, 20.0, 10.0] for n in range(1, 8)],
        "labels": [c(n) for n in (1, 2, 1, 2, 2, 1, 1)],
        "scores": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
        "track_ids": [t(n) for n in (5, 6, 5, 7, 6, 5, 8)],
        "sequence_ids": [v(n) for n in (7, 4, 7, 7, 4, 7, 7)],
        "frame_ids": [3, 11, 1, 1, 10, 2, 2],
    }
    rows.update(given)
    return Predictions(**{k: value for k, value in rows.items() if value is not None})


@IDS
def test_predictions_name_an_image_by_sequence_and_frame(ids, tmp_path):
    v, i = ids["v"], ids["i"]
    pred = predictions(ids)
    assert pred.image_ids is None and pred.frame_ids.tolist() == [3, 11, 1, 1, 10, 2, 2]
    assert pred.sequence_ids.tolist() == [v(n) for n in (7, 4, 7, 7, 4, 7, 7)]
    records = pred.to_records()
    assert "image_id" not in records[0] and records[0]["video_id"] == v(7) and records[0]["frame_index"] == 3
    assert Predictions.from_records(records) == pred == pickle.loads(pickle.dumps(pred))
    pred.save(tmp_path / "pred.json")
    assert Predictions.load(tmp_path / "pred.json") == pred
    assert len(pred.filter(sequence_ids=v(4))) == 2 and len(pred.filter(sequence_ids=v(9))) == 0

    # The same detections by image id, and the same numbers.
    gt = Dataset.from_dict(data(ids))
    by_image = predictions(ids, sequence_ids=None, frame_ids=None, image_ids=[i(n) for n in (1, 2, 3, 3, 4, 5, 5)])
    reports = []
    for given in (pred, by_image):
        ev = detection.DetectionEval("box")
        ev.update(gt, given)
        reports.append(ev.compute().metrics)
    assert reports[0] == reports[1] and reports[0]["AP"] == 1.0


def test_one_sequence_id_fills_the_column():
    boxes = [[0, 0, 1, 1]] * 3
    for one in ("MOT17-02", np.str_("MOT17-02")):
        pred = Predictions(xyxy=boxes, frame_ids=[1, 1, 2], sequence_ids=one)
        assert pred.sequence_ids.tolist() == ["MOT17-02"] * 3
    for one in (4, np.int64(4), np.array(4)):
        assert Predictions(xyxy=boxes, frame_ids=[1, 1, 2], sequence_ids=one).sequence_ids.tolist() == [4] * 3
    empty = Predictions(xyxy=np.zeros((0, 4)), frame_ids=[], sequence_ids="MOT17-02")
    assert len(empty) == 0 and len(empty.frame_ids) == 0
    for given in ({"sequence_ids": "a"}, {"sequence_ids": ["a"] * 3}, {"frame_ids": [1, 2, 3]}):
        with pytest.raises(ValueError, match="it takes both to name an image|has 1 entries and boxes has 3"):
            Predictions(xyxy=boxes, **given)
    with pytest.raises(ValueError, match="these have both"):
        Predictions(xyxy=boxes, frame_ids=[1, 1, 2], sequence_ids="a", image_ids=[1, 1, 2])
    with pytest.raises(ValueError, match="sequence_ids has 2 entries and boxes has 3"):
        Predictions(xyxy=boxes, frame_ids=[1, 1, 2], sequence_ids=["a", "b"])
    with pytest.raises(ValueError, match=r"frame_ids\[1\]"):
        Predictions(xyxy=boxes, frame_ids=[1, -1, 2], sequence_ids="a")
    with pytest.raises(TypeError, match="unexpected keyword argument 'frame_ids'"):
        Annotations(xyxy=boxes, frame_ids=[1, 1, 2])  # type: ignore[call-arg]


@IDS
def test_a_place_the_ground_truth_lacks_is_an_error(ids):
    v = ids["v"]
    gt = Dataset.from_dict(data(ids))
    ev = detection.DetectionEval("box")
    with pytest.raises(ValueError, match=f"the sequence {shown(v(9))}, which the ground truth does not have"):
        ev.update(gt, predictions(ids, sequence_ids=v(9)))
    with pytest.raises(ValueError, match=f"frame 12 of the sequence {shown(v(4))}"):
        ev.update(gt, predictions(ids, frame_ids=[3, 12, 1, 1, 10, 2, 2]))
    stills = data(ids)
    del stills["videos"]
    with pytest.raises(ValueError, match="the ground truth is no video dataset: give image_ids"):
        ev.update(Dataset.from_dict(stills), predictions(ids))
    other = TEXTS if ids is NUMBERS else NUMBERS
    with pytest.raises(ValueError, match="which the ground truth does not have"):
        ev.update(gt, predictions(ids, sequence_ids=[other["v"](n) for n in (7, 4, 7, 7, 4, 7, 7)]))


def test_filter_by_sequence_and_track(ids, gt):
    v, i, c, t = (ids[k] for k in "vict")
    seven = gt.filter(sequence_ids=v(7))
    assert [s.id for s in seven.sequences] == [v(7)] and image_ids(seven) == [i(1), i(3), i(5)]
    assert len(seven.annotations) == 5 and len(seven.classes) == 2
    assert seven.sequences[0] == gt.sequences[0]
    assert gt.filter(sequence_ids=[v(7), v(4)]) == gt
    assert len(gt.filter(sequence_ids=[v(9)])) == 0
    track = gt.filter(sequence_ids=v(7), track_ids=t(1))
    assert track.annotations.ids.tolist() == [ids["a"](n) for n in (1, 3, 6)]
    assert len(track) == 3, "every frame of the video stays"
    assert seven.filter(track_ids=[t(1), t(2)], labels=c(2)).annotations.ids.tolist() == [ids["a"](4)]
    for of in (gt, gt.annotations):
        with pytest.raises(ValueError, match="track_ids needs sequence_ids here"):
            of.filter(track_ids=t(1))
    rows = gt.annotations.filter(sequence_ids=v(4), track_ids=t(1))
    assert rows.ids.tolist() == [ids["a"](2), ids["a"](5)]
    assert len(gt.filter(image_ids=[i(1), i(2)], sequence_ids=v(7))) == 1
    kept = gt.filter(lambda a: a.frame_ids > 2)
    assert len(kept) == 5 and kept.annotations.frame_ids.tolist() == [3, 11, 10]


def test_a_video_without_frames_stays_where_it_is_asked_for():
    spec = data()
    spec["videos"].append({"id": 5})
    gt = Dataset.from_dict(spec)
    assert [len(s) for s in gt.sequences] == [3, 2, 0]
    assert gt.filter(sequence_ids=[7, 4, 5]) == gt
    assert [s.id for s in gt.filter(sequence_ids=5).sequences] == [5]
    assert [s.id for s in gt.filter(image_ids=[1, 2, 3, 4, 5]).sequences] == [7, 4]
    parts = gt.split(val_frac=0.34, seed=0)
    assert sorted(s.id for part in parts for s in part.sequences) == [4, 5, 7]


def test_a_slice_keeps_each_frames_place(ids, gt):
    v, i = ids["v"], ids["i"]
    part = gt[2:4]
    assert [(s.id, len(s)) for s in part.sequences] == [(v(7), 1), (v(4), 1)]
    assert [f.frame_id for f in part] == [1, 10]
    assert part.annotations.frame_ids.tolist() == [1, 1, 10]
    assert [s.id for s in gt[1:2].sequences] == [v(4)], "a video with no frame left is dropped"
    assert [s.id for s in gt.filter(image_ids=i(2)).sequences] == [v(4)]


def many(n=10, frames=3):
    images = [{"id": v * 100 + f, "video_id": v, "frame_index": f} for f in range(frames) for v in range(1, n + 1)]
    boxes = [{"id": k, "image_id": im["id"], "category_id": 1, "bbox": [0, 0, 9, 9], "area": 81.0, "iscrowd": 0,
              "track_id": 1} for k, im in enumerate(images, 1)]  # fmt: skip
    videos = [{"id": v} for v in range(1, n + 1)]
    return Dataset.from_dict(
        {"videos": videos, "images": images, "annotations": boxes, "categories": [{"id": 1, "name": "a"}]}
    )


def test_split_and_sample_keep_videos_whole():
    gt = many()
    parts = gt.split(val_frac=0.3, test_frac=0.2)
    assert [len(p.sequences) for p in parts] == [5, 3, 2]
    for part in parts:
        assert all(len(seq) == 3 for seq in part.sequences) and len(part) == 3 * len(part.sequences)
        order = [s.id for s in part.sequences]
        assert order == sorted(order), "in file order"
    together = sorted(s.id for p in parts for s in p.sequences)
    assert together == list(range(1, 11))
    assert gt.split(seed=1) == gt.split(seed=1) != gt.split(seed=2)
    assert len(gt.sample(n=4).sequences) == 4 and len(gt.sample(n=4)) == 12
    assert len(gt.sample(frac=0.5).sequences) == 5 and gt.sample(n=99) == gt


def test_concat_joins_videos():
    first, second = data(), data()
    for spec, shift in ((second, 100),):
        for video in spec["videos"]:
            video["id"] += shift
        for image in spec["images"]:
            image["id"] += shift
            image["video_id"] += shift
        for ann in spec["annotations"]:
            ann["image_id"] += shift
    a, b = Dataset.from_dict(first), Dataset.from_dict(second)
    both = Dataset.concat([a, b])
    assert [s.id for s in both.sequences] == [7, 4, 107, 104]
    assert [len(s) for s in both.sequences] == [3, 2, 3, 2] and both.sequences[0] == a.sequences[0]
    assert both.annotations.sequence_ids.tolist() == [7, 4, 7, 7, 4, 7, 7, 107, 104, 107, 107, 104, 107, 107]
    second["videos"][0]["id"] = 7
    for image in second["images"]:
        image["video_id"] = 7 if image["video_id"] == 107 else image["video_id"]
    with pytest.raises(ValueError, match="7"):
        Dataset.concat([a, Dataset.from_dict(second)])
    stills = data()
    del stills["videos"]
    stills["images"] = [{**im, "id": im["id"] + 50} for im in stills["images"]]
    stills["annotations"] = []
    with pytest.raises(ValueError, match="dataset 0 is a video dataset and dataset 1 is not"):
        Dataset.concat([a, Dataset.from_dict(stills)])


def test_concat_of_objects_without_labels():
    def part(n, **label):
        box = {"id": n, "image_id": n, "bbox": [0, 0, 9, 9], "area": 81.0, "iscrowd": 0, "track_id": 1, **label}
        images = [{"id": n, "video_id": n, "frame_index": 0}]
        return Dataset.from_dict({"videos": [{"id": n}], "images": images, "annotations": [box], "categories": []})

    both = Dataset.concat([part(1), part(2)])
    assert both.annotations.labels is None and both.annotations.sequence_ids.tolist() == [1, 2]
    with pytest.raises(ValueError, match="the objects of dataset 1 have labels and those of dataset 0 do not"):
        Dataset.concat([part(1), part(2, category_id=1)])


def lvis_lists(of):
    return [(each.absent_labels, each.partial_labels) for each in of]


def test_labels_move_in_the_lists_of_a_video_and_an_image(ids, gt):
    c = ids["c"]
    moved = gt.map_labels({c(1): c(5), c(2): None})
    assert moved.sequences[0].partial_labels == [c(5)] and moved.sequences[0].absent_labels == []
    # A second dataset that numbers the classes the other way round.
    spec = {
        "images": [{"id": 1, "neg_category_ids": [1], "not_exhaustive_category_ids": [2]}],
        "annotations": [],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }
    other = {
        "images": [{"id": 2, "neg_category_ids": [1], "not_exhaustive_category_ids": [2]}],
        "annotations": [],
        "categories": [{"id": 1, "name": "b"}, {"id": 2, "name": "a"}],
    }
    joined = Dataset.concat([Dataset.from_dict(spec), Dataset.from_dict(other)])
    assert lvis_lists(joined) == [([1], [2]), ([2], [1])], "absent b, partly marked a"
    for n, given in enumerate((spec, other), 1):
        given["videos"] = [{"id": n, "neg_category_ids": [1], "not_exhaustive_category_ids": [2]}]
        given["images"][0]["video_id"] = n
    joined = Dataset.concat([Dataset.from_dict(spec), Dataset.from_dict(other)])
    assert lvis_lists(joined.sequences) == lvis_lists(joined) == [([1], [2]), ([2], [1])]
    merged = COCO.merge([COCO(spec), COCO({**other, "images": [{**other["images"][0], "id": 1}]})])
    assert [im["neg_category_ids"] for im in merged.dataset["images"]] == [[1], [2]]


def test_stats_and_healthcheck(ids, gt):
    stats = gt.stats()
    assert (stats["sequence_count"], stats["track_count"]) == (2, 3)
    assert stats["frames_per_sequence"] == {"min": 2.0, "max": 3.0, "mean": 2.5, "median": 2.5}
    assert stats["track_length"] == {"min": 1.0, "max": 3.0, "mean": 2.0, "median": 2.0}
    assert not gt.healthcheck()["errors"]
    spec = data(ids)
    spec["annotations"][3]["track_id"] = ids["t"](1)
    spec["images"][4]["frame_index"] = 1
    found = {f["code"]: f["affected_ids"] for f in Dataset.from_dict(spec).healthcheck()["errors"]}
    assert set(found) == {"duplicate_track_id", "duplicate_frame_id"}
    assert ids["a"](4) in found["duplicate_track_id"] and ids["i"](5) in found["duplicate_frame_id"]


# --- MOTChallenge folders ----------------------------------------------------------

INFO = (
    "[Sequence]\nname={name}\nimDir=img1\nframeRate=25\nseqLength={frames}\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n"
)


def write_gt(root, name, rows, frames=3, info=INFO):
    (root / name / "gt").mkdir(parents=True)
    (root / name / "gt" / "gt.txt").write_text("".join(row + "\n" for row in rows))
    (root / name / "seqinfo.ini").write_text(info.format(name=name, frames=frames))


@pytest.fixture
def mot(tmp_path):
    """Two sequences of a benchmark, and a tracker's results for them."""
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    write_gt(gt, "MOT17-04", ["2,5,10,20,30,40,1,1,0.25", "1,5,11,20,30,40,0,8,1"])
    write_gt(gt, "MOT17-02", ["3,1,1.5,2,3,4,1,1,1"], frames=4)
    (gt / ".cache").mkdir()
    (gt / "readme.txt").write_text("no folder")
    pred.mkdir()
    (pred / "MOT17-04.txt").write_text("2,9,10,20,30,40,0.5,-1,-1,-1\n1,9,10,20,30,40,0.25,-1,-1,-1\n")
    (pred / "MOT17-02.txt").write_text("")
    for other in (".MOT17-02.txt.swp", ".MOT17-03.txt", "notes.md"):
        (pred / other).write_text("x")
    return gt, pred


def test_a_mot_ground_truth(mot):
    gt = Dataset.from_mot(mot[0])
    assert [seq.id for seq in gt.sequences] == ["MOT17-02", "MOT17-04"], "in name order"
    assert [len(seq) for seq in gt.sequences] == [4, 3], "every frame, those without objects too"
    two, four = gt.sequences
    assert (four.name, four.width, four.height, four.frame_rate) == ("MOT17-04", 1920, 1080, 25.0)
    assert [image.id for image in gt] == list(range(1, 8)), "numbered over all the videos"
    assert [image.frame_id for image in four] == [1, 2, 3] == [image.frame_id for image in two][:3]
    assert four[1].file_name == "MOT17-04/img1/000002.jpg" and (four[1].width, four[1].height) == (1920, 1080)
    a = four.annotations
    assert a.xywh.tolist() == [[10, 20, 30, 40], [11, 20, 30, 40]], "in file order"
    assert a.frame_ids.tolist() == [2, 1] and a.track_ids.tolist() == [5, 5]
    assert a.labels.tolist() == [1, 8] and a.ignore.tolist() == [False, True] and a.visibility.tolist() == [0.25, 1]
    assert (gt.classes[1].name, gt.classes[8].name, len(gt.classes)) == ("pedestrian", "distractor", 13)
    assert gt.annotations.ids.tolist() == [1, 2, 3]
    again = Dataset.from_dict(gt.to_dict())
    assert again.to_dict() == gt.to_dict() and again == gt, "it can be saved as a COCO file"


def test_a_mot_result(mot):
    pred = Predictions.from_mot(str(mot[1]))
    assert pred.sequence_ids.tolist() == ["MOT17-04"] * 2 and pred.frame_ids.tolist() == [2, 1]
    assert pred.track_ids.tolist() == [9, 9] and pred.scores.tolist() == [0.5, 0.25]
    assert pred.labels is None and pred.image_ids is None
    assert Dataset.from_mot(mot[0]).get(sequence_id="MOT17-04")[1].annotations.track_ids.tolist() == [5]


def labels_of(tmp_path, *files):
    """The labels ``from_mot`` reads of each side, from files of these rows."""
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    pred.mkdir()
    for n, rows in enumerate(files):
        write_gt(gt, f"s{n}", rows)
        (pred / f"s{n}.txt").write_text("\n".join(rows))
    found = []
    for read in (lambda: Dataset.from_mot(gt).annotations, lambda: Predictions.from_mot(pred)):
        try:
            labels = read().labels
            found.append(None if labels is None else labels.tolist())
        except ValueError as e:
            found.append(str(e))
    return found


def test_which_column_of_a_mot_file_is_a_class(tmp_path):
    row = "1,{},1,2,3,4,1"
    cases = {
        "no column": ([[row.format(1)]], None, None),
        "seven of nine": ([[row.format(1) + ",7,1"]], [7], [7]),
        "eight columns": ([[row.format(1) + ",3"]], [3], [3]),
        "-1 in all": ([[row.format(1) + ",-1,-1,-1"]], None, None),
        "MOT15's place in the world": ([[row.format(1) + ",3.5,0.25,0", row.format(2) + ",3,1,0"]], None, None),
        "ten columns with a class": ([[row.format(1) + ",2,-1,-1"]], [2], [2]),
        "one row of a file": ([[row.format(1) + ",2,1", row.format(2) + ",-1,1"]], [2, 0], [2, 1]),
        "a fraction is cut off": ([[row.format(1) + ",2.9,1"]], [2], [2]),
        "a file without rows": ([[row.format(1) + ",2,1"], []], [2], [2]),
        "one of two files": (
            [[row.format(1) + ",2,1"], [row.format(1) + ",-1,-1,-1"]],
            "sequence s0 has classes and sequence s1 has none",
            [2, 1],
        ),
    }
    for n, (name, (files, truth, found)) in enumerate(cases.items()):
        (tmp_path / str(n)).mkdir()
        got = labels_of(tmp_path / str(n), *files)
        if isinstance(truth, str):
            assert got[0].startswith(truth), name
            got[0] = truth
        assert got == [truth, found], name


def test_which_column_of_a_mot_file_is_visibility(tmp_path):
    """The ninth of nine. In MOT15's ten columns it is a place in the world."""
    row = "1,1,1,2,3,4,1"
    for n, (more, visibility) in enumerate(((",1", None), (",1,0.25", [0.25]), (",-1,-1,-1", None))):
        write_gt(tmp_path / str(n), "s", [row + more])
        a = Dataset.from_mot(tmp_path / str(n)).annotations
        assert (None if a.visibility is None else a.visibility.tolist()) == visibility, more


def test_scores_are_in_every_mot_file_or_in_none(tmp_path):
    (tmp_path / "a.txt").write_text("1,1,1,2,3,4")
    assert Predictions.from_mot(tmp_path).scores is None
    (tmp_path / "b.txt").write_text("")
    assert Predictions.from_mot(tmp_path).scores is None, "a file without rows says nothing"
    (tmp_path / "b.txt").write_text("1,1,1,2,3,4,0.5")
    with pytest.raises(ValueError, match="sequence b has scores and sequence a has none"):
        Predictions.from_mot(tmp_path)


def test_a_mot_folder_with_a_piece_missing(tmp_path, mot):
    gt, pred = mot
    nowhere = tmp_path / "nowhere"
    for call, named in [(lambda: Dataset.from_mot(nowhere), nowhere), (lambda: Predictions.from_mot(nowhere), nowhere)]:
        with pytest.raises(FileNotFoundError, match=re.escape(str(named))):
            call()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no sequence folders in"):
        Dataset.from_mot(tmp_path / "empty")
    with pytest.raises(ValueError, match="no .txt files in .*one file per sequence"):
        Predictions.from_mot(tmp_path / "empty")
    info = gt / "MOT17-04" / "seqinfo.ini"
    text = info.read_text()
    for broken, message in [
        (text.replace("seqLength=3\n", ""), "seqLength"),
        (text.replace("imWidth=1920", "imWidth=wide"), "imWidth"),
        (text.replace("frameRate=25", "frameRate=fast"), "frameRate"),
    ]:
        info.write_text(broken)
        with pytest.raises(ValueError, match=message):
            Dataset.from_mot(gt)
    info.write_text("[Sequence]\nseqLength=3\n")
    bare = Dataset.from_mot(gt).get(sequence_id="MOT17-04")
    assert (bare.name, bare.width, bare.frame_rate, bare[0].file_name) == ("MOT17-04", None, None, None)
    for path in (info, gt / "MOT17-02" / "gt" / "gt.txt"):
        path.unlink()
        with pytest.raises(FileNotFoundError, match=re.escape(str(path))):
            Dataset.from_mot(gt)
