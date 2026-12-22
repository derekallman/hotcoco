"""Ids that are strings, everywhere the native API takes or gives an id.

The rule: pass an ``int`` or a ``str`` as an id, and get back what you passed. A run
under string ids is the run under numbers, so each case here is made with number ids,
renamed, and held to the numbers' answers: the metrics, every analysis, every record.
``tests/test_parity.py`` and ``tests/test_native_detection.py`` hold those to the
references.
"""

from __future__ import annotations

import copy
import json
import pickle
import random
import re

import hotcoco
import numpy as np
import pytest
from hotcoco import Annotations, Classes, Dataset, Predictions, detection, panoptic

N_IMAGES, N_CLASSES = 14, 6

# Sorted, so that the images' order is the numbers' order, which decides between equal
# scores. The numbers hotcoco keeps for them are in no such order.
_WORDS = random.Random(5).sample([a + b for a in "bdkmprt" for b in "aeiou"], N_IMAGES + N_CLASSES)
IMAGE = dict(enumerate(sorted(f"{w}/été 0{i % 7}.jpg" for i, w in enumerate(_WORDS[:N_IMAGES])), 1))
LABEL = dict(enumerate(sorted(f"/m/{w}" for w in _WORDS[N_IMAGES:]), 1))
ANN = {i: f"ann-{i:05d}" for i in range(1, 400)}
BACK = {text: i for ids in (IMAGE, LABEL, ANN) for i, text in ids.items()}

HASHED = re.compile(r"\d{19,20}")  # hotcoco's own number for a string, which nobody should meet


def case(seed):
    """Ground truth and detections with everything a run reads: boxes, polygons, and
    poses, crowds, ties, LVIS lists, and classes under classes. The last image is empty."""
    rng = random.Random(seed)
    images = [
        {
            "id": i,
            "width": 200,
            "height": 160,
            "neg_category_ids": [6] if i % 3 == 0 else [],
            "not_exhaustive_category_ids": [2] if i % 4 == 0 else [],
        }
        for i in IMAGE
    ]
    above = {1: "c5", 2: "c5", 5: "c6", 4: "group"}
    categories = [
        {"id": c, "name": f"c{c}", "frequency": "rcf"[c % 3], "supercategory": above.get(c, "")} for c in LABEL
    ]

    def shape(x, y, w, h):
        points = [[x + rng.random() * w, y + rng.random() * h, 2] for _ in range(17)]
        return {
            "bbox": [x, y, w, h],
            "area": float(w * h),
            "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]],
            "keypoints": [v for point in points for v in point],
        }

    annotations, dets = [], []
    for image in list(IMAGE)[:-1]:
        for _ in range(rng.randrange(1, 7)):
            x, y, w, h = rng.randrange(0, 90), rng.randrange(0, 70), rng.randrange(8, 100), rng.randrange(8, 80)
            truth = {"image_id": image, "category_id": rng.randint(1, 4), **shape(x, y, w, h)}
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    **truth,
                    "num_keypoints": 17,
                    "iscrowd": int(rng.random() < 0.08),
                    "is_group_of": rng.random() < 0.2,
                }
            )
            for _ in range(rng.randrange(0, 4)):
                moved = {k: v for k, v in shape(x + rng.randrange(0, 9), y, w, h).items() if k != "area"}
                poses = [v + rng.gauss(0, 3) * (i % 3 != 2) for i, v in enumerate(truth["keypoints"])]
                label = truth["category_id"] if rng.random() < 0.8 else rng.randint(1, 6)
                score = rng.randrange(1, 8) / 8
                dets.append({"image_id": image, "category_id": label, **moved, "keypoints": poses, "score": score})
    return {"images": images, "annotations": annotations, "categories": categories}, dets


def renamed(value, key=None):
    """``value``, a dataset or records, with every id a string."""
    if isinstance(value, dict):
        return {k: renamed(v, k) for k, v in value.items()}
    names = {"image_id": IMAGE, "category_id": LABEL}
    if key == "images":
        return [renamed({**image, "id": IMAGE[image["id"]]}) for image in value]
    if key == "annotations":
        return [renamed({**ann, "id": ANN[ann["id"]]}) for ann in value]
    if key == "categories":
        return [{**category, "id": LABEL[category["id"]]} for category in value]
    if key in ("neg_category_ids", "not_exhaustive_category_ids"):
        return [LABEL[i] for i in value]
    if key is None:
        return [renamed(record) for record in value]
    return names[key][value] if key in names else value


def numbered(value):
    """``value`` with every id of a case a number again, in keys and lists too."""
    if isinstance(value, dict):
        return {numbered(k): numbered(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [numbered(v) for v in value]
    return BACK.get(value, value) if isinstance(value, str) else value


def corners(records):
    boxes = [[x, y, x + w, y + h] for x, y, w, h in (r["bbox"] for r in records)]
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def columns(records, geometry, *, truth):
    """Records as the keyword arguments of the two types."""
    given = {
        "labels": [r["category_id"] for r in records],
        "image_ids": [r["image_id"] for r in records],
        "xyxy": corners(records),
    }
    if geometry == "mask":
        rings = [r["segmentation"] for r in records]
        given["masks"] = hotcoco.Masks.from_polygons(rings, height=160, width=200)
    if geometry == "keypoints":
        given["keypoints"] = np.array([r["keypoints"] for r in records]).reshape(-1, 17, 3)
    if truth:
        given["crowd"] = [bool(r["iscrowd"]) for r in records]
        given["group_of"] = [r["is_group_of"] for r in records]
        given["area"] = [r["area"] for r in records]
    else:
        given["scores"] = [r["score"] for r in records]
    return given


def as_dict(kwargs, image):
    """The columns of one image as the dict a data loader or a model gives."""
    names = {"xyxy": "boxes", "crowd": "iscrowd"}
    item = {names.get(k, k): v for k, v in kwargs.items() if k != "image_ids"}
    if "masks" in item:
        masks = item["masks"]
        item["masks"] = masks.to_arrays() if len(masks) else np.zeros((0, 160, 200), dtype=bool)
    if "iscrowd" in item:  # The ground truth: the image's own facts.
        item["image_id"] = image["id"]
        item["absent_labels"] = image["neg_category_ids"]
        item["partial_labels"] = image["not_exhaustive_category_ids"]
    return item


FORMS = ["records", "columns", "images", "types", "dicts", "pickled", "merged"]


def run(gt, dets, geometry="box", protocol="coco", form="records", **kwargs):
    """An evaluator fed ``gt`` and ``dets`` in ``form``."""
    data = Dataset.from_dict(gt)
    # The class list as a dataset's, which knows all its strings, and as records, which
    # leave the evaluator to learn them from what it is fed.
    classes = data.classes if form in ("columns", "images") else gt["categories"]

    def fresh():
        return detection.DetectionEval(geometry, protocol=protocol, classes=classes, **kwargs)

    def of(records, image):
        return [r for r in records if r["image_id"] == image["id"]]

    ev = fresh()
    if form == "records":
        ev = detection.DetectionEval(geometry, protocol=protocol, **kwargs)
        ev.update(data, Predictions.from_records(dets))
    elif form == "columns":
        ev.update(data, Predictions(**columns(dets, geometry, truth=False)))
    elif form in ("pickled", "merged"):
        for start in range(0, len(data), 5):
            part = data[start : start + 5]
            shard = fresh() if form == "merged" else ev
            shard.update(part, Predictions.from_records(dets).filter(image_ids=[image.id for image in part]))
            shard = pickle.loads(pickle.dumps(shard))
            if form == "merged":
                ev.merge(shard)
            else:
                ev = shard
    else:
        items = []
        for at, image in enumerate(gt["images"]):
            truth = columns(of(gt["annotations"], image), geometry, truth=True)
            output = columns(of(dets, image), geometry, truth=False)
            if form == "images":
                items.append((data[at], Predictions(**output)))
            elif form == "types":
                if not truth["labels"] and not output["labels"]:
                    continue  # An item without a row names no image, and is left out.
                items.append((Annotations(**truth), Predictions(**output)))
            else:
                items.append((as_dict(truth, image), as_dict(output, image)))
        for start in range(0, len(items), 4):
            ev.update(*(list(side) for side in zip(*items[start : start + 4])))
    return ev


def analyses(ev):
    return {
        "f_scores": ev.f_scores(),
        "calibration": ev.calibration(),
        "confusion": numbered(ev.confusion_matrix()),
        "tide": ev.tide_errors(),
        "diagnostics": numbered(ev.image_diagnostics()),
    }


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "geometry, protocol",
    [("box", "coco"), ("mask", "coco"), ("keypoints", "coco"), ("box", "lvis"), ("box", "openimages")],
)
@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
def test_a_run_under_string_ids_is_the_run_under_numbers(geometry, protocol, form):
    if (protocol, form) == ("lvis", "types"):
        pytest.skip("an Annotations has no place for the two lists the LVIS protocol reads")
    gt, dets = case(1)
    want = run(gt, dets, geometry, protocol, form, keep_inputs=True)
    got = run(renamed(gt), renamed(dets), geometry, protocol, form, keep_inputs=True)
    report = got.compute()
    assert report.to_dict() == want.compute().to_dict()
    assert 0 < report.metrics["AP"] < 1
    assert analyses(got) == analyses(want)
    found = got.image_diagnostics()
    ids = {*got.confusion_matrix()["cat_ids"], *found["img_summary"]}
    if form in ("records", "columns", "pickled", "merged"):  # Fed by the image, a row number.
        ids |= {*found["gt_status"], *found["gt_match"], *found["dt_match"].values()}
    # What Open Images adds has numbers: a supercategory that is no class, counted down from
    # the largest, and a box's copies for the classes above its own, after the boxes given.
    added = {2**64 - 2, *range(len(ANN) + 1)} - {ann["id"] for ann in gt["annotations"]}
    assert {type(i) for i in (ids - added if protocol == "openimages" else ids)} == {str}
    assert found["gt_match"] and found["label_errors"]

    slices = {"some": [1, 5, 9], "rest": [2, 3, 4]}
    by_text = got.slice_by({name: [IMAGE[i] for i in ids] for name, ids in slices.items()})
    by_number = want.slice_by(slices)
    assert {k: v.to_dict() for k, v in by_text.items()} == {k: v.to_dict() for k, v in by_number.items()}


@pytest.mark.parametrize("seed", range(4))
def test_images_are_taken_in_the_order_of_their_strings(seed):
    """As pycocotools takes them in the order of their numbers, whatever the file's.
    Equal scores on two images are ranked by it, so the numbers move with it."""
    gt, dets = case(seed)
    want = run(gt, dets).compute().to_dict()
    text, text_dets = renamed(gt), renamed(dets)
    random.Random(seed).shuffle(text["images"])
    assert run(text, text_dets).compute().to_dict() == want
    assert run(text, text_dets, form="dicts").compute().to_dict() == want

    # The order does decide: renamed so that the images are in another one, AP moves.
    turned = {IMAGE[i]: IMAGE[N_IMAGES + 1 - i] for i in IMAGE}
    for record in [*text["annotations"], *text_dets]:
        record["image_id"] = turned[record["image_id"]]
    for image in text["images"]:
        image["id"] = turned[image["id"]]
    assert run(text, text_dets).compute().metrics != want["metrics"]


def test_compare_gives_the_labels_it_was_given():
    gt, dets = case(2)
    worse = [{**d, "score": 1 - d["score"]} for d in dets]
    want = detection.compare(run(gt, dets), run(gt, worse), n_bootstrap=20)
    got = detection.compare(run(renamed(gt), renamed(dets)), run(renamed(gt), renamed(worse)), n_bootstrap=20)
    assert {row["cat_id"] for row in got["per_category"]} <= set(LABEL.values())
    assert numbered(got) == want
    # No class is better or worse than itself: the rows are in the order of the labels.
    same = detection.compare(run(renamed(gt), renamed(dets)), run(renamed(gt), renamed(dets)))
    rows = [row["cat_id"] for row in same["per_category"]]
    assert rows == sorted(rows) and len(rows) > 2


# --- What was passed comes back -------------------------------------------------------


def test_a_dataset_gives_back_the_strings_it_was_given(tmp_path):
    gt, _ = case(3)
    gt = renamed(gt)
    path, copied = tmp_path / "gt.json", tmp_path / "copy.json"
    path.write_text(json.dumps(gt))
    for data in (Dataset.from_dict(gt), Dataset.load(path), pickle.loads(pickle.dumps(Dataset.load(path)))):
        assert data.to_dict() == gt
        data.save(copied)
        assert json.loads(copied.read_text()) == gt
        assert [image.id for image in data] == [image["id"] for image in gt["images"]]
        assert data.annotations.image_ids.tolist() == [a["image_id"] for a in gt["annotations"]]
        assert data.annotations.labels.tolist() == [a["category_id"] for a in gt["annotations"]]
        assert data.annotations.ids.tolist() == [a["id"] for a in gt["annotations"]]
        assert data[2].absent_labels == [LABEL[6]] and data[3].partial_labels == [LABEL[2]]
        assert data == Dataset.from_dict(gt)
        assert data != Dataset.from_dict({**gt, "images": [{**i, "id": i["id"] + "x"} for i in gt["images"]]})

    # One image, one class, and rows keep them on their own.
    image = pickle.loads(pickle.dumps(data[0]))
    assert image.id == IMAGE[1] and image == data[0] and repr(image).startswith(f'Image(id="{IMAGE[1]}"')
    assert image.annotations.labels.tolist() == data[0].annotations.labels.tolist()
    rows = pickle.loads(pickle.dumps(data.annotations[3:5]))
    assert rows.to_records() == data.annotations.to_records()[3:5] == gt["annotations"][3:5]


def test_predictions_give_back_the_strings_they_were_given(tmp_path):
    _, dets = case(3)
    dets = renamed(dets)
    path, copied = tmp_path / "dt.json", tmp_path / "copy.json"
    path.write_text(json.dumps(dets))
    for pred in (Predictions.from_records(dets), Predictions.load(path)):
        for pred in (pred, pickle.loads(pickle.dumps(pred))):
            assert pred.to_records() == dets
            pred.save(copied)
            assert json.loads(copied.read_text()) == dets
            assert pred.image_ids.tolist() == [d["image_id"] for d in dets]
    top = pred.top_k(1)
    assert sorted(top.image_ids) == sorted({d["image_id"] for d in dets})
    assert Predictions.concat([pred[:5], pred[5:]]) == pred


def spelled(texts):
    """A column of strings in every form one arrives in."""
    forms = {
        "list": texts,
        "tuple": tuple(texts),
        "numpy str": np.array(texts),
        "reversed view": np.array(texts[::-1])[::-1],
        "object": np.array(texts, dtype=object),
        "list of numpy str": list(np.array(texts)),
    }
    if hasattr(np.dtypes, "StringDType"):
        forms["StringDType"] = np.array(texts, dtype=np.dtypes.StringDType())
    return forms


@pytest.mark.parametrize("form", spelled(["a", "b"]))
@pytest.mark.parametrize("cls", [Annotations, Predictions])
def test_a_column_of_strings(cls, form):
    texts = ["cat", "dog", "cat", "naïve 猫", ""]
    images = ["b", "b", "a", "a", "10"]
    rows = cls(labels=spelled(texts)[form], image_ids=spelled(images)[form], area=[1, 2, 3, 4, 5])
    for column, given in ((rows.labels, texts), (rows.image_ids, images)):
        assert column.dtype == object and column.tolist() == given
        assert {type(v) for v in column} == {str}
    assert rows == cls(labels=texts, image_ids=images, area=[1, 2, 3, 4, 5])
    assert rows != cls(labels=images, image_ids=texts, area=[1, 2, 3, 4, 5])
    assert (rows.labels == "cat").tolist() == [True, False, True, False, False]
    assert rows.filter(labels="cat").area.tolist() == [1, 3]
    assert rows.filter(rows.image_ids == "a", labels=["cat", "dog"]).area.tolist() == [3]
    assert rows.filter(image_ids=np.array(["10"])).labels.tolist() == [""]
    assert rows.filter(labels={"dog"}).labels.tolist() == ["dog"]
    # One kind of id each: numbers beside strings stay an int64 array.
    mixed = cls(labels=texts, image_ids=[1, 2, 3, 4, 5])
    assert mixed.image_ids.dtype == np.int64 and mixed.labels.dtype == object
    assert cls(labels=np.array([], dtype=str)).labels.dtype == np.int64


@pytest.mark.parametrize("dtype", [str, object])
@pytest.mark.parametrize("wrap", [lambda a: a, np.squeeze, lambda a: a.item(), lambda a: a[0], lambda a: a.tolist()])
def test_one_string_id_in_every_form(wrap, dtype):
    """As a data loader gives an image's id: a string, or an array of one."""
    given = wrap(np.array(["a"], dtype=dtype))
    box = {"boxes": [[0, 0, 9, 9]], "labels": ["cat"]}
    ev = detection.DetectionEval("box", keep_inputs=True)
    ev.update([{**box, "image_id": given}], [{**box, "scores": [0.5], "image_id": "a"}])
    assert list(ev.image_diagnostics()["img_summary"]) == ["a"]
    data = Dataset.from_dict({"images": [{"id": "a"}, {"id": "b"}]})
    assert [image.id for image in data.filter(image_ids=given)] == ["a"]
    if not isinstance(given, list) and np.ndim(given) == 0:
        assert data.get(image_id=given).id == "a"


def test_classes_are_looked_up_by_the_label_they_were_given():
    gt, _ = case(4)
    classes = Dataset.from_dict(renamed(gt)).classes
    names = list(LABEL.values())
    assert list(classes) == list(classes.keys()) == names == [c.label for c in classes.values()]
    assert [(label, c.name) for label, c in classes.items()] == [(LABEL[i], f"c{i}") for i in LABEL]
    first = classes[names[0]]
    assert (first.label, first.name) == (names[0], "c1") and repr(first) == f'Class("{names[0]}", "c1")'
    assert pickle.loads(pickle.dumps(first)).label == names[0]
    assert pickle.loads(pickle.dumps(classes)) == classes and list(pickle.loads(pickle.dumps(classes))) == names
    assert names[0] in classes and "cat" not in classes and 1 not in classes
    assert list(classes.filter(labels=names[1:3])) == names[1:3]
    assert list(classes.filter(lambda c: c.label == names[2])) == [names[2]]
    assert classes.with_synsets({names[0]: "cat.n.01"})[names[0]].synset == "cat.n.01"
    assert first.parents == ["c5"] and first.ancestors == ["c5", "c6"]
    # A class with no name of its own goes by its label.
    unnamed = Dataset.from_dict({"categories": [{"id": "dog"}, {"id": "cat"}]})
    assert [c.name for c in unnamed.classes.values()] == ["dog", "cat"]
    assert unnamed.to_dict()["categories"] == [{"id": "dog"}, {"id": "cat"}]


def test_a_dataset_is_cut_joined_and_checked_under_string_ids():
    gt, dets = case(5)
    data, plain = Dataset.from_dict(renamed(gt)), Dataset.from_dict(gt)
    pred, plain_pred = Predictions.from_records(renamed(dets)), Predictions.from_records(dets)

    def same(text, number):
        assert numbered(text.to_dict()) == number.to_dict()

    assert data.get(image_id=IMAGE[5]).id == IMAGE[5] == data.get(image_id=np.str_(IMAGE[5])).id
    same(data.filter(image_ids=[IMAGE[2], IMAGE[7]]), plain.filter(image_ids=[2, 7]))
    same(data.filter(image_ids=IMAGE[2], labels=LABEL[1]), plain.filter(image_ids=2, labels=1))
    same(data.filter(labels=data.classes.filter(supercategory="c5")), plain.filter(labels=[1, 2]))
    same(data[3:8], plain[3:8])
    for text, number in zip(data.split(seed=3), plain.split(seed=3)):
        same(text, number)
    same(data.sample(n=4), plain.sample(n=4))
    same(Dataset.concat([data[:6], data[6:]]), Dataset.concat([plain[:6], plain[6:]]))
    assert numbered(data.stats()) == plain.stats()
    assert numbered(data.healthcheck()) == plain.healthcheck()

    # Relabeled: to a string, to a label that is there, and dropped.
    mapping = {LABEL[1]: "/m/new", LABEL[2]: LABEL[3], LABEL[4]: None}
    moved, moved_pred = data.map_labels(mapping), pred.map_labels(mapping)
    assert list(moved.classes) == ["/m/new", LABEL[3], LABEL[5], LABEL[6]] and moved.classes["/m/new"].name == "c1"
    numbers = {1: 77, 2: 3, 4: None}
    assert numbered(moved.annotations.labels) == [
        "/m/new" if v == 77 else v for v in plain.map_labels(numbers).annotations.labels.tolist()
    ]
    assert (moved_pred.labels == "/m/new").sum() == (plain_pred.labels == 1).sum() > 0
    # From strings to numbers and back.
    to_numbers = {text: i for i, text in LABEL.items()}
    counted = data.map_labels(to_numbers)
    assert list(counted.classes) == list(LABEL) and counted.annotations.labels.dtype == np.int64
    assert pred.map_labels(to_numbers).labels.tolist() == plain_pred.labels.tolist()
    assert counted.map_labels(LABEL) == data
    assert plain_pred.map_labels(LABEL).labels.tolist() == pred.labels.tolist()


def test_a_health_check_names_what_it_found_by_its_string():
    data = {
        "images": [{"id": "one", "width": 10, "height": 10}],
        "categories": [{"id": "cat", "name": "cat"}],
        "annotations": [
            {"id": "a", "image_id": "one", "category_id": "cat", "bbox": [0, 0, 0, 5], "area": 0},
            {"id": "b", "image_id": "two", "category_id": "dog", "bbox": [0, 0, 5, 5], "area": 25},
        ],
    }
    found = Dataset.from_dict(data).healthcheck()
    ids = {f["code"]: f["affected_ids"] for f in found["errors"] + found["warnings"]}
    assert ["b"] in ids.values() and ["a"] in ids.values()
    assert not HASHED.search(json.dumps(found))


@pytest.mark.parametrize("to", ["yolo", "voc", "cvat", "dota"])
def test_a_format_whose_ids_are_numbers_gets_the_dataset_s_order(tmp_path, to):
    """The classes of a YOLO file are numbered in the order of the class list, and not
    by the numbers hotcoco keeps for their strings."""
    gt, _ = case(6)
    for image in gt["images"]:
        image["file_name"] = f"{image['id']:03d}.jpg"
    for ann in gt["annotations"]:
        x, y, w, h = ann["bbox"]
        ann["obb"] = [x + w / 2, y + h / 2, w, h, 0.1]
    written = {}
    for name, data in (("text", renamed(gt)), ("numbers", gt)):
        target = tmp_path / name
        target.mkdir()
        target = target / "out.file" if to == "cvat" else target
        counts = getattr(Dataset.from_dict(data), f"to_{to}")(target)
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        written[name] = counts, {p.name: p.read_text() for p in files}
    assert written["text"][1], "the format wrote something"
    assert written["text"] == written["numbers"]


# --- What is refused ----------------------------------------------------------------


def refused(call, kind, match):
    """``call`` raises ``kind``, and says it without the number kept for a string."""
    with pytest.raises(kind, match=match) as raised:
        call()
    assert raised.type is kind
    assert not HASHED.search(str(raised.value)), raised.value


def test_an_open_images_file_that_cannot_be_written_names_the_string(tmp_path):
    box = {"id": 1, "image_id": "one", "category_id": "cat", "bbox": [0, 0, 5, 5]}
    data = {"images": [{"id": "one"}], "categories": [{"id": "dog", "name": "a dog"}], "annotations": [box]}
    refused(lambda: Dataset.from_dict(data).to_oid(tmp_path / "out.csv"), ValueError, r'\(id "one"\).*width/height')
    data["images"][0].update(width=9, height=9)
    refused(lambda: Dataset.from_dict(data).to_oid(tmp_path / "out.csv"), ValueError, 'category id "cat"')


def test_ids_of_two_kinds_do_not_go_together():
    """``1`` and ``"1"`` are two ids, so a mix would leave rows without their image."""
    gt, dets = case(7)
    text, text_dets = renamed(gt), renamed(dets)
    both = "numbers and text"
    refused(lambda: Annotations(labels=[1, "1"]), ValueError, both)
    refused(lambda: Predictions(labels=[1, 2], image_ids=["a", 2]), ValueError, both)
    refused(lambda: Predictions.from_records([dets[0], text_dets[1]]), ValueError, both)
    refused(lambda: classes_of([{"id": 1, "name": "a"}, {"id": "2", "name": "b"}]), ValueError, both)
    counted = [{**image, "id": i} for i, image in enumerate(text["images"], 1)]
    refused(lambda: Dataset.from_dict({**text, "images": counted}), ValueError, "image ids are numbers and text")
    listed = [{**image, "neg_category_ids": [6]} for image in text["images"]]
    refused(lambda: Dataset.from_dict({**text, "images": listed}), ValueError, "category ids are numbers and text")
    refused(lambda: Dataset.from_dict({**text, "categories": gt["categories"]}), ValueError, both)
    refused(lambda: Predictions.concat([Predictions(labels=[1]), Predictions(labels=["1"])]), ValueError, both)
    refused(lambda: Dataset.from_dict(gt).map_labels({1: "one"}), ValueError, both)
    refused(lambda: Predictions(labels=[1, 2]).map_labels({1: "one"}), ValueError, both)

    # Ground truth and predictions, one update and the next, one shard and another.
    boxes = {"boxes": [[0, 0, 9, 9]], "labels": [1]}
    known = [{"id": 1, "name": "a"}]
    data, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    same_labels = Predictions.from_records([{**d, "image_id": str(d["image_id"])} for d in dets])
    ev = detection.DetectionEval("box", classes=known)
    whole = detection.DetectionEval("box")
    refused(lambda: whole.update(data, same_labels), ValueError, both)
    other_labels = Predictions.from_records([{**d, "category_id": str(d["category_id"])} for d in dets])
    refused(lambda: whole.update(data, other_labels), KeyError, '"1"')
    whole.update(data, pred)
    named = Dataset.from_dict({"images": [{"id": "1"}], "annotations": [], "categories": gt["categories"]})
    refused(lambda: whole.update(named, pred[:0]), ValueError, r'so far and these are numbers and text.* 1 and "1"')
    ev.update([{**boxes, "image_id": 1}], [{**boxes, "scores": [0.5]}])
    want = ev.compute().to_dict()
    refused(lambda: ev.update([{**boxes, "image_id": "1"}], [{**boxes, "scores": [0.5]}]), ValueError, both)
    refused(
        lambda: ev.update([{**boxes, "image_id": 2}], [{**boxes, "scores": [0.5], "image_id": "2"}]),
        ValueError,
        r'images 2 and "2"',
    )
    other = detection.DetectionEval("box", classes=known)
    other.update([{**boxes, "image_id": "2"}], [{**boxes, "scores": [0.5]}])
    refused(lambda: ev.merge(other), ValueError, both)
    assert ev.compute().to_dict() == want


def classes_of(categories):
    return detection.DetectionEval("box", classes=categories).classes


def test_a_lookup_takes_the_kind_the_data_has():
    """``filter(labels="person")`` on number labels is a name by mistake, and no rows
    would be a quiet answer to it."""
    gt, dets = case(8)
    data, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    text, text_pred = Dataset.from_dict(renamed(gt)), Predictions.from_records(renamed(dets))
    for rows in (data, pred, data.annotations):
        refused(lambda: rows.filter(labels="person"), TypeError, "labels.*integer")
        refused(lambda: rows.filter(labels=["person"]), TypeError, r"labels\[0\].*integer")
        refused(lambda: rows.filter(image_ids="1"), TypeError, "image_ids.*integer")
        refused(lambda: rows.filter(labels=text.classes), TypeError, "labels.*numbers")
    for rows in (text, text_pred, text.annotations):
        refused(lambda: rows.filter(labels=1), TypeError, "labels.*string")
        refused(lambda: rows.filter(image_ids=[IMAGE[1], 2]), TypeError, r"image_ids\[1\].*string")
        refused(lambda: rows.filter(image_ids=np.array([2])), TypeError, "image_ids.*string")
        refused(lambda: rows.filter(labels=data.classes), TypeError, "labels.*string")
        assert not len(rows.filter(labels="none such").labels if rows is not text else [])
    refused(lambda: data.get(image_id="1"), TypeError, "image_id")
    refused(lambda: text.get(image_id=1), TypeError, "image_id")
    refused(lambda: data.classes["c1"], TypeError, "label")
    refused(lambda: text.classes[1], TypeError, "label")
    refused(lambda: text_pred.map_labels({1: "x"}), TypeError, "map_labels")
    refused(lambda: pred.map_labels({"1": 2}), TypeError, "map_labels")


def test_an_error_shows_the_string_it_is_about():
    gt, dets = case(9)
    text, text_dets = renamed(gt), renamed(dets)
    data, pred = Dataset.from_dict(text), Predictions.from_records(text_dets)
    refused(lambda: data.get(image_id="nowhere"), KeyError, '"nowhere"')
    refused(lambda: data.classes["nothing"], KeyError, "'nothing'")
    refused(lambda: data.map_labels({"nothing": None}), KeyError, '"nothing"')
    refused(lambda: data.classes.with_synsets({"nothing": "x.n.01"}), KeyError, '"nothing"')
    refused(lambda: Dataset.concat([data, data[2:4]]), ValueError, re.escape(IMAGE[3]))
    refused(lambda: classes_of([{"id": "a", "name": "a"}, {"id": "a", "name": "b"}]), ValueError, '"a"')
    ev = detection.DetectionEval("box", classes=data.classes)
    ev.update(data, pred)
    want = ev.compute().to_dict()
    refused(lambda: ev.slice_by({"day": [IMAGE[1], "night"]}), KeyError, '"night"')
    stray = Predictions.from_records([{**text_dets[0], "category_id": "nothing"}])
    refused(lambda: ev.update(data, stray), KeyError, '"nothing"')
    item = {"boxes": [[0, 0, 9, 9]], "labels": ["nothing"], "image_id": "new"}
    refused(lambda: ev.update([item], [{**item, "scores": [1.0]}]), KeyError, '"nothing"')
    good = {**item, "labels": [LABEL[1]]}
    refused(lambda: ev.update([good, good], [{**good, "scores": [1.0]}] * 2), ValueError, 'both image "new"')
    unscored = Predictions.from_records([{k: v for k, v in d.items() if k != "score"} for d in text_dets])
    refused(lambda: ev.update(data, unscored), ValueError, re.escape(text_dets[0]["image_id"]))
    assert ev.compute().to_dict() == want
    with pytest.warns(hotcoco.DatasetWarning, match='"elsewhere"') as caught:
        ev.update(data, Predictions.from_records([*text_dets, {**text_dets[0], "image_id": "elsewhere"}]))
    with pytest.warns(hotcoco.DatasetWarning, match="ann-00001") as repeated:
        Dataset.from_dict({**text, "annotations": [text["annotations"][0]] * 2})
    assert not any(HASHED.search(str(w.message)) for w in [*caught, *repeated])


@pytest.mark.parametrize("bad", [None, b"a", ["a"], 1.5, True, -1, float("nan")])
def test_an_id_is_a_whole_number_or_a_string(bad):
    kind = ValueError if isinstance(bad, (int, float)) else TypeError
    refused(lambda: Predictions(labels=["a", bad]), kind, r"labels\[1\].*integer or a string")
    record = {"image_id": bad, "category_id": 1, "score": 0.5, "bbox": [0, 0, 1, 1]}
    refused(lambda: Predictions.from_records([record]), ValueError, r"records\[0\]: field 'image_id'")


def test_the_pycocotools_surface_takes_numbers_alone():
    gt, dets = case(10)
    with pytest.raises(ValueError, match=r"images\[0\]: field 'id'"):
        hotcoco.COCO(renamed(gt))
    with pytest.raises(ValueError, match=r"load_res\[0\]: field 'image_id'"):
        hotcoco.COCO(gt).load_res(renamed(dets))


# --- Panoptic -------------------------------------------------------------------------


def test_a_panoptic_loop_under_string_ids_is_the_one_under_numbers():
    rng = np.random.default_rng(3)
    classes = [{"id": c, "name": f"c{c}", "isthing": c % 2} for c in LABEL]
    images = {}
    for i in IMAGE:
        maps = [np.kron(rng.integers(0, 5, (4, 4)), np.ones((8, 8), dtype=np.int64)) for _ in range(2)]
        images[i] = [
            (m, [{"id": int(s), "category_id": int(rng.integers(1, 4))} for s in np.unique(m) if s]) for m in maps
        ]

    def fed(text):
        def item(i, side):
            segmentation, segments = images[i][side]
            if text:
                segments = [{**s, "category_id": LABEL[s["category_id"]]} for s in segments]
            return {"segmentation": segmentation, "segments_info": segments, "image_id": IMAGE[i] if text else i}

        given = [{**c, "id": LABEL[c["id"]]} for c in classes] if text else classes
        evs = [panoptic.PanopticEval(classes=given) for _ in range(2)]
        for i in images:
            evs[i % 2].update([item(i, 0)], [item(i, 1)])
        evs[0].merge(pickle.loads(pickle.dumps(evs[1])))
        evs[0].evaluate()
        return evs[0], item

    (got, item), (want, _) = fed(True), fed(False)
    assert numbered(got.results()) == want.results() and got.compute().to_dict() == want.compute().to_dict()
    assert list(got.results()["per_class"]) == list(LABEL.values())
    assert [row["image_id"] for row in got.eval_imgs] == list(IMAGE.values())
    assert numbered(got.eval_imgs) == want.eval_imgs

    again = item(1, 0)
    refused(lambda: got.update([again, again], [item(1, 1)] * 2), ValueError, f'both image "{IMAGE[1]}"')
    refused(lambda: got.update([{**again, "image_id": 1}], [{**item(1, 1), "image_id": 1}]), ValueError, "text")
    refused(lambda: got.merge(want), ValueError, "different classes")
    same = [panoptic.PanopticEval(classes=[{"id": 1, "name": "a", "isthing": 1}]) for _ in range(2)]
    for ev, name in zip(same, (1, "1")):
        ev.update(*[[{"segmentation": np.zeros((2, 2), dtype=int), "segments_info": [], "image_id": name}]] * 2)
    refused(lambda: same[0].merge(same[1]), ValueError, 'numbers and text, such as 1 and "1"')
    stray = {**again, "segments_info": [{**s, "category_id": "nothing"} for s in again["segments_info"]]}
    refused(lambda: got.update([stray], [item(1, 1)]), KeyError, '"nothing"')


def test_nothing_given_is_changed():
    gt, dets = case(11)
    gt, dets = renamed(gt), renamed(dets)
    before = copy.deepcopy((gt, dets))
    run(gt, dets, form="dicts")
    run(gt, dets)
    assert (gt, dets) == before
    assert Classes is type(Dataset.from_dict(gt).classes)
