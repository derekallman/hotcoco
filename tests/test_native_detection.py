"""hotcoco's native detection API: ``Dataset``, ``Predictions``, and
``detection.DetectionEval``.

Every way into ``DetectionEval`` is held to ``COCOeval``'s numbers on the same
data: one update, batches in any order, box arrays in each layout, filtered
inputs, merged shards, a pickled evaluator. ``tests/test_data_model.py`` checks
the data classes themselves. The Rust gate (``crates/hotcoco/tests/integration/detection_eval.rs``)
compares whole reports; this file checks the Python surface over the same rule.
"""

import contextlib
import copy
import io
import json
import pickle
import random
import types
import warnings

import hotcoco
import numpy as np
import pytest
from hotcoco import COCO, COCOeval, Dataset, Predictions, detection


def random_dataset(seed, *, lvis=False):
    """Crowd regions, objects in every area range, an empty image, and two
    categories with no annotations."""
    rng = random.Random(seed)
    images = [{"id": i, "width": 640, "height": 480, "file_name": f"{i}.jpg"} for i in range(1, 31)]
    if lvis:
        for img in images:
            img["neg_category_ids"] = [6] if img["id"] % 5 == 0 else []
            img["not_exhaustive_category_ids"] = [2] if img["id"] % 7 == 0 else []
    categories = [{"id": c, "name": f"c{c}"} for c in range(1, 7)]
    if lvis:
        for cat in categories:
            cat["frequency"] = "rcf"[cat["id"] % 3]
    annotations = []
    for img in range(1, 30):
        for _ in range(rng.randrange(0, 8)):
            w, h = rng.uniform(4, 300), rng.uniform(4, 300)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img,
                    "category_id": rng.randint(1, 4),
                    "bbox": [rng.uniform(0, 300), rng.uniform(0, 180), w, h],
                    "area": w * h,
                    "iscrowd": int(rng.random() < 0.05),
                }
            )
    return {"images": images, "annotations": annotations, "categories": categories}


def random_detections(gt, seed, n=300):
    """Jittered ground-truth boxes, some noise, and scores from a grid so ties are common."""
    rng = random.Random(seed)
    anns = gt["annotations"]
    dets = []
    for _ in range(n):
        if rng.random() < 0.6:
            a = rng.choice(anns)
            bbox = [v * rng.uniform(0.85, 1.15) for v in a["bbox"]]
            cat = a["category_id"] if rng.random() < 0.9 else rng.randint(1, 6)
            img = a["image_id"]
        else:
            bbox = [rng.uniform(0, 400), rng.uniform(0, 300), rng.uniform(2, 200), rng.uniform(2, 200)]
            cat, img = rng.randint(1, 6), rng.randint(1, 30)
        dets.append({"image_id": img, "category_id": cat, "bbox": bbox, "score": rng.randrange(12) / 11})
    return dets


def legacy_metrics(gt, dets, iou_type="bbox", **kwargs):
    """COCOeval's numbers, with its -1 for "not computed" read as None."""
    coco = COCO(copy.deepcopy(gt))
    ev = COCOeval(coco, coco.loadRes(copy.deepcopy(dets)), iou_type, **kwargs)
    ev.evaluate()
    ev.accumulate()
    ev.summary_lines()
    return {k: (None if v == -1.0 else v) for k, v in zip(ev.metric_keys(), ev.stats)}, ev.summary_lines()


def native_report(gt, dets, geometry="box", **kwargs):
    ev = detection.DetectionEval(geometry, **kwargs)
    ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    return ev.compute()


def batches(gt, dets, chunks):
    """One (Dataset, Predictions) per chunk of image ids, each with every category."""
    for ids in chunks:
        part = {
            "images": [i for i in gt["images"] if i["id"] in ids],
            "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
            "categories": gt["categories"],
        }
        yield Dataset.from_dict(part), Predictions.from_records([d for d in dets if d["image_id"] in ids])


CHUNKS = [set(range(1, 11)), set(range(11, 21)), set(range(21, 31))]


@pytest.mark.parametrize("seed", range(3))
def test_one_update_is_cocoeval(seed):
    gt = random_dataset(seed)
    dets = random_detections(gt, seed + 50)
    want, lines = legacy_metrics(gt, dets)
    report = native_report(gt, dets)
    assert report.metrics == want
    assert str(report).splitlines() == lines
    assert report.provenance == "parity_verified" and report.deviations == []


def test_lvis_is_cocoeval_in_lvis_mode():
    gt = random_dataset(4, lvis=True)
    dets = random_detections(gt, 5)
    want, _ = legacy_metrics(gt, dets, lvis_style=True)
    assert native_report(gt, dets, protocol="lvis").metrics == want


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_batches_in_any_order_are_one_update(order):
    gt = random_dataset(6)
    dets = random_detections(gt, 7)
    parts = list(batches(gt, dets, CHUNKS))
    ev = detection.DetectionEval("box")
    for i in order:
        ev.update(*parts[i])
    assert ev.compute().metrics == native_report(gt, dets).metrics


def corners(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def center(b):
    return [b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]]


@pytest.mark.parametrize(("layout", "spell"), [("xywh", list), ("xyxy", corners), ("cxcywh", center)])
def test_box_arrays_in_each_layout_are_the_records(layout, spell):
    """Whole-pixel boxes with even sides, so every layout converts back exactly."""
    gt = random_dataset(8)
    rng = random.Random(9)
    dets = [
        {
            "image_id": rng.randint(1, 30),
            "category_id": rng.randint(1, 4),
            "bbox": [rng.randrange(300), rng.randrange(200), 2 * rng.randrange(1, 100), 2 * rng.randrange(1, 100)],
            "score": rng.randrange(12) / 11,
        }
        for _ in range(200)
    ] + [{**d, "bbox": [round(v) for v in d["bbox"]]} for d in random_detections(gt, 10, 100)]
    for d in dets:
        d["bbox"] = [float(2 * (v // 2)) for v in d["bbox"]]
    pred = Predictions(
        image_ids=np.array([d["image_id"] for d in dets]),
        scores=np.array([d["score"] for d in dets]),
        labels=np.array([d["category_id"] for d in dets]),
        **{layout: np.array([spell(d["bbox"]) for d in dets])},
    )
    assert [r["bbox"] for r in pred.to_records()] == [d["bbox"] for d in dets]
    ev = detection.DetectionEval("box")
    ev.update(Dataset.from_dict(gt), pred)
    assert ev.compute().metrics == legacy_metrics(gt, dets)[0]


def test_a_box_array_has_one_layout():
    with pytest.raises(TypeError, match="xyxy= and xywh="):
        Predictions(labels=[1], scores=[0.5], xyxy=[[0, 0, 1, 1]], xywh=[[0, 0, 1, 1]])


def test_a_filtered_dataset_and_predictions_evaluate_as_the_filtered_records():
    """``filter`` on both sides is the evaluation of the records it leaves: every
    image stays, so a prediction on an image left with no objects still counts."""
    gt = random_dataset(27)
    dets = random_detections(gt, 28)
    people = {**gt, "annotations": [a for a in gt["annotations"] if a["category_id"] == 1]}
    confident = [d for d in dets if d["score"] > 0.5]
    ev = detection.DetectionEval("box")
    pred = Predictions.from_records(dets)
    ev.update(Dataset.from_dict(gt).filter(labels=1), pred.filter(lambda p: p.scores > 0.5))
    assert ev.compute().metrics == legacy_metrics(people, confident)[0]


def test_one_dataset_feeds_several_updates_and_evaluators():
    gt = random_dataset(29)
    dets = random_detections(gt, 30)
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    want = legacy_metrics(gt, dets)[0]
    first, second = detection.DetectionEval("box"), detection.DetectionEval("box")
    first.update(ds, pred)
    first.update(ds, pred)  # an image seen again replaces its earlier result
    second.update(ds, pred)
    assert first.compute().metrics == want and second.compute().metrics == want


def test_inferred_categories_are_the_labels_seen():
    gt = random_dataset(11)
    dets = random_detections(gt, 12)
    bare = {**gt, "categories": []}
    ev = detection.DetectionEval("box")
    for part in batches(bare, dets, CHUNKS):
        ev.update(*part)
    seen = {a["category_id"] for a in gt["annotations"]} | {d["category_id"] for d in dets}
    assert ev.classes.keys() == sorted(seen)
    assert all(c.name == f"cat_{label}" for label, c in ev.classes.items())
    named = {**gt, "categories": [{"id": c, "name": f"cat_{c}"} for c in sorted(seen)]}
    assert ev.compute().metrics == native_report(named, dets).metrics


def test_a_label_outside_the_categories_is_a_key_error_and_changes_nothing():
    gt = random_dataset(13)
    dets = random_detections(gt, 14)
    (first, first_pred), (second, second_pred), _ = batches(gt, dets, CHUNKS)
    ev = detection.DetectionEval("box")
    ev.update(first, first_pred)
    before = ev.compute().to_dict()
    stray = Predictions.from_records([{**second_pred.to_records()[0], "category_id": 77}])
    with pytest.raises(KeyError, match="77") as unknown:
        ev.update(second, stray)
    assert "`categories`" not in str(unknown.value), "DetectionEval takes classes="
    assert ev.compute().to_dict() == before


def test_given_categories_need_not_appear_in_the_data():
    gt = random_dataset(15)
    dets = random_detections(gt, 16)
    ev = detection.DetectionEval("box", classes=gt["categories"])
    assert ev.classes.keys() == [c["id"] for c in gt["categories"]]
    ev.update(Dataset.from_dict({**gt, "categories": []}), Predictions.from_records(dets))
    assert ev.compute().metrics == legacy_metrics(gt, dets)[0]


def test_compute_before_an_update_is_a_runtime_error():
    with pytest.raises(RuntimeError, match="before any update"):
        detection.DetectionEval("box").compute()


def test_a_pickled_or_merged_evaluator_is_the_same_run():
    gt = random_dataset(17)
    dets = random_detections(gt, 18)
    want = native_report(gt, dets).to_dict()
    shards = []
    for part in batches(gt, dets, CHUNKS):
        shard = detection.DetectionEval("box")
        shard.update(*part)
        shards.append(pickle.loads(pickle.dumps(shard)))
    merged, *rest = shards
    for shard in rest:
        merged.merge(shard)
    assert merged.compute().to_dict() == want
    with pytest.raises(ValueError, match="itself"):
        merged.merge(merged)
    with pytest.raises(ValueError, match="max_dets"):
        merged.merge(detection.DetectionEval("box", max_dets=[1, 10, 50]))
    fresh = pickle.loads(pickle.dumps(detection.DetectionEval("mask", protocol="lvis")))
    assert (fresh.geometry, fresh.protocol, fresh.classes) == ("mask", "lvis", None)


def test_a_configuration_off_the_reference_warns_on_compute():
    gt = random_dataset(19)
    dets = random_detections(gt, 20)
    with pytest.warns(hotcoco.ReferenceDeviationWarning):
        report = native_report(gt, dets, max_dets=[1, 10, 50])
    assert report.provenance == "extension" and report.deviations


def pycocotools_run(gt, dets, **params):
    """pycocotools' box evaluation, summarized, with ``params`` set on it."""
    from pycocotools.coco import COCO as PyCOCO
    from pycocotools.cocoeval import COCOeval as PyCOCOeval

    coco = PyCOCO()
    coco.dataset = copy.deepcopy(gt)
    coco.createIndex()
    ev = PyCOCOeval(coco, coco.loadRes(copy.deepcopy(dets)), "bbox")
    for name, value in params.items():
        setattr(ev.params, name, value)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


F32_GRID = np.linspace(0, 1, 101, dtype=np.float32).astype(np.float64)
SUMMARY_KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
@pytest.mark.parametrize("rec_thrs", [F32_GRID, F32_GRID.tolist(), [0.0, 0.5, 1.0], [0.9, 0.1, 0.1]])
def test_recall_thresholds_give_the_numbers_pycocotools_gives(rec_thrs):
    gt = random_dataset(26)
    dets = random_detections(gt, 27)
    want = pycocotools_run(gt, dets, recThrs=np.array(rec_thrs)).stats
    ev = detection.DetectionEval("box", rec_thrs=rec_thrs)
    ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    for held in (ev, pickle.loads(pickle.dumps(ev))):
        report = held.compute()
        assert [report.metrics[k] for k in SUMMARY_KEYS] == [None if v == -1 else v for v in want]
        assert report.curves["rec_thrs"].tolist() == list(rec_thrs)
    # Recalls here land on the default grid's points, so the rounding shows.
    assert report.metrics["AP"] != native_report(gt, dets).metrics["AP"]
    with pytest.raises(ValueError, match="rec_thrs"):
        ev.merge(detection.DetectionEval("box", classes=gt["categories"]))


@pytest.mark.parametrize("max_dets", [[1, 10, 100], [5, 2]])
@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
def test_per_class_rows_are_the_means_of_pycocotools_arrays(max_dets):
    gt = random_dataset(28)
    dets = [d for d in random_detections(gt, 29) if d["category_id"] != 3]  # a class found nowhere
    py = pycocotools_run(gt, dets, maxDets=sorted([1, *max_dets])[-3:])

    def mean(values):
        return float(np.mean(values[values > -1]))

    # Classes 5 and 6 have no ground truth, so nothing to score.
    want = {
        f"c{c}": {"AP": mean(py.eval["precision"][:, :, k, 0, -1]), "AR": mean(py.eval["recall"][:, k, 0, -1])}
        for k, c in enumerate(py.params.catIds)
        if c <= 4
    }
    assert want["c3"] == {"AP": 0.0, "AR": 0.0} and 0 < want["c1"]["AR"] < 1
    report = native_report(gt, dets, max_dets=max_dets)
    assert report.per_class == want
    if max_dets[-1] == 100:
        assert report.metrics["AR100"] == pytest.approx(np.mean([row["AR"] for row in want.values()]), abs=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"iou_thrs": []}, "iou_thrs is empty"),
        ({"iou_thrs": [0.5, 1.5]}, "iou_thrs must be between 0 and 1"),
        ({"rec_thrs": []}, "rec_thrs is empty"),
        ({"rec_thrs": [0.0, -0.1]}, "rec_thrs must be between 0 and 1"),
        ({"rec_thrs": [float("nan")]}, "rec_thrs must be between 0 and 1"),
        ({"max_dets": []}, "max_dets is empty"),
        ({"area_ranges": {}}, "area_ranges is empty"),
        ({"area_ranges": {"all": (10.0, 1.0)}}, "lower bound"),
        ({"protocol": "voc"}, 'protocol must be "coco", "lvis", or "openimages"'),
        ({"geometry": "mask", "protocol": "openimages"}, "Open Images protocol evaluates boxes, not mask"),
        ({"expand_dt": True}, 'expand_dt is read by protocol="openimages" only'),
        ({"kpt_oks_sigmas": [0.1]}, 'kpt_oks_sigmas is read by geometry="keypoints" only'),
        ({"geometry": "keypoints", "kpt_oks_sigmas": []}, "kpt_oks_sigmas is empty"),
        ({"geometry": "keypoints", "kpt_oks_sigmas": [0.1, 0.0]}, "kpt_oks_sigmas must be positive"),
        ({"geometry": "keypoints", "kpt_oks_sigmas": [-0.1]}, "kpt_oks_sigmas must be positive"),
        ({"geometry": "keypoints", "kpt_oks_sigmas": [float("nan")]}, "kpt_oks_sigmas must be positive"),
    ],
)
def test_a_configuration_no_evaluation_can_run_is_a_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        detection.DetectionEval(**{"geometry": "box", **kwargs})


def test_an_option_left_at_its_default_goes_with_every_run():
    """So that one call can pass a config through."""
    detection.DetectionEval("box", expand_dt=False, kpt_oks_sigmas=None)
    with pytest.raises(TypeError, match="expand_dt"):
        detection.DetectionEval("box", protocol="openimages", expand_dt="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="kpt_oks_sigmas"):
        detection.DetectionEval("keypoints", kpt_oks_sigmas="body")


@pytest.mark.filterwarnings("ignore::hotcoco.DatasetWarning")
def test_a_prediction_on_an_image_the_dataset_lacks_is_dropped_with_a_warning():
    gt = random_dataset(21)
    dets = random_detections(gt, 22)
    ev = detection.DetectionEval("box")
    with pytest.warns(hotcoco.DatasetWarning, match="image_id 999"):
        ev.update(Dataset.from_dict(gt), Predictions.from_records([*dets, {**dets[0], "image_id": 999}]))
    assert ev.compute().metrics == legacy_metrics(gt, dets)[0]


def test_a_dataset_round_trips_and_never_changes(tmp_path):
    gt = random_dataset(23)
    ds = Dataset.from_dict(gt)
    assert repr(ds) == f"Dataset(30 images, {len(gt['annotations'])} annotations, 6 classes)"
    assert ds.annotations is ds.annotations, "built once"
    assert ds.annotations.xywh.tolist() == [a["bbox"] for a in gt["annotations"]]
    ds.annotations.xywh[0] = 0  # a fresh array: editing it changes nothing
    ds.to_dict()["annotations"][0]["bbox"] = [0, 0, 0, 0]
    assert ds.to_dict()["annotations"][0]["bbox"] == gt["annotations"][0]["bbox"]
    path = tmp_path / "gt.json"
    ds.save(path)
    assert Dataset.load(path).to_dict() == ds.to_dict()
    assert pickle.loads(pickle.dumps(ds)).to_dict() == ds.to_dict()
    with pytest.raises(FileNotFoundError, match="missing.json"):
        Dataset.load(tmp_path / "missing.json")


def test_predictions_keep_what_they_were_given_and_an_evaluator_needs_scores(tmp_path):
    gt = random_dataset(24)
    dets = random_detections(gt, 25, 20)
    pred = Predictions.from_records(dets)
    assert len(pred) == 20 and repr(pred) == "Predictions(20 objects)"
    assert pred.to_records() == dets
    path = tmp_path / "dt.json"
    path.write_text(json.dumps(dets))
    assert Predictions.load(path).to_records() == dets
    # Scores are optional on Predictions: every record has one, or none does.
    with pytest.raises(ValueError, match="has no score, and other records have one"):
        Predictions.from_records([dets[0], {k: v for k, v in dets[1].items() if k != "score"}])
    unscored = Predictions.from_records([{k: v for k, v in d.items() if k != "score"} for d in dets])
    assert unscored.scores is None
    ev = detection.DetectionEval("box")
    with pytest.raises(ValueError, match="score"):
        ev.update(Dataset.from_dict(gt), unscored)
    with pytest.raises(ValueError, match="image_ids"):
        ev.update(Dataset.from_dict(gt), Predictions(xywh=[[0, 0, 1, 1]], labels=[1], scores=[0.5]))
    with pytest.raises(RuntimeError, match="before any update"):
        ev.compute()
    path.write_text('[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": NaN}]')
    with pytest.raises(ValueError, match="NaN score"):
        Predictions.load(path)
    with pytest.raises(TypeError, match="list of dicts"):
        Predictions.from_records(42)  # type: ignore[arg-type]


def test_cocoeval_still_takes_a_detection_without_a_score_at_load():
    """The shim keeps pycocotools' ``loadRes``, which loads one; only evaluating it raises."""
    gt = random_dataset(26)
    coco = COCO(gt)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coco.loadRes([{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]}])


# --- the geometry word and the categories argument ---------------------------------


@pytest.mark.parametrize("geometry", ["box", "mask", "keypoints", "obb"])
def test_the_first_argument_is_a_geometry(geometry):
    assert detection.DetectionEval(geometry).geometry == geometry
    assert not hasattr(detection.DetectionEval(geometry), "iou_type")


@pytest.mark.parametrize(("legacy", "native"), [("bbox", "box"), ("segm", "mask")])
def test_a_pycocotools_word_is_a_value_error_naming_the_native_one(legacy, native):
    with pytest.raises(ValueError, match=f'use "{native}"'):
        detection.DetectionEval(legacy)


def test_any_other_geometry_is_a_value_error_listing_the_four():
    with pytest.raises(ValueError, match='"box", "mask", "keypoints", or "obb", got "polygon"'):
        detection.DetectionEval("polygon")


def test_categories_are_a_class_list_or_records():
    gt = random_dataset(31)
    dets = random_detections(gt, 32)
    ds = Dataset.from_dict(gt)
    ev = detection.DetectionEval("box", classes=ds.classes)
    assert ev.classes == detection.DetectionEval("box", classes=gt["categories"]).classes
    assert ev.classes == ds.classes
    ev.update(Dataset.from_dict({**gt, "categories": []}), Predictions.from_records(dets))
    assert ev.compute().metrics == legacy_metrics(gt, dets)[0]
    with pytest.raises(TypeError, match="Classes or a list of dicts, got int"):
        detection.DetectionEval("box", classes=42)  # type: ignore[arg-type]


# --- update(list, list): a batch given image by image ------------------------------


def whole_pixels(gt):
    """``gt`` with whole-pixel boxes, which convert to corners and back exactly,
    so a dict's ``boxes`` (corners) hold the box the dataset holds."""
    gt = copy.deepcopy(gt)
    for a in gt["annotations"]:
        a["bbox"] = [float(round(v)) for v in a["bbox"]]
        a["area"] = a["bbox"][2] * a["bbox"][3]
    return gt


def box_case(seed, **kwargs):
    gt = whole_pixels(random_dataset(seed, **kwargs))
    dets = [{**d, "bbox": [float(round(v)) for v in d["bbox"]]} for d in random_detections(gt, seed + 1)]
    return gt, dets


def mask_case(seed):
    """Masks with holes on a small canvas, crowd regions, an image with no
    objects, and predictions that are shifted copies and noise."""
    rng = np.random.default_rng(seed)
    height, width = 24, 32

    def blob():
        mask = np.zeros((height, width), dtype=bool)
        y, x = rng.integers(0, height - 6), rng.integers(0, width - 6)
        h, w = rng.integers(3, height - y), rng.integers(3, width - x)
        mask[y : y + h, x : x + w] = rng.random((h, w)) > 0.2
        return mask

    def record(mask, **fields):
        m = hotcoco.Masks.from_arrays(mask)
        x1, y1, x2, y2 = m.xyxy[0].tolist()
        return {"segmentation": m.to_rle()[0], "bbox": [x1, y1, x2 - x1, y2 - y1], **fields}

    images = [{"id": i, "width": width, "height": height} for i in range(1, 13)]
    annotations, dets, masks = [], [], {}
    for img in range(1, 12):
        for _ in range(rng.integers(0, 5)):
            mask, cat = blob(), int(rng.integers(1, 4))
            masks.setdefault(img, []).append((mask, cat))
            annotations.append(
                record(
                    mask,
                    id=len(annotations) + 1,
                    image_id=img,
                    category_id=cat,
                    area=float(mask.sum()),
                    iscrowd=int(rng.random() < 0.1),
                )
            )
    for _ in range(80):
        img = int(rng.integers(1, 13))
        if masks.get(img) and rng.random() < 0.7:
            mask, cat = masks[img][rng.integers(len(masks[img]))]
            mask = np.roll(mask, rng.integers(-2, 3), axis=1)
        else:
            mask, cat = blob(), int(rng.integers(1, 4))
        dets.append(record(mask, image_id=img, category_id=cat, score=int(rng.integers(12)) / 11))
    gt = {"images": images, "annotations": annotations, "categories": [{"id": c, "name": f"c{c}"} for c in (1, 2, 3)]}
    return gt, dets


def pixels(records, image):
    """The masks of ``records`` as one ``(n, H, W)`` array."""
    stack = np.zeros((len(records), image["height"], image["width"]), dtype=bool)
    if records:
        stack[:] = hotcoco.Masks.from_rle([r["segmentation"] for r in records]).to_arrays()
    return stack


def per_image(gt, dets, form, geometry="box"):
    """``(gt items, pred items)``, one per image in dataset order, as ``form``
    spells them: the two types, or torchvision-style dicts."""
    targets, outputs = [], []
    for image in gt["images"]:
        anns = [a for a in gt["annotations"] if a["image_id"] == image["id"]]
        preds = [d for d in dets if d["image_id"] == image["id"]]
        truth = {
            "boxes": np.array([corners(a["bbox"]) for a in anns], dtype=np.float64).reshape(-1, 4),
            "labels": np.array([a["category_id"] for a in anns], dtype=np.int64),
            "iscrowd": np.array([a["iscrowd"] for a in anns], dtype=np.int64),
            "area": np.array([a["area"] for a in anns], dtype=np.float64),
            "group_of": np.array([a.get("is_group_of", False) for a in anns], dtype=bool),
        }
        output = {
            "boxes": np.array([corners(d["bbox"]) for d in preds], dtype=np.float64).reshape(-1, 4),
            "labels": np.array([d["category_id"] for d in preds], dtype=np.int64),
            "scores": np.array([d["score"] for d in preds], dtype=np.float64),
        }
        if geometry == "mask":
            truth["masks"], output["masks"] = pixels(anns, image), pixels(preds, image)
        if form == "types":
            masks = {"masks": truth["masks"]} if geometry == "mask" else {}
            truth = hotcoco.Annotations(
                xyxy=truth["boxes"],
                labels=truth["labels"],
                crowd=truth["iscrowd"],
                area=truth["area"],
                group_of=truth["group_of"],
                **masks,
            )
            masks = {"masks": output["masks"]} if geometry == "mask" else {}
            output = Predictions(xyxy=output["boxes"], labels=output["labels"], scores=output["scores"], **masks)
        targets.append(truth)
        outputs.append(output)
    return targets, outputs


def fed_in_batches(ev, targets, outputs, size):
    for start in range(0, len(targets), size):
        ev.update(targets[start : start + size], outputs[start : start + size])
    return ev


@pytest.mark.parametrize("size", [1, 7, 30])
@pytest.mark.parametrize("form", ["types", "dicts"])
@pytest.mark.parametrize("geometry", ["box", "mask"])
def test_a_run_fed_image_by_image_is_the_run_fed_whole(geometry, form, size):
    gt, dets = box_case(40) if geometry == "box" else mask_case(41)
    want = native_report(gt, dets, geometry).to_dict()
    classes = Dataset.from_dict(gt).classes
    ev = detection.DetectionEval(geometry, classes=classes)
    fed_in_batches(ev, *per_image(gt, dets, form, geometry), size)
    assert ev.compute().to_dict() == want
    # And COCOeval's, so the two native forms cannot be wrong together.
    assert ev.compute().metrics == legacy_metrics(gt, dets, {"box": "bbox", "mask": "segm"}[geometry])[0]


def test_a_batch_goes_by_keyword_as_a_tuple_and_from_anything_asarray_reads():
    """A CPU tensor is read through ``numpy.asarray`` without torch being imported."""

    class Tensor:
        def __init__(self, array):
            self.array = array

        def __array__(self, dtype=None, copy=None):
            return self.array

    gt, dets = box_case(42)
    targets, outputs = per_image(gt, dets, "dicts")
    targets = tuple({key: Tensor(value) for key, value in t.items()} | {"image_path": object()} for t in targets)
    outputs = tuple({key: Tensor(value) for key, value in o.items()} for o in outputs)
    ev = detection.DetectionEval("box", classes=gt["categories"])
    ev.update(pred=outputs, gt=targets)
    assert ev.compute().to_dict() == native_report(gt, dets).to_dict()


def test_labels_with_no_categories_anywhere_are_named_by_id():
    gt, dets = box_case(43)
    ev = detection.DetectionEval("box")
    fed_in_batches(ev, *per_image(gt, dets, "dicts"), 8)
    named = {**gt, "categories": [{"id": c, "name": f"cat_{c}"} for c in ev.classes.keys()]}
    assert ev.compute().to_dict() == native_report(named, dets).to_dict()


def test_lvis_images_carry_their_two_lists_and_bare_items_are_refused():
    gt, dets = box_case(44, lvis=True)
    ds = Dataset.from_dict(gt)
    targets, outputs = per_image(gt, dets, "types")
    with_lists = native_report(gt, dets, protocol="lvis").to_dict()

    # An ``Image`` is the image: its id, its lists, and its dataset's classes.
    ev = detection.DetectionEval("box", protocol="lvis")
    ev.update(list(ds)[10:], outputs[10:])
    ev.update(list(ds)[:10], outputs[:10])
    assert ev.compute().to_dict() == with_lists

    # ``Annotations`` and dicts have nowhere to carry the lists. Evaluating
    # them as if both were empty would give a better AP with nothing to say so.
    for form in ("types", "dicts"):
        ev = detection.DetectionEval("box", protocol="lvis", classes=ds.classes)
        truths, preds = per_image(gt, dets, form)
        with pytest.raises(ValueError, match=r"gt\[0\]: the LVIS protocol reads .* pass Image items .* absent_labels"):
            ev.update(truths[:7], preds[:7])
        with pytest.raises(ValueError, match=r"gt\[1\]: the LVIS protocol"):
            ev.update([ds[0], truths[1]], preds[:2])
        with pytest.raises(RuntimeError, match="before any update"):
            ev.compute()
    # The COCO protocol reads no lists, so it takes the same items.
    ev = detection.DetectionEval("box", classes=ds.classes)
    ev.update(targets[:7], outputs[:7])


def test_lvis_dicts_carry_their_two_lists():
    gt, dets = box_case(44, lvis=True)
    ds = Dataset.from_dict(gt)
    want = native_report(gt, dets, protocol="lvis").to_dict()
    truths, preds = per_image(gt, dets, "dicts")
    listed = [
        {**truth, "image_id": image.id, "absent_labels": image.absent_labels, "partial_labels": image.partial_labels}
        for truth, image in zip(truths, ds, strict=True)
    ]
    assert any(image.absent_labels for image in ds) and any(image.partial_labels for image in ds)
    ev = detection.DetectionEval("box", protocol="lvis", classes=ds.classes)
    ev.update(listed[10:], preds[10:])
    ev.update(listed[:10], preds[:10])
    assert ev.compute().to_dict() == want

    # Empty lists are an answer, and change the number; one list is not.
    emptied = [{**item, "absent_labels": [], "partial_labels": []} for item in listed]
    ev = detection.DetectionEval("box", protocol="lvis", classes=ds.classes)
    ev.update(emptied, preds)
    assert ev.compute().to_dict() != want
    for key, other in (("absent_labels", "partial_labels"), ("partial_labels", "absent_labels")):
        ev = detection.DetectionEval("box", protocol="lvis", classes=ds.classes)
        one = {k: v for k, v in listed[0].items() if k != other}
        with pytest.raises(ValueError, match=rf"gt\[0\]: missing key '{other}'"):
            ev.update([one], preds[:1])
        assert key in one
    with pytest.raises(ValueError, match=r"gt\[0\]: .*absent_labels"):
        ev.update([{**listed[0], "absent_labels": [-1]}], preds[:1])


def with_ids(targets, outputs, ids):
    """Each item again, as the two types, carrying its image's id."""
    truths = [
        hotcoco.Annotations(xyxy=t.xyxy, labels=t.labels, crowd=t.crowd, area=t.area, image_ids=[i] * len(t))
        for t, i in zip(targets, ids)
    ]
    preds = [
        Predictions(xyxy=o.xyxy, labels=o.labels, scores=o.scores, image_ids=[i] * len(o)) for o, i in zip(outputs, ids)
    ]
    return truths, preds


def test_items_that_carry_image_ids_are_those_images():
    """Then order is free, an image seen again replaces its earlier result, and
    one side of an item may carry the id for both."""
    gt, dets = box_case(45)
    want = native_report(gt, dets).to_dict()
    ids = [image["id"] for image in gt["images"]]
    bare_targets, bare_outputs = per_image(gt, dets, "types")
    targets, outputs = with_ids(bare_targets, bare_outputs, ids)
    order = random.Random(0).sample(range(30), 30)
    ev = detection.DetectionEval("box", classes=gt["categories"])
    with pytest.warns(hotcoco.DatasetWarning, match="have no rows, so they name no image"):
        # Image 30 has no objects and here no predictions either: nothing names it.
        ev.update([targets[i] for i in order], [outputs[i] if i != 29 else outputs[i][:0] for i in order])
    ev.update(targets[:5], outputs[:5])
    with pytest.warns(hotcoco.DatasetWarning, match=r"gt\[0\] and pred\[0\] have no rows"):
        ev.update([targets[29]], [outputs[29][:0]])  # the same, as a batch of one
    ev.update([t for t in targets[5:] if len(t)], [o for t, o in zip(targets[5:], bare_outputs[5:]) if len(t)])
    assert ev.compute().to_dict() == want

    ev = detection.DetectionEval("box")
    with pytest.raises(ValueError, match=r"gt\[1\]: image_ids name images 1 and 2"):
        two = hotcoco.Annotations(labels=[1, 1], xyxy=[[0, 0, 1, 1]] * 2, image_ids=[1, 2])
        ev.update([targets[0], two], outputs[:2])
    with pytest.raises(ValueError, match=r"gt\[1\] and pred\[1\] carry no image_ids and other items do"):
        ev.update([targets[0], bare_targets[1]], [outputs[0], bare_outputs[1]])
    with pytest.raises(ValueError, match=r"gt\[0\] and pred\[0\] name images 1 and 2"):
        ev.update([targets[0]], [outputs[1]])
    with pytest.raises(ValueError, match=r"gt\[0\] and gt\[1\] are both image 1"):
        ev.update([targets[0], targets[0]], [outputs[0], outputs[0]])
    with pytest.raises(RuntimeError, match="before any update"):
        ev.compute()


def test_counted_images_never_meet_given_ids_in_one_evaluator():
    gt, dets = box_case(46)
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    targets, outputs = per_image(gt, dets, "dicts")

    counted = detection.DetectionEval("box", classes=ds.classes)
    counted.update(targets[:4], outputs[:4])
    before = counted.compute().to_dict()
    with pytest.raises(RuntimeError, match="earlier updates gave none"):
        counted.update(ds, pred)
    with pytest.raises(RuntimeError, match="earlier updates gave none"):
        counted.update(list(ds)[:2], outputs[:2])
    assert counted.compute().to_dict() == before

    given = detection.DetectionEval("box", classes=ds.classes)
    given.update(ds, pred)
    with pytest.raises(RuntimeError, match="earlier updates gave image ids"):
        given.update(targets[:4], outputs[:4])
    with pytest.raises(RuntimeError, match="image_ids when evaluating across processes"):
        given.merge(counted)
    with pytest.raises(RuntimeError, match="image_ids when evaluating across processes"):
        counted.merge(given)
    assert counted.compute().to_dict() == before


def test_counted_shards_merge_and_a_pickled_evaluator_keeps_counting():
    """Each rank numbers its images from 1. A merge numbers the other's after
    this one's, so no image replaces another, and the count survives a pickle."""
    gt, dets = box_case(47)
    want = native_report(gt, dets).to_dict()
    targets, outputs = per_image(gt, dets, "dicts")

    def shard(span):
        ev = detection.DetectionEval("box", classes=gt["categories"])
        return fed_in_batches(ev, targets[span], outputs[span], 4)

    merged = shard(slice(0, 9))
    merged.merge(pickle.loads(pickle.dumps(shard(slice(9, 22)))))
    merged = pickle.loads(pickle.dumps(merged))
    merged.update(targets[22:], outputs[22:])
    assert merged.compute().to_dict() == want

    # The same images in two shards are two sets of images: nothing tells them apart.
    twice = shard(slice(0, 30))
    twice.merge(shard(slice(0, 30)))
    assert twice.compute().to_dict() != want


def test_shards_whose_items_carry_ids_merge_by_them():
    gt, dets = box_case(48)
    ids = [image["id"] for image in gt["images"]]
    targets, outputs = with_ids(*per_image(gt, dets, "types"), ids)
    keep = [i for i in range(30) if len(targets[i]) or len(outputs[i])]

    def shard(positions):
        ev = detection.DetectionEval("box", classes=gt["categories"])
        ev.update([targets[i] for i in positions], [outputs[i] for i in positions])
        return ev

    merged = shard(keep[1::2])
    merged.merge(shard(keep[::2]))
    merged.merge(shard(keep[:3]))  # seen again: replaced, not counted twice
    assert merged.compute().to_dict() == native_report(gt, dets).to_dict()


def test_a_list_and_a_dataset_do_not_pair_and_swapped_lists_say_so():
    gt, dets = box_case(49)
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    targets, outputs = per_image(gt, dets, "types")
    ev = detection.DetectionEval("box")
    with pytest.raises(TypeError, match="a Dataset and a Predictions, or two lists.*got Dataset and list"):
        ev.update(ds, outputs)
    with pytest.raises(TypeError, match="got list and Predictions"):
        ev.update(targets, pred)
    with pytest.raises(TypeError, match="got Predictions and Dataset"):
        ev.update(pred, ds)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gt has 3 items and pred has 2"):
        ev.update(targets[:3], outputs[:2])
    with pytest.raises(TypeError, match=r"gt\[0\]: got a Predictions as ground truth: the two lists look swapped"):
        ev.update(outputs[:2], targets[:2])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"pred\[1\]: got an Annotations as a prediction.*look swapped"):
        ev.update(targets[:2], [outputs[0], targets[1]])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"gt\[1\]: expected an Annotations, an Image, or a dict, got int"):
        ev.update([targets[0], 7], outputs[:2])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"pred\[0\]: expected a Predictions or a dict, got str"):
        ev.update(targets[:1], ["x"])  # type: ignore[list-item]
    with pytest.raises(RuntimeError, match="before any update"):
        ev.compute()
    ev.update([], [])  # an empty batch is no update
    with pytest.raises(RuntimeError, match="before any update"):
        ev.compute()


def test_a_dict_item_names_what_it_lacks_and_what_cannot_be_read():
    class OnAnotherDevice:
        def __array__(self, dtype=None, copy=None):
            raise RuntimeError("can't convert cuda:0 device type tensor to numpy")

    truth = {"boxes": [[0, 0, 10, 10]], "labels": [1]}
    output = {"boxes": [[0, 0, 10, 10]], "labels": [1], "scores": [0.5]}
    mask = np.ones((1, 4, 4), dtype=bool)

    def update(geometry, gt, pred):
        detection.DetectionEval(geometry).update([truth, gt], [output, pred])

    # Only ``labels`` is the dict's own requirement. The column a run reads and
    # the scores that rank predictions are the evaluator's rules, in its
    # words, the same as for ``Annotations`` and ``Predictions``.
    with pytest.raises(ValueError, match=r"gt\[1\]: missing key 'labels', which every run reads"):
        update("box", {"boxes": truth["boxes"]}, output)
    with pytest.raises(ValueError, match=r"pred\[1\]: missing key 'labels'"):
        update("box", truth, {k: v for k, v in output.items() if k != "labels"})
    with pytest.raises(ValueError, match=r"gt\[1\] has no boxes, which a box run reads"):
        update("box", {"labels": [1]}, output)
    with pytest.raises(ValueError, match=r"pred\[1\] has no boxes, which a box run reads"):
        update("box", truth, {k: v for k, v in output.items() if k != "boxes"})
    with pytest.raises(ValueError, match=r"pred\[1\]: the predictions have no scores"):
        update("box", truth, {k: v for k, v in output.items() if k != "scores"})
    with pytest.raises(ValueError, match=r"gt\[0\] has no masks, which a mask run reads"):
        update("mask", truth, output)
    with pytest.raises(ValueError, match=r"pred\[0\] has no masks, which a mask run reads"):
        detection.DetectionEval("mask").update([{**truth, "masks": mask}], [output])
    for key in ("boxes", "labels", "iscrowd", "area"):
        with pytest.raises(
            TypeError, match=rf"gt\[1\]: {key} cannot be read as an array \(got OnAnotherDevice\).*cuda"
        ):
            update("box", {**truth, key: OnAnotherDevice()}, output)
    with pytest.raises(TypeError, match=r"pred\[1\]: scores cannot be read as an array"):
        update("box", truth, {**output, "scores": OnAnotherDevice()})
    with pytest.raises(TypeError, match=r"gt\[0\]: masks cannot be read as an array"):
        detection.DetectionEval("mask").update([{**truth, "masks": OnAnotherDevice()}], [{**output, "masks": mask}])
    with pytest.raises(ValueError, match=r"gt\[1\]: boxes must have shape \(N, 4\)"):
        update("box", {**truth, "boxes": [[0, 0, 10]]}, output)
    with pytest.raises(ValueError, match=r"pred\[1\]: scores has 2 entries and labels has 1"):
        update("box", truth, {**output, "scores": [0.5, 0.25]})
    with pytest.raises(ValueError, match=r"pred\[1\]: .*NaN score"):
        update("box", truth, {**output, "scores": [float("nan")]})
    with pytest.raises(ValueError, match=r"pred\[0\]: the predictions have no scores"):
        detection.DetectionEval("box").update(
            [hotcoco.Annotations(labels=[1], xyxy=[[0, 0, 1, 1]])], [Predictions(labels=[1], xyxy=[[0, 0, 1, 1]])]
        )
    with pytest.raises(ValueError, match="no key for oriented boxes"):
        update("obb", truth, output)
    fixed = detection.DetectionEval("box", classes=[{"id": 1, "name": "one"}])
    with pytest.raises(KeyError, match="7"):
        fixed.update([truth], [{**output, "labels": [7]}])


def test_an_image_without_a_size_takes_its_masks_size_and_they_must_agree():
    small, large = np.ones((1, 4, 4), dtype=bool), np.ones((1, 8, 8), dtype=bool)
    ev = detection.DetectionEval("mask")
    with pytest.raises(ValueError, match=r"pred\[0\]: a mask is 8 by 8 and another mask of the image is 4 by 4"):
        ev.update([{"labels": [1], "masks": small}], [{"labels": [1], "scores": [0.5], "masks": large}])
    two_sizes = hotcoco.Masks.from_rle(
        [*hotcoco.Masks.from_arrays(small).to_rle(), *hotcoco.Masks.from_arrays(large).to_rle()]
    )
    with pytest.raises(ValueError, match=r"gt\[0\]: a mask is 8 by 8"):
        ev.update([{"labels": [1, 1], "masks": two_sizes}], [{"labels": [1], "scores": [0.5], "masks": small}])
    # Images of different sizes in one batch are fine: the size is each image's own.
    ev.update(
        [{"labels": [1], "masks": small}, {"labels": [1], "masks": large}],
        [{"labels": [1], "scores": [0.5], "masks": small}, {"labels": [1], "scores": [0.5], "masks": large}],
    )
    assert ev.compute().metrics["AP"] == 1.0


# --- where the image ids come from is what the caller gave ---------------------------


def empty_first_image(seed):
    """A box case whose first image has no ground truth and no predictions."""
    gt, dets = box_case(seed)
    first = gt["images"][0]["id"]
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] != first]
    return gt, [d for d in dets if d["image_id"] != first]


@pytest.mark.parametrize("form", ["images", "filtered"])
def test_a_loop_whose_first_image_is_empty_goes_by_the_ids_it_gives(form):
    """An item that gives ids and has no rows is still the given-ids form: it
    must not start the evaluator counting."""
    gt, dets = empty_first_image(60)
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    ev = detection.DetectionEval("box", classes=ds.classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hotcoco.DatasetWarning)
        for image in ds:
            truth = image if form == "images" else ds.annotations.filter(image_ids=image.id)
            ev.update([truth], [pred.filter(image_ids=image.id)])
    assert ev.compute().to_dict() == native_report(gt, dets).to_dict()
    # And the evaluator still takes a dataset: its images go by id.
    ev.update(ds, pred)
    assert ev.compute().to_dict() == native_report(gt, dets).to_dict()


def test_an_empty_batch_is_the_form_it_was_given_in():
    gt, dets = empty_first_image(61)
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    want = native_report(gt, dets).to_dict()
    targets, outputs = per_image(gt, dets, "dicts")
    assert len(targets[0]["labels"]) == 0 and len(outputs[0]["labels"]) == 0

    # Dicts with an ``image_id``, all empty: ids were given, so a dataset may follow.
    ev = detection.DetectionEval("box", classes=ds.classes)
    ev.update([{**targets[0], "image_id": gt["images"][0]["id"]}], [outputs[0]])
    ev.update(ds, pred)
    assert ev.compute().to_dict() == want

    # Columns of no rows that include ``image_ids``: the same.
    ev = detection.DetectionEval("box", classes=ds.classes)
    none = hotcoco.Annotations(labels=[], xyxy=np.zeros((0, 4)), image_ids=[])
    with pytest.warns(hotcoco.DatasetWarning, match="have no rows, so they name no image"):
        ev.update([none], [Predictions(labels=[], scores=[])])
    ev.update(ds, pred)
    assert ev.compute().to_dict() == want

    # Dicts without one are counted, empty or not: each is an image, and a
    # dataset's ids cannot follow, whether or not the batch had rows.
    for batch in (slice(0, 1), slice(1, 3)):
        ev = detection.DetectionEval("box", classes=ds.classes)
        ev.update(targets[batch], outputs[batch])
        with pytest.raises(RuntimeError, match="earlier updates gave none"):
            ev.update(ds, pred)
        with pytest.raises(RuntimeError, match="earlier updates gave none"):
            ev.update([ds[1]], [pred.filter(image_ids=ds[1].id)])
    bare = [hotcoco.Annotations(labels=[])], [Predictions(labels=[])]
    ev = detection.DetectionEval("box", classes=ds.classes)
    ev.update(*bare)
    with pytest.raises(RuntimeError, match="earlier updates gave none"):
        ev.update(ds, pred)
    # A counted item in an evaluator whose images go by id is refused too,
    # with rows or without.
    ev = detection.DetectionEval("box", classes=ds.classes)
    ev.update(ds, pred)
    with pytest.raises(RuntimeError, match="earlier updates gave image ids"):
        ev.update(*bare)
    with pytest.raises(ValueError, match=r"gt\[1\] and pred\[1\] carry no image_ids and other items do"):
        ev.update([ds[0], bare[0][0]], [pred.filter(image_ids=ds[0].id), bare[1][0]])


@pytest.mark.parametrize("size", [1, 4])
def test_counted_runs_with_empty_images_are_the_whole_run(size):
    gt, dets = empty_first_image(62)
    for form in ("types", "dicts"):
        ev = detection.DetectionEval("box", classes=gt["categories"])
        fed_in_batches(ev, *per_image(gt, dets, form), size)
        assert ev.compute().to_dict() == native_report(gt, dets).to_dict()


def test_dicts_that_carry_an_image_id_are_those_images():
    """torchvision targets carry ``image_id``. Then the loop is the whole run
    exactly, whatever order the loader yields, ties between equal scores included."""
    gt, dets = box_case(63)
    want = native_report(gt, dets).to_dict()
    targets, outputs = per_image(gt, dets, "dicts")
    ids = [image["id"] for image in gt["images"]]
    spellings = [int, np.int64, lambda i: np.array(i), lambda i: np.array([i]), lambda i: [i]]
    targets = [{**t, "image_id": spellings[n % len(spellings)](i)} for n, (t, i) in enumerate(zip(targets, ids))]
    order = random.Random(1).sample(range(30), 30)
    assert order != sorted(order)
    ev = detection.DetectionEval("box", classes=gt["categories"])
    fed_in_batches(ev, [targets[i] for i in order], [outputs[i] for i in order], 4)
    assert ev.compute().to_dict() == want
    # Without the ids the same shuffled loop is another run: the images are
    # numbered as they arrive, and ties between equal scores break by that.
    bare = [{k: v for k, v in t.items() if k != "image_id"} for t in targets]
    counted = detection.DetectionEval("box", classes=gt["categories"])
    fed_in_batches(counted, [bare[i] for i in order], [outputs[i] for i in order], 4)
    assert counted.compute().to_dict() != want
    # An image seen again replaces its earlier result, and a dataset may follow.
    ev.update(targets[:3], outputs[:3])
    ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    assert ev.compute().to_dict() == want

    # A prediction may carry the id too, alone or with its target; they agree.
    ev = detection.DetectionEval("box", classes=gt["categories"])
    preds = [{**o, "image_id": i} for o, i in zip(outputs, ids)]
    ev.update(bare[:10], preds[:10])
    ev.update(targets[10:], preds[10:])
    assert ev.compute().to_dict() == want
    with pytest.raises(ValueError, match=r"gt\[0\] and pred\[0\] name images 1 and 2"):
        ev.update(targets[:1], [{**outputs[0], "image_id": 2}])
    with pytest.raises(ValueError, match=r"gt\[1\] and pred\[1\] carry no image_ids and other items do"):
        ev.update([targets[0], bare[1]], outputs[:2])
    with pytest.raises(ValueError, match=r"gt\[0\] and gt\[1\] are both image 1"):
        ev.update([targets[0], targets[0]], outputs[:2])
    for bad, kind in ((1.5, ValueError), (-1, ValueError), ([1, 2], ValueError), ("7", (TypeError, ValueError))):
        with pytest.raises(kind, match=r"gt\[0\]: .*image_id"):
            ev.update([{**bare[0], "image_id": bad}], outputs[:1])
    assert ev.compute().to_dict() == want


# --- a run reads one geometry column, and both sides must have it --------------------


def test_a_side_without_the_column_its_geometry_reads_is_a_value_error():
    truth = hotcoco.Annotations(labels=[1], xyxy=[[0, 0, 2, 2]])
    output = Predictions(labels=[1], xyxy=[[0, 0, 2, 2]], scores=[0.5])
    mask = np.ones((1, 2, 2), dtype=bool)
    masked = Predictions(labels=[1], masks=mask, scores=[0.5])
    points = np.ones((1, 17, 3))

    def update(geometry, gt, pred):
        ev = detection.DetectionEval(geometry)
        ev.update(gt, pred)
        return ev.compute().metrics["AP"]

    with pytest.raises(ValueError, match=r"gt\[0\] has no boxes, which a box run reads"):
        update("box", [hotcoco.Annotations(labels=[1])], [output])
    with pytest.raises(ValueError, match=r"pred\[0\] has no boxes, which a box run reads"):
        update("box", [truth], [masked])
    # A box is not a mask: pycocotools' ``loadRes`` draws one from the other,
    # and the native types do not.
    with pytest.raises(ValueError, match=r"gt\[0\] has no masks, which a mask run reads"):
        update("mask", [truth], [masked])
    with pytest.raises(ValueError, match=r"pred\[0\] has no masks, which a mask run reads"):
        update("mask", [hotcoco.Annotations(labels=[1], masks=mask)], [output])
    with pytest.raises(ValueError, match=r"gt\[0\] has no keypoints, which a keypoints run reads"):
        update("keypoints", [truth], [Predictions(labels=[1], keypoints=points, scores=[0.5])])
    with pytest.raises(ValueError, match=r"pred\[1\] has no keypoints"):
        kp = hotcoco.Annotations(labels=[1], keypoints=points, xyxy=[[0, 0, 2, 2]], area=[4])
        update("keypoints", [kp, kp], [Predictions(labels=[1], keypoints=points, scores=[0.5]), output])
    # Dicts go by the same rule, in the same words.
    with pytest.raises(ValueError, match=r"gt\[0\] has no boxes, which a box run reads"):
        update("box", [{"labels": [1]}], [{"labels": [1], "boxes": [[0, 0, 2, 2]], "scores": [0.5]}])
    with pytest.raises(ValueError, match=r"pred\[0\] has no masks, which a mask run reads"):
        update("mask", [{"labels": [1], "masks": mask}], [{"labels": [1], "boxes": [[0, 0, 2, 2]], "scores": [0.5]}])

    # A Dataset and Predictions: the same rule for each side.
    images, cats = [{"id": 5, "width": 2, "height": 2}], [{"id": 1, "name": "one"}]
    boxed = {"id": 1, "image_id": 5, "category_id": 1, "bbox": [0, 0, 2, 2], "area": 4, "iscrowd": 0}
    with_boxes = Dataset.from_dict({"images": images, "categories": cats, "annotations": [boxed]})
    without = Dataset.from_dict(
        {"images": images, "categories": cats, "annotations": [{k: v for k, v in boxed.items() if k != "bbox"}]}
    )
    on_image = {"labels": [1], "scores": [0.5], "image_ids": [5]}
    with pytest.raises(ValueError, match="the predictions have no boxes, which a box run reads"):
        update("box", with_boxes, Predictions(**on_image))
    with pytest.raises(ValueError, match="the ground truth has no boxes, which a box run reads"):
        update("box", without, Predictions(**on_image, xyxy=[[0, 0, 2, 2]]))
    with pytest.raises(ValueError, match="the ground truth has no masks, which a mask run reads"):
        update("mask", with_boxes, Predictions(**on_image, masks=mask))
    with pytest.raises(ValueError, match="the predictions have no masks, which a mask run reads"):
        with_masks = {**boxed, "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]]}
        update(
            "mask",
            Dataset.from_dict({"images": images, "categories": cats, "annotations": [with_masks]}),
            Predictions(**on_image, xyxy=[[0, 0, 2, 2]]),
        )
    assert update("box", with_boxes, Predictions(**on_image, xyxy=[[0, 0, 2, 2]])) == pytest.approx(1.0)

    # A side with no rows needs no column.
    full = pytest.approx(1.0)
    assert update("box", [truth, hotcoco.Annotations(labels=[])], [output, Predictions(labels=[])]) == full
    assert update("box", [{"labels": [1], "boxes": [[0, 0, 2, 2]]}], [{"labels": []}]) == 0.0
    assert update("box", with_boxes, Predictions(labels=[], image_ids=[])) == 0.0
    no_objects = Dataset.from_dict({"images": images, "categories": cats, "annotations": []})
    ev = detection.DetectionEval("mask")
    ev.update(no_objects, Predictions(**on_image, masks=mask))
    assert ev.compute().metrics["AP"] is None


def test_predictions_with_no_rows_need_no_image_ids():
    gt, dets = box_case(64)
    ds = Dataset.from_dict(gt)
    for none in (Predictions.concat([]), Predictions(labels=[]), Predictions.from_records(dets)[:0]):
        ev = detection.DetectionEval("box")
        ev.update(ds, none)
        assert ev.compute().to_dict() == native_report(gt, []).to_dict()
    with pytest.raises(ValueError, match="the predictions have no image_ids"):
        detection.DetectionEval("box").update(ds, Predictions(labels=[1], xyxy=[[0, 0, 1, 1]], scores=[0.5]))


def test_constructor_arguments_are_value_errors_not_overflow_or_silence():
    with pytest.raises(ValueError, match="max_dets"):
        detection.DetectionEval("box", max_dets=[-1])
    with pytest.raises(ValueError, match="max_dets"):
        detection.DetectionEval("box", max_dets=[1.5])
    with pytest.raises(ValueError, match="max_dets"):
        detection.DetectionEval("box", max_dets=[2**70])
    assert detection.DetectionEval("box", max_dets=(1, np.int64(10), 100)).compute is not None
    twice = [{"id": 1, "name": "a"}, {"id": 1, "name": "b"}]
    with pytest.raises(ValueError, match="category id 1 appears more than once"):
        detection.DetectionEval("box", classes=twice)


# ---------------------------------------------------------------------------
# 1.6.1: what the adversarial review of the preview found
# ---------------------------------------------------------------------------


class _Tensor:
    """What ``numpy.asarray`` reads without being an array: a CPU tensor."""

    def __init__(self, values):
        self.array = np.asarray(values)

    def __array__(self, dtype=None, copy=None):
        return self.array


def test_the_types_take_whatever_a_dict_item_takes():
    """A column of ``Annotations`` or ``Predictions`` is read by the reader a
    dict item's values are: a tensor in one is a tensor in the other."""
    boxes, labels, scores, ids = [[0.0, 0.0, 5.0, 5.0], [1.0, 1.0, 4.0, 9.0]], [1, 2], [0.9, 0.4], [7, 7]
    area, crowd = [25.0, 24.0], [False, True]
    kps = np.arange(12.0).reshape(2, 2, 3)
    plain = hotcoco.Annotations(labels=labels, xyxy=boxes, image_ids=ids, area=area, crowd=crowd, keypoints=kps)
    tensors = hotcoco.Annotations(
        labels=_Tensor(labels),
        xyxy=_Tensor(boxes),
        image_ids=_Tensor(ids),
        area=_Tensor(area),
        crowd=_Tensor(crowd),
        keypoints=_Tensor(kps),
    )
    assert tensors.to_records() == plain.to_records()
    plain = Predictions(labels=labels, xywh=boxes, scores=scores, image_ids=ids)
    tensors = Predictions(labels=_Tensor(labels), xywh=_Tensor(boxes), scores=_Tensor(scores), image_ids=_Tensor(ids))
    assert tensors.to_records() == plain.to_records()
    with pytest.raises(TypeError, match="labels"):
        hotcoco.Annotations(labels=object())


def _one_mask_dataset(width=10, height=10, mask=(10, 10)):
    array = np.zeros((1, *mask), dtype=bool)
    array[0, 2:6, 2:6] = True
    return Dataset.from_dict(
        {
            "images": [{"id": 1, "width": width, "height": height}],
            "categories": [{"id": 1, "name": "a"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [2, 2, 4, 4],
                    "area": 16,
                    "iscrowd": 0,
                    "segmentation": hotcoco.Masks.from_arrays(array).to_rle()[0],
                }
            ],
        }
    )


def _mask_predictions(size, **columns):
    array = np.zeros((1, *size), dtype=bool)
    array[0, 2:6, 2:6] = True
    return Predictions(labels=[1], scores=[0.9], masks=array, **columns)


def test_a_mask_of_another_size_than_its_image_is_refused_on_every_path():
    """Two masks of different sizes have no IoU, so the run would score the
    prediction a false positive and say nothing."""
    gt = _one_mask_dataset()
    right, wrong = _mask_predictions((10, 10), image_ids=[1]), _mask_predictions((7, 7), image_ids=[1])
    ev = detection.DetectionEval("mask")
    ev.update(gt, right)
    assert ev.compute().metrics["AP"] == pytest.approx(1.0)
    # A Dataset and a Predictions.
    with pytest.raises(ValueError, match="prediction 0: its mask is 7 by 7 and image 1 is 10 by 10"):
        detection.DetectionEval("mask").update(gt, wrong)
    # The same predictions as records, as a results file gives them.
    with pytest.raises(ValueError, match="its mask is 7 by 7 and image 1 is 10 by 10"):
        detection.DetectionEval("mask").update(gt, Predictions.from_records(wrong.to_records()))
    # The list form, with the image's size given by its Image.
    with pytest.raises(ValueError, match=r"pred\[0\]: a mask is 7 by 7 and the image is 10 by 10"):
        detection.DetectionEval("mask").update([gt[0]], [_mask_predictions((7, 7))])
    # The ground truth's own mask is warned about: a file with one bad
    # annotation still evaluates, as it does with one unreadable mask.
    with pytest.warns(hotcoco.HotcocoWarning, match=r"1 ground-truth mask\(s\) are not the size of their image"):
        detection.DetectionEval("mask").update(_one_mask_dataset(width=20), _mask_predictions((10, 20), image_ids=[1]))
    # A box run reads no mask, and takes both.
    boxed = Predictions(labels=[1], scores=[0.9], image_ids=[1], xywh=[[2, 2, 4, 4]], masks=np.zeros((1, 7, 7), bool))
    detection.DetectionEval("box").update(gt, boxed)


@pytest.mark.parametrize(
    ("key", "read"),
    [
        ("crowd", "iscrowd"),
        ("xyxy", "boxes"),
        ("bbox", "boxes"),
        ("score", "scores"),
        ("label", "labels"),
        ("is_group_of", "group_of"),
    ],
)
def test_a_dict_key_spelled_as_a_column_is_refused_not_ignored(key, read):
    """``crowd`` for ``iscrowd`` used to be ignored with the unknown keys, and
    changed the number."""
    box = [[0.0, 0.0, 5.0, 5.0]]
    target = {"boxes": box, "labels": [1], key: [1]}
    output = {"boxes": box, "labels": [1], "scores": [0.9]}
    with pytest.raises(
        ValueError, match=rf"gt\[0\]: key '{key}' is not read from a dict item, which spells it '{read}'"
    ):
        detection.DetectionEval("box").update([target], [output])
    # A key that is no column's other spelling is still ignored.
    detection.DetectionEval("box").update([{"boxes": box, "labels": [1], "orig_size": [5, 5]}], [output])


def test_a_warning_on_the_native_path_names_no_method_of_the_shim():
    gt = _one_mask_dataset()
    stray = Predictions(labels=[1], scores=[0.9], image_ids=[77], xyxy=[[0, 0, 5, 5]])
    with pytest.warns(hotcoco.HotcocoWarning) as caught:
        detection.DetectionEval("box").update(gt, stray)
    assert caught and all("load_res" not in str(w.message) for w in caught)
    assert any("image_id 77" in str(w.message) for w in caught)


# --- Open Images ------------------------------------------------------------------


def open_images_case(seed):
    """Classes under classes, one under a group that is no class, and group-of boxes."""
    gt, dets = box_case(seed)
    above = {1: "c5", 2: "c5", 5: "c6", 4: "group"}
    gt["categories"] = [{**c, "supercategory": above.get(c["id"], "")} for c in gt["categories"]]
    for ann in gt["annotations"]:
        ann["is_group_of"] = ann["id"] % 5 == 0
    # Copies of a detection are ranked as they are fed, so in image order.
    return gt, sorted(dets, key=lambda d: d["image_id"])


def legacy_scores(ev):
    """The metrics and per-class rows of a run ``COCOeval``, with its -1 for
    "not computed" read as None."""

    def read(row):
        return {name: None if value == -1.0 else value for name, value in row.items()}

    report = ev.report()
    return read(report["metrics"]), {name: read(row) for name, row in report["per_class"].items()}


def open_images_run(gt, dets, expand_dt=False, hierarchy=None):
    coco = COCO(copy.deepcopy(gt))
    ev = COCOeval(coco, coco.loadRes(copy.deepcopy(dets)), "bbox", oid_style=True, hierarchy=hierarchy)
    ev.params.expand_dt = expand_dt
    ev.evaluate()
    ev.accumulate()
    ev.summary_lines()
    return ev


@pytest.mark.parametrize("how", ["whole", "datasets", "types", "dicts", "pickled", "merged"])
@pytest.mark.parametrize("expand_dt", [False, True])
@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
def test_open_images_is_cocoeval_in_oid_mode(expand_dt, how):
    gt, dets = open_images_case(90)
    classes = Dataset.from_dict(gt).classes

    def fresh():
        return detection.DetectionEval("box", protocol="openimages", classes=classes, expand_dt=expand_dt)

    ev = fresh()
    if how == "whole":
        ev = detection.DetectionEval("box", protocol="openimages", expand_dt=expand_dt)
        ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    elif how in ("types", "dicts"):
        fed_in_batches(ev, *per_image(gt, dets, how), 4)
    else:
        for part in batches(gt, dets, CHUNKS):
            shard = fresh() if how == "merged" else ev
            shard.update(*part)
            if how == "merged":
                ev.merge(pickle.loads(pickle.dumps(shard)))
    if how == "pickled":
        ev = pickle.loads(pickle.dumps(ev))

    want = open_images_run(gt, dets, expand_dt)
    report = ev.compute()
    assert (report.metrics, report.per_class) == legacy_scores(want)
    assert report.deviations == want.results()["reference_deviations"]
    assert {"c5", "c6", "group"} <= set(report.per_class)
    assert report.metrics["AP"] != open_images_run(gt, dets, not expand_dt).stats[0]
    assert (ev.protocol, ev.classes) == ("openimages", classes)
    if how == "whole":
        assert ev.f_scores()["F1_50"] == want.f_scores()["F1_50"] and ev.f_scores()["F1_75"] is None
        assert ev.calibration() == want.calibration()
        assert plain(ev.confusion_matrix()) == plain(want.confusion_matrix())
        assert ev.tide_errors() == want.tide_errors()


@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
def test_open_images_reads_the_class_tree_from_the_classes(tmp_path):
    """A hierarchy file added to the class list is that file's ``Hierarchy``,
    a class with two parents included."""
    gt, dets = box_case(91)
    tree = {
        "LabelName": "/m/0",
        "Subcategory": [
            {"LabelName": "/m/5", "Subcategory": [{"LabelName": "/m/1"}, {"LabelName": "/m/2"}]},
            {"LabelName": "/m/6", "Subcategory": [{"LabelName": "/m/1"}, {"LabelName": "/m/9"}]},
        ],
    }
    path, names = tmp_path / "tree.json", tmp_path / "names.csv"
    path.write_text(json.dumps(tree))
    names.write_text("".join(f"/m/{c},c{c}\n" for c in range(1, 7)))
    hierarchy = hotcoco.Hierarchy.from_file(str(path), label_to_id={f"/m/{c}": c for c in range(1, 7)})
    want = legacy_scores(open_images_run(gt, dets, hierarchy=hierarchy))

    data = Dataset.from_dict(gt)
    classes = data.classes.with_oid_hierarchy(path, names)
    assert classes[1].parents == ["c5", "c6"] and classes[5].parents == []
    ev = detection.DetectionEval("box", protocol="openimages", classes=classes)
    ev.update(data, Predictions.from_records(dets))
    report = ev.compute()
    assert (report.metrics, report.per_class) == want
    assert detection.DetectionEval("box", protocol="openimages", classes=ev.classes).classes[1].parents == ["c5", "c6"]

    flat = detection.DetectionEval("box", protocol="openimages", classes=data.classes)
    flat.update(data, Predictions.from_records(dets))
    assert flat.compute().metrics["AP"] != report.metrics["AP"]
    with pytest.raises(ValueError, match="hierarchy"):
        flat.merge(ev)


# --- A skeleton of its own ------------------------------------------------------------


def keypoint_case(seed, k):
    """Poses of ``k`` keypoints, and predictions that are the poses moved a little."""
    rng = np.random.default_rng(seed)
    images = [{"id": i, "width": 640, "height": 480} for i in range(1, 9)]
    annotations, dets = [], []
    for _ in range(40):
        img, (x, y), size = int(rng.integers(1, 9)), rng.uniform(0, 200, 2), rng.uniform(40, 200)
        points = np.column_stack([rng.uniform(x, x + size, k), rng.uniform(y, y + size, k), rng.integers(0, 3, k)])
        shown = int((points[:, 2] > 0).sum())
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": img,
                "category_id": 1,
                "bbox": [float(x), float(y), float(size), float(size)],
                "area": float(size * size),
                "iscrowd": 0,
                "num_keypoints": shown,
                "keypoints": points.ravel().tolist(),
            }
        )
        moved = points + np.column_stack([rng.normal(0, size / 15, (k, 2)), np.zeros(k)])
        dets.append(
            {"image_id": img, "category_id": 1, "keypoints": moved.ravel().tolist(), "score": float(rng.random())}
        )
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "hand"}]}, dets


@pytest.mark.parametrize("spell", [list, tuple, np.array])
@pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")
def test_a_skeleton_with_its_own_sigmas_is_pycocotools(spell):
    gt, dets = keypoint_case(92, 5)
    sigmas = [0.02, 0.05, 0.1, 0.05, 0.2]
    pycoco = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval as PyEval

    with contextlib.redirect_stdout(io.StringIO()):
        py_gt = pycoco.COCO()
        py_gt.dataset = copy.deepcopy(gt)
        py_gt.createIndex()
        py = PyEval(py_gt, py_gt.loadRes(copy.deepcopy(dets)), "keypoints")
        py.params.kpt_oks_sigmas = np.array(sigmas)
        py.evaluate()
        py.accumulate()
        py.summarize()
    report = native_report(gt, dets, "keypoints", kpt_oks_sigmas=spell(sigmas))
    names = ["AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl"]
    assert report.metrics == pytest.approx(dict(zip(names, py.stats)), abs=1e-12) and 0 < py.stats[0] < 1
    assert any("sigmas" in line for line in report.deviations)
    assert report.metrics != native_report(gt, dets, "keypoints", kpt_oks_sigmas=sigmas[::-1]).metrics


def test_a_run_whose_sigmas_are_another_skeletons_is_refused():
    """COCO's 17 sigmas over 5 keypoints used to give a number."""
    gt, dets = keypoint_case(93, 5)
    ev = detection.DetectionEval("keypoints")
    said = r"the ground truth has an object with 5 keypoint\(s\), and kpt_oks_sigmas has 17"
    with pytest.raises(ValueError, match=said):
        ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    item = {"labels": [1], "boxes": [[0, 0, 9, 9]], "keypoints": np.ones((1, 17, 3))}
    with pytest.raises(ValueError, match=r"pred\[0\] has an object with 5"):
        ev.update([item], [{**item, "scores": [0.5], "keypoints": np.ones((1, 5, 3))}])
    with pytest.raises(RuntimeError, match="update"):
        ev.compute()


# --- The analyses ---------------------------------------------------------------


def plain(value):
    """``value`` with its arrays as lists, so that ``==`` compares the whole."""
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in value.items()}


def batch_run(gt, dets, geometry="box", **kwargs):
    """``COCOeval`` over the records, run."""
    coco = COCO(copy.deepcopy(gt))
    iou_type = {"box": "bbox", "mask": "segm"}[geometry]
    ev = COCOeval(coco, coco.loadRes(copy.deepcopy(dets)), iou_type, **kwargs)
    ev.evaluate()
    ev.accumulate()
    ev.summary_lines()
    return ev


def analyses(ev):
    """Every analysis both evaluators have under one name, at its defaults and
    away from them."""
    return {
        "calibration": ev.calibration(),
        "calibration, 5 bins": ev.calibration(n_bins=5, iou_threshold=0.75),
        "f_scores": ev.f_scores(),
        "f_scores, 0.5": ev.f_scores(beta=0.5),
        "confusion": plain(ev.confusion_matrix()),
        "confusion, 0.7": plain(ev.confusion_matrix(iou_thr=0.7, max_det=3, min_score=0.3)),
        "tide": ev.tide_errors(),
        "tide, 0.6": ev.tide_errors(pos_thr=0.6, bg_thr=0.2),
        "diagnostics": ev.image_diagnostics(),
        "diagnostics, 0.75": ev.image_diagnostics(iou_thr=0.75, score_thr=0.2),
    }


@pytest.mark.parametrize("how", ["whole", "datasets", "images", "pickled", "merged"])
@pytest.mark.parametrize("geometry", ["box", "mask"])
def test_the_analyses_are_cocoevals(geometry, how):
    gt, dets = box_case(80) if geometry == "box" else mask_case(81)
    # A detection's id is its row, so the records go in the order fed.
    dets.sort(key=lambda d: d["image_id"])
    ids = [i["id"] for i in gt["images"]]
    chunks = [set(ids[:5]), set(ids[5:9]), set(ids[9:])]
    classes = Dataset.from_dict(gt).classes

    def fresh(keep_inputs=True):
        return detection.DetectionEval(geometry, classes=classes, keep_inputs=keep_inputs)

    ev = fresh(keep_inputs=how != "whole")
    if how == "whole":
        ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    elif how == "images":
        fed_in_batches(ev, *per_image(gt, dets, "dicts", geometry), 4)
    else:
        for part in batches(gt, dets, chunks):
            shard = fresh() if how == "merged" else ev
            shard.update(*part)
            if how == "merged":
                ev.merge(pickle.loads(pickle.dumps(shard)))
    if how == "pickled":
        ev = pickle.loads(pickle.dumps(ev))

    got, want = analyses(ev), analyses(batch_run(gt, dets, geometry))
    assert want["diagnostics"]["label_errors"] and want["tide"]["counts"]["Bkg"]
    for name in want:
        assert got[name] == want[name], name


def test_a_loop_says_at_once_that_an_analysis_needs_its_inputs():
    """After one batch as after the last, so a short trial run fails too."""
    gt, dets = box_case(82)
    ev = detection.DetectionEval("box", classes=Dataset.from_dict(gt).classes)
    fed_in_batches(ev, *per_image(gt, dets, "dicts"), 30)
    for call in (ev.confusion_matrix, ev.tide_errors, ev.image_diagnostics):
        with pytest.raises(RuntimeError, match="keep_inputs"):
            call()
    assert ev.calibration()["num_detections"] and ev.f_scores()["F1"]

    whole = detection.DetectionEval("box")
    whole.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    assert whole.confusion_matrix()["matrix"].sum()
    with pytest.raises(RuntimeError, match="keep_inputs"):
        pickle.loads(pickle.dumps(whole)).confusion_matrix()
    with pytest.raises(ValueError, match="keep_inputs"):
        whole.merge(detection.DetectionEval("box", keep_inputs=True))
    whole.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    with pytest.raises(RuntimeError, match="keep_inputs"):
        whole.confusion_matrix()


@pytest.mark.parametrize("spell", [list, set, tuple, np.array, iter])
def test_a_slice_is_the_run_over_its_images(spell):
    gt, dets = box_case(83)
    ev = detection.DetectionEval("box")
    ds, pred = Dataset.from_dict(gt), Predictions.from_records(dets)
    ev.update(ds, pred)
    slices = {"late": list(range(16, 31)), "early": list(range(1, 21))}
    reports = ev.slice_by({name: spell(ids) for name, ids in slices.items()})
    assert list(reports) == ["late", "early"]
    for name, ids in slices.items():
        alone = detection.DetectionEval("box", classes=ds.classes)
        alone.update(ds.filter(image_ids=ids), pred.filter(image_ids=ids))
        assert type(reports[name]) is hotcoco.Report
        assert reports[name].to_dict() == alone.compute().to_dict()
    assert reports["late"].metrics != reports["early"].metrics
    assert ev.slice_by({}) == {}
    assert list(ev.slice_by(types.MappingProxyType(slices))) == ["late", "early"]


def test_a_slice_names_what_is_wrong_with_it():
    gt, dets = box_case(84)
    ev = detection.DetectionEval("box", iou_thrs=[0.5])
    ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    with pytest.raises(KeyError, match=r"night.*99"):
        ev.slice_by({"day": [1], "night": [2, 99]})
    with pytest.raises(ValueError, match="night"):
        ev.slice_by({"night": [-1]})
    for bad, match in (([1, 2], "dict"), (lambda image: "day", "dict"), ({1: [1]}, "str"), ({"day": "1"}, "day")):
        with pytest.raises(TypeError, match=match):
            ev.slice_by(bad)  # type: ignore[arg-type]
    # The deviation is the configuration's, so it is said once.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reports = ev.slice_by({"a": [1], "b": [2]})
    assert [w.category for w in caught] == [hotcoco.ReferenceDeviationWarning]
    assert all(report.deviations for report in reports.values())
    # Not computed is None, never -1.
    assert ev.f_scores()["F1_75"] is None


def test_compare_takes_two_of_either_evaluator():
    gt, dets = box_case(85)
    for ann in gt["annotations"]:
        ann["area"] = 5000.0
    other = random_detections(gt, 86)

    def native(dets):
        ev = detection.DetectionEval("box", classes=gt["categories"])
        ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
        return ev

    old = hotcoco.compare(batch_run(gt, dets), batch_run(gt, other), n_bootstrap=20)
    new = detection.compare(native(dets), native(other), n_bootstrap=20)
    assert list(new) == list(old)
    assert old["metrics_a"]["APs"] == -1.0 and old["deltas"]["APs"] == 0.0
    for side in ("metrics_a", "metrics_b"):
        assert new[side] == {k: None if v == -1.0 else v for k, v in old[side].items()}
    for table in ("deltas", "ci"):
        assert new[table]["APs"] is None
        assert {k: v for k, v in new[table].items() if v is not None} == {
            k: v for k, v in old[table].items() if old["metrics_a"][k] != -1.0
        }
    assert new["deltas"]["AP"] != 0.0
    assert new["per_category"] == old["per_category"]
    assert (new["num_images"], new["n_bootstrap"]) == (30, 20)
    assert detection.compare(native(dets), native(other))["ci"] is None

    pytest.importorskip("matplotlib").use("Agg")
    from hotcoco import plot

    for draw in (plot.comparison_bar, plot.category_deltas):
        bars = [[(p.get_width(), p.get_height()) for p in draw(result)[1].patches] for result in (old, new)]
        assert bars[0] == bars[1] != []
    one_sided = [{"cat_name": "a", "delta": None}, {"cat_name": "b", "delta": 0.1}]
    assert len(plot.category_deltas({"per_category": one_sided})[1].patches) == 1

    for a, b in ((native(dets), batch_run(gt, dets)), (native(dets), None), ("a", "b")):
        with pytest.raises(TypeError, match="two DetectionEval or two COCOeval"):
            detection.compare(a, b)  # type: ignore[call-overload]
    with pytest.raises(RuntimeError, match="baseline"):
        detection.compare(detection.DetectionEval("box"), native(dets))
    with pytest.raises(ValueError, match="iou_thrs"):
        detection.compare(native(dets), _fed(gt, dets, iou_thrs=[0.5]))


def _fed(gt, dets, **kwargs):
    ev = detection.DetectionEval("box", classes=gt["categories"], **kwargs)
    ev.update(Dataset.from_dict(gt), Predictions.from_records(dets))
    return ev


def test_an_evaluator_that_pools_its_classes_has_no_tide_errors():
    gt, dets = box_case(87)
    with pytest.raises(ValueError, match="use_cats"):
        _fed(gt, dets, use_cats=False).tide_errors()
