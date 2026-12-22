"""Open Images parity: hotcoco `oid_style=True` vs the TensorFlow reference.

Compares hotcoco against frozen output from the TF Object Detection API's
`OpenImagesDetectionEvaluator(group_of_weight=1.0)` — the Open Images Challenge
detection metric.

The fixture is checked in (`fixtures/oid_tf_expected.json`), so this needs no
network and no TensorFlow. Regenerate it with `just gen-oid-fixtures`.

Both mAP and per-class AP are compared. Per-class matters on its own: two
categories whose APs are swapped leave the mean identical, which is the same
argument `test_adversarial.py` makes for diffing per-detection decisions rather
than only metrics.

What this does and does not cover
---------------------------------
Covered: group-of absorption (one TP per group-of box, surplus detections ignored,
undetected group-of box is a miss), IoA as the containment measure, VOC 2010
all-points AP, and the classes a box expands to under a class hierarchy file.

Not covered: the non-exhaustive image-level-label rule, the Challenge's third
mechanism, which hotcoco does not implement — the oracle is generated with the
evaluator that omits it, so this comparison says nothing about it.

A mismatch is not automatically a hotcoco bug. It can mean the reference moved;
check `reference` in the fixture file before assuming.

    uv run pytest tests/test_parity_oid.py -v
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from gen_oid_fixtures import MIN_DISCRIMINATING
from helpers import FIXTURES_DIR, suppress_output
from hotcoco import COCO, COCOeval, Dataset, Hierarchy, Predictions, detection

# Every Open Images run warns that the Challenge's image-level-label rule is
# unimplemented. The numbers are what this file checks.
pytestmark = pytest.mark.filterwarnings("ignore::hotcoco.ReferenceDeviationWarning")

FIXTURES = FIXTURES_DIR / "oid_tf_expected.json"
TOL = 1e-9

_DATA = json.loads(FIXTURES.read_text())
CASES = _DATA["cases"]


def hotcoco_aps(case) -> tuple[float, dict[str, float]]:
    """Return (mAP, {category_id: AP}) for one case."""
    gt = COCO(
        {
            "images": [{"id": 1, "width": 800, "height": 800, "file_name": "a.jpg"}],
            "annotations": case["annotations"],
            "categories": case["categories"],
        }
    )
    dt = gt.load_res(case["detections"])
    hierarchy = None
    if "tree" in case:
        label_to_id = {c["name"]: c["id"] for c in case["categories"]}
        hierarchy = Hierarchy.from_dict(json.loads(case["tree"]), label_to_id=label_to_id)
    ev = COCOeval(gt, dt, "bbox", oid_style=True, hierarchy=hierarchy)
    # Every OID run prints its `Provenance::Extension` deviation to fd 2. That is
    # correct — and is exactly the gap this test narrows — but one copy per case
    # would bury the result seventy times over.
    with suppress_output():
        ev.run()

    # `per_class` is keyed by category *name*; the fixture is keyed by id, since
    # that is what the TF result keys carry. Map through the case's own category
    # list rather than assuming the `c{i}` convention a second time.
    by_name = ev.results(per_class=True).get("per_class", {})
    per_class = {str(c["id"]): by_name.get(c["name"]) for c in case["categories"]}
    return float(ev.stats[0]), per_class


def native_aps(case, tmp_path) -> tuple[float | None, dict[str, float | None]]:
    """``hotcoco_aps`` through ``DetectionEval``, the tree read from the class list."""
    gt = Dataset.from_dict(
        {
            "images": [{"id": 1, "width": 800, "height": 800, "file_name": "a.jpg"}],
            "annotations": case["annotations"],
            "categories": case["categories"],
        }
    )
    classes = gt.classes
    if "tree" in case:
        path = tmp_path / "hierarchy.json"
        path.write_text(case["tree"])
        classes = classes.with_oid_hierarchy(path)
    ev = detection.DetectionEval("box", protocol="openimages", classes=classes)
    ev.update(gt, Predictions.from_records(case["detections"]))
    report = ev.compute()
    per_class = {str(c["id"]): report.per_class.get(c["name"], {}).get("AP") for c in case["categories"]}
    return report.metrics["AP"], per_class


def per_class_mismatches(expected: dict, got: dict) -> list[str]:
    """Per-category disagreements, as human-readable strings.

    `None` on the reference side means TF returned NaN — a category with no ground
    truth, which it excludes from the mean. hotcoco reports its `-1.0` "not
    computed" sentinel for the same case, so the two agree by *both* declining to
    score it; anything else is a real disagreement about whether a category is
    evaluable.
    """
    out = []
    for cid, exp in expected.items():
        g = got.get(cid)
        if exp is None:
            if g is not None and g >= 0.0:
                out.append(f"c{cid}: reference has no AP, hotcoco reports {g:.6f}")
        elif g is None or g < 0.0:
            out.append(f"c{cid}: reference {exp:.6f}, hotcoco reports nothing")
        elif abs(g - exp) > TOL:
            out.append(f"c{cid}: ref={exp:.6f} got={g:.6f} diff={abs(g - exp):.3e}")
    return out


def test_fixture_set_discriminates():
    """A corpus that is all 0.0/1.0 agrees with a stub implementation.

    The floor is `gen_oid_fixtures.MIN_DISCRIMINATING`, imported rather than
    restated: asserting it here as well means a regenerated corpus cannot quietly
    weaken the consumer, and there is one number to change if the bar moves.
    """
    discriminating = sum(1 for c in CASES if 0.0 < c["expected"]["mAP"] < 1.0)
    assert discriminating >= len(CASES) * MIN_DISCRIMINATING, (
        f"{discriminating}/{len(CASES)} cases score strictly between 0 and 1; the set is mostly saturated"
    )


@pytest.mark.parametrize("api", ["COCOeval", "DetectionEval"])
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_map_and_per_class_ap_match_tf(case, api, tmp_path):
    expected = case["expected"]
    got_map, got_per_class = hotcoco_aps(case) if api == "COCOeval" else native_aps(case, tmp_path)

    why = []
    diff = abs(got_map - expected["mAP"])
    if diff > TOL:
        why.append(f"mAP ref={expected['mAP']:.6f} got={got_map:.6f} diff={diff:.3e}")
    why += per_class_mismatches(expected["per_class"], got_per_class)
    assert not why, f"{case['name']} diverges from {_DATA['reference']['evaluator']}:\n  " + "\n  ".join(why)


HIERARCHIES = _DATA["hierarchies"]


def test_hierarchies_have_shared_classes():
    """A class listed under two parents is what tells the reference's rule from
    "the last parent wins", which hotcoco applied until 1.8."""
    shared = [h for h in HIERARCHIES if h["tree"].count("LabelName") > len(h["expected"]) + 1]
    assert len(shared) >= len(HIERARCHIES) / 2


@pytest.mark.parametrize("case", HIERARCHIES, ids=[h["name"] for h in HIERARCHIES])
@pytest.mark.parametrize("known", ["every class", "one class"])
def test_a_box_expands_to_the_classes_tf_expands_it_to(case, known, tmp_path):
    path = tmp_path / "hierarchy.json"
    path.write_text(case["tree"])
    ids = {label: i for i, label in enumerate(case["expected"], start=1)}
    for label, above in case["expected"].items():
        above = above.split()
        # With one class known, those above it have ids made for them. The
        # outermost node of the file has none: it is not a class.
        label_to_id = ids if known == "every class" else {label: ids[label]}
        first, *rest = Hierarchy.from_file(str(path), label_to_id=label_to_id).ancestors(ids[label])
        assert first == ids[label]
        assert len(set(rest)) == len(rest) == len(above), label
        if known == "every class":
            assert set(rest) == {ids[a] for a in above}, label
        records = [{"id": id, "name": name} for name, id in label_to_id.items()]
        classes = Dataset.from_dict({"categories": records}).classes.with_oid_hierarchy(path)
        assert sorted(classes[ids[label]].ancestors) == sorted(above), label


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([header, *rows])


@pytest.mark.parametrize("sized", [False, True], ids=["fractions", "pixels"])
@pytest.mark.parametrize("expand_dt", [False, True])
def test_the_csv_files_score_the_same_read_apart(tmp_path, sized, expand_dt):
    """``Predictions.from_oid`` never sees the ground truth, and ``load_res_oid`` reads its
    ids there: both give one run, also when the tree is found by label alone."""
    rng = np.random.default_rng(3)
    images = {f"{i:016x}": (int(rng.integers(30, 90)), int(rng.integers(30, 90))) for i in range(12)}
    names = {"/m/dog": "Dog", "/m/cat": "Cat, still", "/m/tea": "Tea", "/m/pet": "Pet"}
    animal = {"LabelName": "/m/pet", "Subcategory": [{"LabelName": "/m/dog"}, {"LabelName": "/m/cat"}]}
    tree = {"LabelName": "/m/0", "Subcategory": [animal, {"LabelName": "/m/tea"}]}
    corners = ["XMin", "XMax", "YMin", "YMax"]
    gt_rows, dt_rows = [], []
    for _ in range(90):
        image, label = rng.choice(list(images)), rng.choice(list(names))
        x, y = rng.uniform(0, 0.6, 2)
        w, h = rng.uniform(0.1, 0.4, 2)
        gt_rows.append([image, label, x, x + w, y, y + h, int(rng.random() < 0.2)])
        if rng.random() < 0.8:
            x, y = [x, y] + rng.normal(0, 0.03, 2)
            label = label if rng.random() < 0.8 else rng.choice(list(names))
            # A repeated score is a tie, which the order of the rows breaks.
            dt_rows.append([y + h, round(rng.random(), 1), label, x, x + w, y, image])
    paths = {name: tmp_path / f"{name}.csv" for name in ("gt", "dt", "names")}
    write_csv(paths["gt"], ["ImageID", "LabelName", *corners, "IsGroupOf"], gt_rows)
    write_csv(paths["dt"], ["YMax", "Score", "LabelName", "XMin", "XMax", "YMin", "ImageID"], dt_rows)
    write_csv(paths["names"], ["LabelName", "DisplayName"], names.items())
    (tmp_path / "tree.json").write_text(json.dumps(tree))
    folder = None
    if sized:
        pillow = pytest.importorskip("PIL.Image")
        folder = tmp_path / "images"
        folder.mkdir()
        for image, size in images.items():
            pillow.new("RGB", size).save(folder / f"{image}.jpg")

    coco = COCO.from_oid(str(paths["gt"]), str(paths["names"]), images_dir=folder and str(folder))
    to_id = {
        label: cat["id"] for label, name in names.items() for cat in coco.dataset["categories"] if cat["name"] == name
    }
    ev = COCOeval(
        coco,
        coco.load_res_oid(str(paths["dt"]), str(paths["names"])),
        "bbox",
        oid_style=True,
        hierarchy=Hierarchy.from_dict(tree, label_to_id=to_id),
    )
    ev.params.expand_dt = expand_dt
    with suppress_output():
        ev.run()

    gt = Dataset.from_oid(paths["gt"], paths["names"], images_dir=folder)
    pred = Predictions.from_oid(paths["dt"], images_dir=folder)
    classes = gt.classes.with_oid_hierarchy(tmp_path / "tree.json")
    native = detection.DetectionEval("box", protocol="openimages", classes=classes, expand_dt=expand_dt)
    native.update(gt, pred)
    report = native.compute()
    want = ev.results(per_class=True)
    assert 0.1 < want["metrics"]["AP"] < 0.9
    assert report.metrics["AP"] == want["metrics"]["AP"]
    assert {name: values["AP"] for name, values in report.per_class.items()} == want["per_class"]
