"""A polygon read from a JSON file waits as text until it is used.

Every reader must see the same coordinates as the same dataset passed as a
dict, whose polygons are read at once: the dict, ``loadAnns``, ``annToRLE``,
``save``, pickle, a CVAT export, ``loadRes``, and an evaluation.
"""

import json
import pickle

import hotcoco
import numpy as np
import pytest
from hotcoco import COCO, COCOeval

# Deferred spellings and ones read at load: an exponent, 16 digits, spaces.
POLYGONS = [
    [[10, 10, 40, 10, 40, 40, 10, 40]],
    [[-0.5, 2.25, 30.125, 2, 30, 30.75, 0, 30], [50, 50, 60, 50, 60, 60]],
    [[1e1, 10, 4e1, 10, 40, 40]],
    [[12.345678901234567, 5, 30, 5, 30, 25]],
    [[123456789012345, 1, 2, 3, 4, 5]],
]
TEXTS = [json.dumps(p, separators=(",", ":")) for p in POLYGONS[:2]] + [
    "[[1e1,10,4e1,10,40,40]]",
    "[[12.345678901234567,5,30,5,30,25]]",
    "[ [ 123456789012345 , 1 , 2 , 3 , 4 , 5 ] ]",
]


def dataset():
    return {
        "images": [{"id": 1, "width": 80, "height": 70, "file_name": "a.jpg"}],
        "categories": [{"id": 1, "name": "a"}],
        "annotations": [
            {
                "id": i + 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": p,
                "area": 100.0,
                "bbox": [10, 10, 30, 30],
                "iscrowd": 0,
            }
            for i, p in enumerate(POLYGONS)
        ],
    }


@pytest.fixture
def pair(tmp_path):
    """The same dataset from a file, its polygons spelled as `TEXTS`, and as a dict."""
    d = dataset()
    text = json.dumps({**d, "annotations": [{**a, "segmentation": "@"} for a in d["annotations"]]})
    for t in TEXTS:
        text = text.replace('"@"', t, 1)
    path = tmp_path / "gt.json"
    path.write_text(text)
    return COCO(str(path)), COCO(dataset()), path


def test_dataset_dict_and_load_anns(pair):
    from_file, from_dict, _ = pair
    assert from_file.dataset["annotations"] == from_dict.dataset["annotations"]
    ids = from_file.getAnnIds()
    assert from_file.loadAnns(ids) == from_dict.loadAnns(ids)
    assert [a["segmentation"] for a in from_file.loadAnns(ids)] == POLYGONS


def test_masks(pair):
    from_file, from_dict, _ = pair
    for a, b in zip(from_file.loadAnns(from_file.getAnnIds()), from_dict.loadAnns(from_dict.getAnnIds())):
        assert from_file.annToRLE(a) == from_dict.annToRLE(b)
        assert np.array_equal(from_file.annToMask(a), from_dict.annToMask(b))


def test_save_and_pickle(pair, tmp_path):
    from_file, _, _ = pair
    out = tmp_path / "saved.json"
    from_file.save(str(out))
    assert [a["segmentation"] for a in json.loads(out.read_text())["annotations"]] == POLYGONS
    again = pickle.loads(pickle.dumps(from_file))
    assert again.loadAnns(again.getAnnIds()) == from_file.loadAnns(from_file.getAnnIds())


def test_cvat_export(pair, tmp_path):
    from_file, from_dict, _ = pair
    a, b = tmp_path / "a.xml", tmp_path / "b.xml"
    from_file.to_cvat(str(a))
    from_dict.to_cvat(str(b))
    assert a.read_text() == b.read_text()


def test_results_and_evaluation(pair, tmp_path):
    from_file, from_dict, _ = pair
    results = [
        {"image_id": 1, "category_id": 1, "segmentation": "@", "score": 0.9 - i / 10} for i in range(len(POLYGONS))
    ]
    text = json.dumps(results)
    for t in TEXTS:
        text = text.replace('"@"', t, 1)
    path = tmp_path / "dt.json"
    path.write_text(text)
    dt_file = from_file.loadRes(str(path))
    dt_dict = from_dict.loadRes([{**r, "segmentation": p} for r, p in zip(results, POLYGONS)])
    assert dt_file.loadAnns(dt_file.getAnnIds()) == dt_dict.loadAnns(dt_dict.getAnnIds())
    stats = []
    for gt, dt in ((from_file, dt_file), (from_dict, dt_dict)):
        e = COCOeval(gt, dt, "segm")
        e.evaluate()
        e.accumulate()
        e.summarize()
        stats.append(list(e.stats))
    assert stats[0] == stats[1]


def test_native_dataset(pair):
    _, from_dict, path = pair
    native = hotcoco.Dataset.load(str(path))
    assert [a["segmentation"] for a in native.to_dict()["annotations"]] == POLYGONS
