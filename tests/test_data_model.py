"""The data model: ``Masks``, ``Class``, ``Classes``, ``Annotations``,
``Predictions``, ``Image``, and ``Dataset``.

Every class follows one notation, and this file holds each to it:

- An attribute reads. An array handed back is a new one, so editing it changes
  nothing.
- Brackets take a position or a slice. A boolean array, a bool, or anything
  else in brackets is a ``TypeError``.
- Every condition goes through ``filter``: a keyword that is a column's name, a
  boolean array, or a function, alone or together.
- Each class is immutable and pickles.

``tests/test_native_detection.py`` holds the evaluator that reads these to
``COCOeval``'s numbers, and ``tests/test_array_spellings.py`` holds every array
argument to one answer in every dtype and layout.
"""

from __future__ import annotations

import copy
import json
import pickle
import warnings

import hotcoco
import numpy as np
import pytest
from hotcoco import Annotations, Class, Classes, Dataset, DatasetWarning, Image, Masks, Predictions, Sequence, mask

H, W = 48, 64

# Annotation 2's mask: a 10 by 20 block, as the compressed RLE a file holds.
BLOCK = np.zeros((H, W), dtype=bool)
BLOCK[5:15, 30:50] = True
BLOCK_RLE = {"size": [H, W], "counts": mask.encode(np.asfortranarray(BLOCK.astype(np.uint8)))["counts"].decode()}

DATA = {
    "images": [
        {
            "id": 10,
            "file_name": "a.jpg",
            "width": W,
            "height": H,
            "license": 3,
            "coco_url": "http://example.com/a.jpg",
            "flickr_url": "http://flickr.example/a",
            "date_captured": "2020-01-02",
            "split": "val",
        },
        {
            "id": 20,
            "file_name": "b.jpg",
            "width": W,
            "height": H,
            "neg_category_ids": [3],
            "not_exhaustive_category_ids": [2],
        },
        {"id": 30},  # no size, no file name, no objects
    ],
    "categories": [
        {"id": 1, "name": "person", "supercategory": "person", "keypoints": ["nose", "tail"], "skeleton": [[1, 2]]},
        {"id": 2, "name": "cat", "supercategory": "animal", "frequency": "r", "synset": "cat.n.01"},
        {"id": 3, "name": "dog", "supercategory": "animal", "frequency": "f", "isthing": 1, "color": "brown"},
    ],
    "annotations": [
        {
            "id": 101,
            "image_id": 10,
            "category_id": 1,
            "bbox": [10.0, 20.0, 30.0, 16.0],
            "area": 480.0,
            "iscrowd": 0,
            "segmentation": [[10.0, 20.0, 40.0, 20.0, 40.0, 36.0, 10.0, 36.0]],
            "keypoints": [12.0, 22.0, 2.0, 30.0, 30.0, 1.0],
            "num_keypoints": 2,
        },
        {
            "id": 102,
            "image_id": 10,
            "category_id": 2,
            "bbox": [30.0, 5.0, 20.0, 10.0],
            "area": 200.0,
            "iscrowd": 1,
            "segmentation": BLOCK_RLE,
        },
        {"id": 103, "image_id": 20, "category_id": 3, "bbox": [0.0, 0.0, 8.0, 4.0], "area": 32.0, "iscrowd": 0},
        {"id": 104, "image_id": 20, "category_id": 2, "iscrowd": 0, "note": "no box, no area"},
    ],
}


@pytest.fixture
def gt():
    return Dataset.from_dict(copy.deepcopy(DATA))


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def cxcywh(b):
    return [b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]]


def roundtrip(obj):
    return pickle.loads(pickle.dumps(obj))


# Everything that is not a position or a slice. `1.0` and `"1"` are what an id
# looks like when it is not an int; an int is always a position.
NOT_AN_INDEX = [np.array([True, False]), [True, False], True, np.True_, 1.0, "1", None, (0, 1), np.array([0, 1])]


def assert_brackets_take_only_a_position_or_a_slice(rows):
    for key in NOT_AN_INDEX:
        with pytest.raises(TypeError, match=r"position or a slice.*filter\("):
            rows[key]
    for key in (len(rows), -len(rows) - 1):
        with pytest.raises(IndexError, match="out of range"):
            rows[key]


# ------------------------------------------------------------------- Masks

STACK = np.zeros((3, 4, 6), dtype=bool)
STACK[0, 1:3, 1:5] = True  # 2 rows by 4 columns
STACK[1, 0, 0] = True
# STACK[2] is empty


def test_masks_from_arrays_reads_a_stack_or_one_mask():
    m = Masks.from_arrays(STACK)
    assert isinstance(m, Masks) and len(m) == 3 and repr(m) == "Masks(3 masks)"
    assert m.area.dtype == np.int64 and m.area.tolist() == [8, 1, 0]
    assert m.xyxy.dtype == np.float64 and m.xyxy.tolist() == [[1, 1, 5, 3], [0, 0, 1, 1], [0, 0, 0, 0]]
    assert m.sizes.dtype == np.int64 and m.sizes.tolist() == [[4, 6]] * 3
    out = m.to_arrays()
    assert out.dtype == np.bool_ and out.shape == (3, 4, 6) and out.flags.c_contiguous
    assert np.array_equal(out, STACK)
    one = Masks.from_arrays(STACK[0])
    assert len(one) == 1 and np.array_equal(one.to_arrays(), STACK[:1])
    assert np.array_equal(Masks.from_arrays(STACK.astype(np.uint8) * 7).to_arrays(), STACK)
    assert np.array_equal(Masks.from_arrays(STACK.tolist()).to_arrays(), STACK)


def test_masks_arrays_are_new_each_read():
    m = Masks.from_arrays(STACK)
    m.area[0] = 99
    m.to_arrays()[...] = True
    m.to_rle()[0]["counts"] = "x"
    assert m.area.tolist() == [8, 1, 0] and np.array_equal(m.to_arrays(), STACK)
    source = STACK.copy()
    kept = Masks.from_arrays(source)
    source[...] = True  # the batch does not look at its source again
    assert kept.area.tolist() == [8, 1, 0]


def test_masks_from_arrays_reads_fortran_order_and_strided_views():
    want = Masks.from_arrays(STACK).to_rle()
    fortran = np.asfortranarray(STACK)
    assert fortran.flags.f_contiguous and not fortran.flags.c_contiguous
    assert Masks.from_arrays(fortran).to_rle() == want
    wide = np.zeros((3, 8, 12), dtype=bool)
    wide[:, ::2, ::2] = STACK
    strided = wide[:, ::2, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
    assert Masks.from_arrays(strided).to_rle() == want
    backwards = STACK[::-1, :, ::-1]
    assert np.array_equal(Masks.from_arrays(backwards).to_arrays(), backwards)
    moved = np.moveaxis(np.ascontiguousarray(np.moveaxis(STACK, 0, -1)), -1, 0)  # (H, W, n) underneath
    assert not moved.flags.c_contiguous and Masks.from_arrays(moved).to_rle() == want


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int64, np.uint16, np.float32, np.float64, object])
def test_masks_from_arrays_takes_bool_and_uint8_only(dtype):
    """A wider dtype would have to be cut to fit: an int16 256 is 0 as a uint8."""
    with pytest.raises(TypeError, match=np.dtype(dtype).name):
        Masks.from_arrays(STACK.astype(dtype))
    with pytest.raises(TypeError, match=np.dtype(dtype).name):
        Annotations(labels=[1, 2, 3], masks=STACK.astype(dtype))


def test_masks_from_arrays_errors():
    with pytest.raises(TypeError, match="int64"):
        Masks.from_arrays([[0, 1], [1, 0]])  # a list of ints is an int64 array
    for wrong in (42, "mask", None, {"size": [1, 1], "counts": "1"}, Masks.from_arrays(STACK)):
        with pytest.raises(TypeError, match="numpy array of dtype bool or uint8"):
            Masks.from_arrays(wrong)
    for shape in [(4,), (2, 2, 2, 2), ()]:
        with pytest.raises(ValueError, match=r"shape \(n, H, W\) or \(H, W\)"):
            Masks.from_arrays(np.zeros(shape, dtype=bool))


def test_masks_from_rle_reads_every_counts_spelling():
    want = Masks.from_arrays(STACK)
    rles = want.to_rle()
    assert [set(r) for r in rles] == [{"size", "counts"}] * 3
    assert all(r["size"] == [4, 6] and isinstance(r["counts"], str) for r in rles)
    encoded = [mask.encode(np.asfortranarray(m.astype(np.uint8))) for m in STACK]
    assert [r["counts"] for r in rles] == [e["counts"].decode() for e in encoded], "the counts mask.encode writes"
    runs = [{"size": [4, 6], "counts": [5, 2, 2, 2, 2, 2, 2, 2, 5]}, {"size": [4, 6], "counts": [0, 1, 23]}]
    for spelled in (rles, encoded, tuple(rles), [{"h": 4, "w": 6, "counts": r["counts"]} for r in rles], runs):
        got = Masks.from_rle(spelled)
        assert np.array_equal(got.to_arrays(), STACK[: len(got)])
    assert len(Masks.from_rle([])) == 0
    # Runs that stop short of the canvas are background, as pycocotools decodes them.
    assert Masks.from_rle([{"size": [4, 6], "counts": [0, 1]}]).area.tolist() == [1]


def test_masks_from_rle_errors():
    rle = Masks.from_arrays(STACK).to_rle()[0]
    for buffer in (bytearray, memoryview):
        with pytest.raises(TypeError, match=r"rles\[0\].*'counts' must be str, bytes, or a list of ints"):
            Masks.from_rle([{**rle, "counts": buffer(rle["counts"].encode())}])
    with pytest.raises(TypeError, match="list of RLE dicts"):
        Masks.from_rle(rle)
    with pytest.raises(TypeError, match="list of RLE dicts"):
        Masks.from_rle(STACK)
    with pytest.raises(ValueError, match=r"rles\[1\] must be a dict"):
        Masks.from_rle([rle, [1, 2]])
    with pytest.raises(ValueError, match=r"rles\[0\].*missing 'counts'"):
        Masks.from_rle([{"size": [4, 6]}])
    with pytest.raises(ValueError, match=r"rles\[1\]"):
        Masks.from_rle([rle, {"size": [4, 6], "counts": [0, 25]}])  # 25 pixels on a 24-pixel canvas


def test_masks_from_polygons_draws_on_the_given_canvas():
    square = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]
    m = Masks.from_polygons([[square], [square, [10.0, 10.0, 12.0, 10.0, 12.0, 12.0, 10.0, 12.0]]], height=20, width=30)
    assert len(m) == 2 and m.sizes.tolist() == [[20, 30]] * 2
    assert m.area.tolist() == [16, 20] and m.xyxy[1].tolist() == [0, 0, 12, 12]
    assert m.to_arrays().shape == (2, 20, 30)
    want = mask.decode(mask.frPyObjects([square], 20, 30))[:, :, 0].astype(bool)
    assert np.array_equal(m.to_arrays()[0], want)
    assert len(Masks.from_polygons([], height=1, width=1)) == 0
    with pytest.raises(TypeError):
        Masks.from_polygons([[square]])  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Masks.from_polygons([[square]], 20, 30)  # type: ignore[misc]
    with pytest.raises(TypeError, match="one list of polygons per mask"):
        Masks.from_polygons("polygons", height=20, width=30)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"polygons\[0\]"):
        Masks.from_polygons([square], height=20, width=30)  # one level short: a mask is a list of polygons
    with pytest.raises(ValueError, match=r"polygons\[1\]"):
        Masks.from_polygons([[square], [["a", 1.0]]], height=20, width=30)
    with pytest.raises(ValueError, match=r"polygons\[0\].*from_rle"):
        Masks.from_polygons([{"size": [4, 6], "counts": [24]}], height=4, width=6)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="mask 0.*not finite"):
        Masks.from_polygons([[[0.0, float("nan"), 1.0, 1.0, 2.0, 2.0]]], height=20, width=30)
    with pytest.raises(ValueError, match="height"):
        Masks.from_polygons([[square]], height=-1, width=30)
    with pytest.raises(TypeError, match="width"):
        Masks.from_polygons([[square]], height=20, width="30")  # type: ignore[arg-type]


def test_masks_brackets_take_a_position_or_a_slice():
    m = Masks.from_arrays(STACK)
    assert isinstance(m[0], Masks) and len(m[0]) == 1 and m[0].area.tolist() == [8]
    assert m[-1].area.tolist() == [0] and m[np.int64(1)].area.tolist() == [1]
    assert m[1:].area.tolist() == [1, 0] and m[::-1].area.tolist() == [0, 1, 8] and len(m[5:]) == 0
    assert_brackets_take_only_a_position_or_a_slice(m)


def test_masks_of_mixed_sizes_have_no_single_array():
    mixed = Masks.from_rle([{"size": [4, 6], "counts": [24]}, {"size": [3, 3], "counts": [4, 1, 4]}])
    assert mixed.sizes.tolist() == [[4, 6], [3, 3]] and mixed.area.tolist() == [0, 1]
    with pytest.raises(ValueError, match="mask 1 is 3×3, but mask 0 is 4×6"):
        mixed.to_arrays()
    assert mixed[1:].to_arrays().shape == (1, 3, 3)
    empty = Masks.from_rle([])
    assert empty.to_arrays().shape == (0, 0, 0) and empty.to_arrays().dtype == np.bool_
    assert empty.area.shape == (0,) and empty.xyxy.shape == (0, 4) and empty.sizes.shape == (0, 2)
    assert empty.to_rle() == []


def test_masks_pickle_in_the_form_they_were_given():
    square = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]
    for m in (Masks.from_arrays(STACK), Masks.from_polygons([[square]], height=20, width=30), Masks.from_rle([])):
        back = roundtrip(m)
        assert isinstance(back, Masks) and back.to_rle() == m.to_rle() and back.sizes.tolist() == m.sizes.tolist()


def test_masks_are_equal_when_their_pixels_are():
    """A run list is a spelling, as xyxy and xywh are of a box: ``==`` compares
    the masks, and every spelling of one is stored as the same runs."""

    def runs(counts, size=(2, 3)):
        return Masks.from_rle([{"size": list(size), "counts": counts}])

    nothing = Masks.from_arrays(np.zeros((1, 2, 3), dtype=bool))
    for spelled in ([6], [6, 0, 0], [0, 0, 6], [6, 0], []):
        assert runs(spelled) == nothing and runs(spelled).to_rle() == nothing.to_rle(), spelled
    assert runs([1, 2, 3, 0]) == runs([1, 2, 3]) == runs([1, 0, 0, 2, 3]) == runs([1, 2])
    assert runs([1, 0, 0, 2, 3]).to_rle() == runs([1, 2, 3]).to_rle()
    assert not (runs([1, 2, 3]) != runs([1, 2, 3, 0]))
    # Other pixels, another size, another count.
    assert runs([1, 2, 3]) != runs([1, 3, 2])
    assert runs([1, 2, 3]) != runs([1, 2, 3], size=(3, 2))
    assert runs([6]) != Masks.from_rle([]) and Masks.from_rle([]) == Masks.from_arrays(np.zeros((0, 2, 3), dtype=bool))
    stack = Masks.from_arrays(STACK)
    assert stack == Masks.from_rle(stack.to_rle()) and stack != stack[::-1] and stack[1:] == stack[::-1][:2][::-1]
    # Polygons equal the pixels they draw, and keep their own form.
    square = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]
    drawn = Masks.from_polygons([[square]], height=20, width=30)
    assert drawn == Masks.from_arrays(drawn.to_arrays()) and drawn == Masks.from_rle(drawn.to_rle())
    assert drawn == Masks.from_polygons([[list(square)]], height=20, width=30)
    assert drawn != Masks.from_polygons([[square]], height=20, width=31)
    assert roundtrip(drawn) == drawn and roundtrip(stack) == stack
    # Anything else is not a Masks, and a Masks is no dict key.
    assert stack != STACK.tolist() and stack != "masks" and stack != None  # noqa: E711
    assert (stack == 3) is False
    with pytest.raises(TypeError, match="unhashable"):
        hash(stack)


# ------------------------------------------------------- Class and Classes


def test_classes_read_like_a_dict_keyed_by_label(gt):
    classes = gt.classes
    assert isinstance(classes, Classes) and repr(classes) == "Classes(3 classes)"
    assert len(classes) == 3 and list(classes) == [1, 2, 3] and classes.keys() == [1, 2, 3]
    assert 2 in classes and np.int64(2) in classes and 9 not in classes and "cat" not in classes and -1 not in classes
    assert [c.name for c in classes.values()] == ["person", "cat", "dog"]
    assert [(label, c.label) for label, c in classes.items()] == [(1, 1), (2, 2), (3, 3)]
    assert isinstance(classes[1], Class) and classes[np.int64(2)].name == "cat"
    assert dict(classes.items()).keys() == {1, 2, 3}
    for missing in (9, -1, 2.5):
        with pytest.raises(KeyError, match="no class has label"):
            classes[missing]
    with pytest.raises(TypeError, match="looked up by its label"):
        classes["cat"]


def test_a_class_reads_every_fact(gt):
    person, cat, dog = gt.classes.values()
    assert (person.label, person.name, person.supercategory) == (1, "person", "person")
    assert person.keypoints == ["nose", "tail"] and person.skeleton == [[1, 2]]
    assert (person.frequency, person.isthing, person.synset, person.extra) == (None, None, None, {})
    assert person.parents == [] and person.ancestors == [], "a class named after its supercategory has no parent"
    assert (cat.frequency, cat.synset, cat.isthing) == ("r", "cat.n.01", None)
    assert cat.keypoints is None and cat.skeleton is None
    assert cat.parents == ["animal"] and cat.ancestors == ["animal"]
    assert cat.extra == {"synset": "cat.n.01"}
    assert dog.isthing is True and dog.extra == {"color": "brown"}
    dog.extra["color"] = "black"  # a new dict each read
    assert dog.extra == {"color": "brown"}
    assert repr(cat) == 'Class(2, "cat")'
    with pytest.raises(AttributeError):
        cat.name = "kitten"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("condition", "want"),
    [
        ({}, [1, 2, 3]),
        ({"labels": 2}, [2]),
        ({"labels": [3, 1, 9]}, [1, 3]),
        ({"labels": np.array([2, 3])}, [2, 3]),
        ({"labels": []}, []),
        ({"name": "cat"}, [2]),
        ({"name": ["cat", "dog", "bird"]}, [2, 3]),
        ({"supercategory": "animal"}, [2, 3]),
        ({"supercategory": ["person", "animal"]}, [1, 2, 3]),
        ({"frequency": "r"}, [2]),
        ({"frequency": ["r", "f"]}, [2, 3]),
        ({"isthing": True}, [3]),
        ({"isthing": False}, []),
        ({"synset": "cat.n.01"}, [2]),
        ({"parents": "animal"}, [2, 3]),
        ({"ancestors": "animal"}, [2, 3]),
        ({"ancestors": "cat"}, [2]),
        ({"supercategory": "animal", "frequency": "f"}, [3]),
        ({"supercategory": "animal", "labels": [1, 2]}, [2]),
        ({"name": None, "labels": None}, [1, 2, 3]),
    ],
    ids=str,
)
def test_classes_filter_by_keyword(gt, condition, want):
    kept = gt.classes.filter(**condition)
    assert isinstance(kept, Classes) and list(kept) == want


def test_classes_filter_by_function_and_together(gt):
    classes = gt.classes
    assert list(classes.filter(lambda c: c.name.startswith("c"))) == [2]
    assert list(classes.filter(lambda c: c.label > 1, supercategory="animal", frequency="f")) == [3]
    assert list(classes.filter(lambda c: False)) == []
    assert list(classes.filter(labels=classes.filter(frequency="r"))) == [2], "a Classes means its labels"
    assert list(classes.filter(supercategory="animal").filter(frequency="f")) == [3], "filter chains"
    with pytest.raises(TypeError, match="function of a Class"):
        classes.filter([True, False, True])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="function of a Class"):
        classes.filter("animal")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return a bool"):
        classes.filter(lambda c: c.name)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="unexpected keyword argument 'names'"):
        classes.filter(names="cat")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="name must be a str or a list of str"):
        classes.filter(name=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="isthing must be a bool"):
        classes.filter(isthing="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="labels"):
        classes.filter(labels=[-1])
    with pytest.raises(TypeError, match="labels"):
        classes.filter(labels="cat")  # type: ignore[arg-type]
    with pytest.raises(ZeroDivisionError):
        classes.filter(lambda c: 1 / 0)  # type: ignore[arg-type,return-value]


def test_classes_with_parents_adds_a_chain(gt):
    classes = gt.classes.with_parents({"animal": "living thing", "dog": ["pet", "canine"], "canine": "mammal"})
    assert list(classes) == [1, 2, 3] and gt.classes[3].parents == ["animal"], "the original is unchanged"
    assert classes[3].parents == ["animal", "pet", "canine"]
    assert classes[3].ancestors == ["animal", "pet", "canine", "living thing", "mammal"], "nearest first"
    assert classes[2].ancestors == ["animal", "living thing"]
    assert list(classes.filter(parents="pet")) == [3]
    assert list(classes.filter(ancestors="living thing")) == [2, 3]
    assert list(classes.filter(ancestors="mammal")) == [3]
    assert list(classes.filter(parents="living thing")) == [], "parents is one level"
    # A filtered list keeps every edge, so it filters as the whole list does.
    assert list(classes.filter(labels=[3]).filter(ancestors="living thing")) == [3]
    with pytest.raises(TypeError, match="maps a class name"):
        classes.with_parents({3: "pet"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match='parents of "dog"'):
        classes.with_parents({"dog": 3})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        classes.with_parents([("dog", "pet")])  # type: ignore[arg-type]


def test_classes_with_synsets_sets_an_entry_per_label(gt):
    classes = gt.classes.with_synsets({1: "person.n.01", 3: "dog.n.01"})
    assert [c.synset for c in classes.values()] == ["person.n.01", "cat.n.01", "dog.n.01"]
    assert gt.classes[1].synset is None, "the original is unchanged"
    assert list(classes.filter(synset=["dog.n.01", "person.n.01"])) == [1, 3]
    with pytest.raises(KeyError, match="9"):
        gt.classes.with_synsets({1: "person.n.01", 9: "x.n.01"})
    with pytest.raises(ValueError, match="with_synsets"):
        gt.classes.with_synsets({-1: "x.n.01"})
    with pytest.raises(TypeError, match="maps a label to a str"):
        gt.classes.with_synsets({1: 5})  # type: ignore[dict-item]


def test_classes_and_a_class_pickle_with_their_parents(gt):
    classes = gt.classes.with_parents({"animal": "living thing"}).with_synsets({3: "dog.n.01"})
    back = roundtrip(classes)
    assert isinstance(back, Classes) and list(back) == [1, 2, 3]
    assert back[3].ancestors == ["animal", "living thing"] and back[3].synset == "dog.n.01"
    dog = roundtrip(classes[3])
    assert isinstance(dog, Class) and repr(dog) == 'Class(3, "dog")'
    assert (dog.label, dog.name, dog.isthing, dog.frequency) == (3, "dog", True, "f")
    assert dog.ancestors == ["animal", "living thing"] and dog.extra == classes[3].extra


# ------------------------------------------------ Annotations, Predictions

BOXES = [[10.0, 20.0, 30.0, 16.0], [30.0, 5.0, 20.0, 10.0], [0.0, 0.0, 8.0, 4.0]]
BOTH = pytest.mark.parametrize("cls", [Annotations, Predictions], ids=lambda c: c.__name__)


@BOTH
@pytest.mark.parametrize(("layout", "spell"), [("xywh", list), ("xyxy", xyxy), ("cxcywh", cxcywh)])
def test_the_keyword_names_the_box_layout(cls, layout, spell):
    rows = cls(labels=[1, 2, 3], **{layout: [spell(b) for b in BOXES]})
    assert isinstance(rows, cls) and len(rows) == 3 and repr(rows) == f"{cls.__name__}(3 objects)"
    for name, as_layout in (("xywh", list), ("xyxy", xyxy), ("cxcywh", cxcywh)):
        got = getattr(rows, name)
        assert got.dtype == np.float64 and got.shape == (3, 4)
        assert got.tolist() == [as_layout(b) for b in BOXES]
    assert [r["bbox"] for r in rows.to_records()] == BOXES


@BOTH
def test_columns_read_back_as_new_arrays(cls):
    keypoints = np.arange(18, dtype=np.float64).reshape(3, 2, 3)
    rows = cls(
        labels=np.array([1, 2, 3], dtype=np.int32),
        xywh=BOXES,
        masks=STACK,
        image_ids=[10, 10, 20],
        crowd=[0, 1, 0],
        area=[480, 200, 32],
        keypoints=keypoints,
    )
    assert rows.labels.dtype == np.int64 and rows.labels.tolist() == [1, 2, 3]
    assert rows.image_ids.dtype == np.int64 and rows.image_ids.tolist() == [10, 10, 20]
    assert rows.crowd.dtype == np.bool_ and rows.crowd.tolist() == [False, True, False]
    assert rows.area.dtype == np.float64 and rows.area.tolist() == [480.0, 200.0, 32.0]
    assert rows.keypoints.dtype == np.float64 and np.array_equal(rows.keypoints, keypoints)
    assert isinstance(rows.masks, Masks) and np.array_equal(rows.masks.to_arrays(), STACK)
    assert rows.ids is None
    for name in ("labels", "image_ids", "crowd", "area", "keypoints", "xywh", "xyxy", "cxcywh"):
        first = getattr(rows, name)
        assert first is not getattr(rows, name)
        first[...] = 0
        assert getattr(rows, name).any(), f"{name} is a new array each read"
    given = cls(labels=[1, 2, 3], masks=Masks.from_arrays(STACK))
    assert given.masks.to_rle() == rows.masks.to_rle(), "masks= takes a Masks or an array"


@BOTH
def test_a_column_that_was_not_given_reads_as_none(cls):
    rows = cls(labels=[1, 2])
    assert rows.labels.tolist() == [1, 2] and rows.crowd.tolist() == [False, False]
    for name in ("image_ids", "ids", "xyxy", "xywh", "cxcywh", "masks", "area", "keypoints"):
        assert getattr(rows, name) is None, name
    records = [{"category_id": 1}, {"category_id": 2}]
    assert rows.to_records() == (records if cls is Predictions else [{**r, "iscrowd": 0} for r in records])
    empty = cls(labels=[])
    assert len(empty) == 0 and empty.labels.shape == (0,) and empty.to_records() == []


@BOTH
def test_constructor_errors(cls):
    name = cls.__name__
    with pytest.raises(TypeError, match="xyxy= and xywh="):
        cls(labels=[1], xyxy=[[0, 0, 1, 1]], xywh=[[0, 0, 1, 1]])
    with pytest.raises(TypeError, match="xywh= and cxcywh="):
        cls(labels=[1], cxcywh=[[0, 0, 1, 1]], xywh=[[0, 0, 1, 1]])
    with pytest.raises(TypeError, match="missing required keyword argument 'labels'"):
        cls(xyxy=[[0, 0, 1, 1]])
    with pytest.raises(TypeError):
        cls([1], [[0, 0, 1, 1]])  # keyword-only
    with pytest.raises(TypeError, match=rf"{name}\(\) got an unexpected keyword argument 'box_format'"):
        cls(labels=[1], box_format="xyxy")
    for column, value, n in [
        ("xyxy", [[0, 0, 1, 1]], 1),
        ("image_ids", [1, 2, 3], 3),
        ("crowd", [True], 1),
        ("area", [1.0], 1),
        ("masks", STACK, 3),
        ("keypoints", np.zeros((1, 2, 3)), 1),
    ]:
        core_name = {"xyxy": "boxes", "area": "areas"}.get(column, column)
        with pytest.raises(ValueError, match=f"{core_name} has {n} entries and labels has 2"):
            cls(labels=[1, 2], **{column: value})
    with pytest.raises(ValueError, match=r"xyxy must have shape \(N, 4\)"):
        cls(labels=[1], xyxy=[[0, 0, 1]])
    with pytest.raises(ValueError, match=r"labels\[1\]"):
        cls(labels=[1, -2])
    with pytest.raises(ValueError, match=r"labels\[0\]"):
        cls(labels=[1.5])
    with pytest.raises(ValueError, match=r"image_ids\[0\]"):
        cls(labels=[1], image_ids=[True])
    with pytest.raises(TypeError, match="labels"):
        cls(labels="cat")
    with pytest.raises(TypeError, match="labels"):
        cls(labels=["cat"])
    with pytest.raises(TypeError, match="area"):
        cls(labels=[1], area="big")
    with pytest.raises(ValueError, match=r"keypoints must have shape \(n, K, 3\)"):
        cls(labels=[1], keypoints=[[1.0, 2.0, 2.0]])
    with pytest.raises(TypeError, match="keypoints"):
        cls(labels=[1], keypoints=7)
    with pytest.raises(TypeError, match="masks"):
        cls(labels=[1], masks=[{"size": [1, 1], "counts": "1"}])  # RLE dicts go through Masks.from_rle


def test_scores_belong_to_predictions():
    with pytest.raises(TypeError, match=r"Annotations\(\) got an unexpected keyword argument 'scores'"):
        Annotations(labels=[1], scores=[0.5])  # type: ignore[call-arg]
    assert not hasattr(Annotations(labels=[1]), "scores")
    pred = Predictions(labels=[1, 2], scores=np.array([0.5, 0.25], dtype=np.float32))
    assert pred.scores.dtype == np.float64 and pred.scores.tolist() == [0.5, 0.25]
    assert Predictions(labels=[1, 2]).scores is None
    with pytest.raises(ValueError, match="scores has 1 entries and labels has 2"):
        Predictions(labels=[1, 2], scores=[0.5])
    with pytest.raises(ValueError, match="NaN score"):
        Predictions(labels=[1], scores=[float("nan")])
    with pytest.raises(TypeError, match="scores"):
        Predictions(labels=[1], scores="high")


def rows_of(cls):
    extra = {"scores": [0.9, 0.2, 0.6, 0.6]} if cls is Predictions else {}
    return cls(
        labels=[1, 2, 3, 2],
        xywh=[*BOXES, [1.0, 1.0, 2.0, 2.0]],
        image_ids=[10, 10, 20, 20],
        area=[480, 200, 32, 4],
        **extra,
    )


@BOTH
def test_brackets_take_a_position_or_a_slice(cls):
    rows = rows_of(cls)
    assert isinstance(rows[0], cls) and len(rows[0]) == 1 and rows[0].labels.tolist() == [1]
    assert rows[-1].area.tolist() == [4.0] and rows[np.int64(2)].labels.tolist() == [3]
    assert rows[1:3].labels.tolist() == [2, 3] and rows[::2].labels.tolist() == [1, 3] and len(rows[4:]) == 0
    assert rows[:2].xywh.tolist() == BOXES[:2]
    assert_brackets_take_only_a_position_or_a_slice(rows)
    # An id is not a position: 10 is an image id here, and out of range as a row.
    with pytest.raises(IndexError):
        rows[10]


@BOTH
def test_filter_takes_keywords_an_array_or_a_function(cls):
    rows = rows_of(cls)
    labels = lambda kept: kept.labels.tolist()  # noqa: E731
    assert isinstance(rows.filter(labels=2), cls)
    assert labels(rows.filter()) == [1, 2, 3, 2]
    assert labels(rows.filter(labels=2)) == [2, 2], "a scalar means equals"
    assert labels(rows.filter(labels=[1, 3, 9])) == [1, 3], "a list means any of"
    assert labels(rows.filter(labels=np.array([2], dtype=np.uint8))) == [2, 2]
    assert labels(rows.filter(labels=[])) == []
    assert labels(rows.filter(image_ids=20)) == [3, 2]
    assert labels(rows.filter(image_ids=[10, 20], labels=2)) == [2, 2]
    assert labels(rows.filter(image_ids=20, labels=2)) == [2], "keywords must all hold"
    assert rows.filter(image_ids=20, labels=2).area.tolist() == [4.0]
    assert labels(rows.filter(rows.area > 100)) == [1, 2], "a boolean array"
    assert labels(rows.filter([False, True, True, False])) == [2, 3]
    assert labels(rows.filter(lambda r: r.area < 100)) == [3, 2], "a function of the rows"
    assert labels(rows.filter(lambda r: r.area < 300, labels=2)) == [2, 2], "positional and keywords both hold"
    assert labels(rows.filter(rows.area < 300, labels=2, image_ids=10)) == [2]
    assert labels(rows.filter(labels=2).filter(image_ids=10)) == [2], "filter chains"
    assert labels(rows) == [1, 2, 3, 2], "the original is unchanged"
    seen = []
    rows.filter(lambda r: seen.append(r) or np.ones(len(r), dtype=bool))
    assert seen == [rows], "the function is called once, with the rows themselves"


@BOTH
def test_a_classes_is_taken_wherever_labels_are(cls, gt):
    rows = rows_of(cls)
    animals = gt.classes.filter(supercategory="animal")
    assert rows.filter(labels=animals).labels.tolist() == [2, 3, 2]
    assert rows.filter(labels=gt.classes.filter(frequency="f"), image_ids=20).labels.tolist() == [3]
    assert rows.filter(labels=gt.classes.filter(name="none")).labels.tolist() == []
    with pytest.raises(TypeError, match="image_ids"):
        rows.filter(image_ids=animals)  # a Classes is labels, not image ids


@BOTH
def test_filter_errors(cls):
    rows = rows_of(cls)
    with pytest.raises(ValueError, match="row filter has 2 entries and there are 4 rows"):
        rows.filter([True, False])
    with pytest.raises(ValueError, match="4 rows"):
        rows.filter(lambda r: np.array([True]))
    with pytest.raises(TypeError, match="bool"):
        rows.filter(np.array([0, 1, 1, 0]))  # an int array is not a condition
    with pytest.raises(TypeError, match="bool"):
        rows.filter(lambda r: r.area)
    with pytest.raises(TypeError, match="bool"):
        rows.filter(2)  # a label is a keyword, not the positional argument
    with pytest.raises(TypeError):
        rows.filter(rows.area > 1, rows.area > 2)  # one positional argument
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        rows.filter(label=2)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        rows.filter(area=4)
    with pytest.raises(ValueError, match="labels"):
        rows.filter(labels=-1)
    with pytest.raises(ValueError, match=r"labels\[1\]"):
        rows.filter(labels=[1, 2.5])
    with pytest.raises(TypeError, match="labels"):
        rows.filter(labels="cat")
    assert rows.filter(image_ids={10}).labels.tolist() == [1, 2], "any iterable of ids, as the stub says"
    assert rows.filter(labels=None, image_ids=None).labels.tolist() == [1, 2, 3, 2], "None is not given"
    with pytest.raises(ValueError, match="these objects have none"):
        cls(labels=[1, 2]).filter(image_ids=10)


@BOTH
def test_to_records_are_new_coco_dicts(cls):
    rows = rows_of(cls)
    records = rows.to_records()
    score = {"score": 0.9} if cls is Predictions else {"iscrowd": 0}
    assert records[0] == {"image_id": 10, "category_id": 1, "bbox": BOXES[0], "area": 480.0, **score}
    assert "id" not in records[0], "no ids column, no id key"
    records[0]["bbox"][0] = -1.0
    assert rows.to_records()[0]["bbox"] == BOXES[0]
    assert rows.to_records() is not rows.to_records()
    crowd = cls(labels=[1], crowd=[True]).to_records()
    assert crowd == [{"category_id": 1, "iscrowd": 1}]
    with_masks = cls(labels=[1, 2, 3], masks=STACK).to_records()
    assert [r["segmentation"] for r in with_masks] == Masks.from_arrays(STACK).to_rle()


@BOTH
def test_rows_pickle(cls):
    rows = rows_of(cls)
    back = roundtrip(rows)
    assert isinstance(back, cls) and back.to_records() == rows.to_records()
    assert back.ids is None and back.image_ids.tolist() == [10, 10, 20, 20]
    bare = roundtrip(cls(labels=[4, 5], masks=STACK[:2]))
    assert bare.image_ids is None and bare.ids is None and bare.labels.tolist() == [4, 5]
    assert np.array_equal(bare.masks.to_arrays(), STACK[:2])
    assert len(roundtrip(cls(labels=[]))) == 0


# ------------------------------------------------------- Predictions verbs

RECORDS = [
    {"image_id": 10, "category_id": 1, "bbox": [10.0, 20.0, 30.0, 16.0], "score": 0.9},
    {"image_id": 10, "category_id": 2, "bbox": [30.0, 5.0, 20.0, 10.0], "score": 0.2},
    {"image_id": 20, "category_id": 3, "bbox": [0.0, 0.0, 8.0, 4.0], "score": 0.6},
    {"image_id": 20, "category_id": 2, "bbox": [1.0, 1.0, 2.0, 2.0], "score": 0.6, "track": 7},
]


def test_predictions_from_records_load_and_save_round_trip(tmp_path):
    pred = Predictions.from_records(RECORDS)
    assert len(pred) == 4 and pred.to_records() == RECORDS
    assert Predictions.from_records(tuple(RECORDS)).to_records() == RECORDS
    assert pred.scores.tolist() == [0.9, 0.2, 0.6, 0.6] and pred.image_ids.tolist() == [10, 10, 20, 20]
    assert pred.ids is None and pred.masks is None and pred.area is None
    path = tmp_path / "pred.json"
    assert pred.save(path) is None
    assert Predictions.load(path).to_records() == RECORDS
    assert Predictions.load(str(path)).to_records() == RECORDS
    source = tmp_path / "source.json"
    source.write_text(json.dumps(RECORDS))
    assert Predictions.load(source).to_records() == RECORDS
    assert roundtrip(pred).to_records() == RECORDS
    with_ids = Predictions.from_records([{**r, "id": i + 5} for i, r in enumerate(RECORDS)])
    assert with_ids.ids.tolist() == [5, 6, 7, 8] and with_ids.to_records()[0]["id"] == 5


def test_predictions_load_and_from_records_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.json"):
        Predictions.load(tmp_path / "missing.json")
    with pytest.raises(OSError, match="nowhere"):
        Predictions.from_records(RECORDS).save(tmp_path / "nowhere" / "pred.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        Predictions.load(bad)
    with pytest.raises(TypeError, match="list of dicts"):
        Predictions.from_records({"image_id": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"records\[1\] must be a dict"):
        Predictions.from_records([RECORDS[0], 5])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"records\[1\]: field 'bbox'"):
        Predictions.from_records([RECORDS[0], {**RECORDS[1], "bbox": "wide"}])
    with pytest.raises(ValueError, match=r"records\[0\]: field 'image_id'"):
        Predictions.from_records([{**RECORDS[0], "image_id": "ten"}])
    with pytest.raises(ValueError, match=r"records\[0\]: dict missing 'category_id'"):
        Predictions.from_records([{"image_id": 1}])
    with pytest.raises(ValueError, match="NaN score"):
        Predictions.from_records([{**RECORDS[0], "score": float("nan")}])


def test_predictions_load_a_file_without_scores(tmp_path):
    """Whether scores are needed is the evaluation's question: the file loads,
    and the evaluator that ranks predictions asks for them."""
    records = [{k: v for k, v in r.items() if k != "score"} for r in RECORDS]
    path = tmp_path / "unscored.json"
    path.write_text(json.dumps(records))
    pred = Predictions.load(path)
    assert len(pred) == 4 and pred.scores is None and pred.to_records() == records
    assert pred.top_k(1).to_records() == [records[0], records[2]], "each image's first row"
    ev = hotcoco.detection.DetectionEval("box")
    with pytest.raises(ValueError, match=r"annotation 0 \(id 0, image_id 10\) has no score"):
        ev.update(Dataset.from_dict(copy.deepcopy(DATA)), pred)
    # A score on some records only is refused, naming the first record without one.
    path.write_text(json.dumps([RECORDS[0], records[1], records[2]]))
    with pytest.raises(
        ValueError, match=r"annotation 1 \(id 0, image_id 10\) has no score, and other records have one"
    ):
        Predictions.load(path)
    # A NaN score is still refused at load.
    path.write_text('[{"image_id": 10, "category_id": 1, "bbox": [0, 0, 1, 1], "score": NaN}]')
    with pytest.raises(ValueError, match="NaN score at line 1"):
        Predictions.load(path)


UNREADABLE_MASKS = [
    ("runs past the canvas", {"size": [H, W], "counts": [H * W, 5]}, "invalid RLE"),
    ("counts that do not decode", {"size": [H, W], "counts": "\x01\x02!!"}, ""),
    ("a polygon holding inf", [[10.0, 20.0, float("inf"), 20.0, 40.0, 36.0]], "polygon 0 holds inf"),
]


@pytest.mark.parametrize("bad, reason", [c[1:] for c in UNREADABLE_MASKS], ids=[c[0] for c in UNREADABLE_MASKS])
def test_a_mask_that_cannot_be_read_loads_with_a_warning(tmp_path, bad, reason):
    """A file loads even when a mask in it fails the check ``Masks`` makes. The
    row keeps its segmentation as given and has an empty mask, one
    ``DatasetWarning`` says so, and an evaluation runs as it does on the dict."""
    in_a_file = not isinstance(bad, list)  # JSON has no token for inf
    data = copy.deepcopy(DATA)
    data["annotations"][1]["segmentation"] = bad
    said = rf"1 segmentation\(s\) could not be read as a mask \(first: annotation 1 \(id 102, image_id 10\): {reason}"
    with pytest.warns(hotcoco.DatasetWarning, match=said) as caught:
        gt = Dataset.from_dict(copy.deepcopy(data))
    assert len(caught) == 1
    # The dict a readable dataset gives, with this record's segmentation as given.
    want = Dataset.from_dict(copy.deepcopy(DATA)).to_dict()
    want["annotations"][1]["segmentation"] = bad
    assert gt.to_dict() == want, "the record is unchanged"
    masks = gt.annotations.masks
    assert masks.sizes.tolist() == [[H, W], [0, 0], [0, 0], [0, 0]] and masks.area.tolist() == [480, 0, 0, 0]
    assert gt.annotations.to_records()[1]["segmentation"] == bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(gt.filter(labels=2).annotations) == 2
        if in_a_file:
            assert roundtrip(gt).to_dict() == want
        else:
            # The pickled form is JSON, which would lose the inf.
            with pytest.raises(ValueError, match="row 1 holds inf in its segmentation"):
                pickle.dumps(gt)
    if in_a_file:
        path = tmp_path / "gt.json"
        path.write_text(json.dumps(data))
        with pytest.warns(hotcoco.DatasetWarning, match=said) as caught:
            loaded = Dataset.load(path)
        assert len(caught) == 1 and loaded.to_dict() == want
        loaded.save(path)
        assert json.loads(path.read_text())["annotations"][1]["segmentation"] == bad

    records = [{**RECORDS[0], "segmentation": BLOCK_RLE}, {**RECORDS[1], "segmentation": bad}]
    said = rf"1 segmentation\(s\) could not be read as a mask \(first: annotation 1 \(id 0, image_id 10\): {reason}"
    with pytest.warns(hotcoco.DatasetWarning, match=said) as caught:
        pred = Predictions.from_records(copy.deepcopy(records))
    assert len(caught) == 1 and pred.to_records() == records
    assert pred.masks.sizes.tolist() == [[H, W], [0, 0]] and pred.masks.area.tolist() == [200, 0]
    if in_a_file:
        path = tmp_path / "pred.json"
        path.write_text(json.dumps(records))
        with pytest.warns(hotcoco.DatasetWarning, match=said):
            assert Predictions.load(path).to_records() == records

    # A Masks made directly still refuses the mask.
    with pytest.raises(ValueError):
        Masks.from_polygons([bad], height=H, width=W) if isinstance(bad, list) else Masks.from_rle([bad])

    # A box run and a mask run each give COCOeval's numbers for the same dicts.
    clean = Dataset.from_dict(copy.deepcopy(DATA))
    for iou_type in ("bbox", "segm"):
        for truth, dets in ((gt, RECORDS), (clean, records)):
            truth_dict = truth.to_dict()
            if iou_type == "segm":
                dets = [{**RECORDS[0], "segmentation": BLOCK_RLE}, *records[1:]] if dets is records else records[:1]
            coco = hotcoco.COCO(copy.deepcopy(truth_dict))
            legacy = hotcoco.COCOeval(coco, coco.loadRes(copy.deepcopy(dets)), iou_type)
            legacy.evaluate()
            legacy.accumulate()
            legacy.summary_lines()
            want = {k: (None if v == -1.0 else v) for k, v in zip(legacy.metric_keys(), legacy.stats)}
            ev = hotcoco.detection.DetectionEval({"bbox": "box", "segm": "mask"}[iou_type])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", hotcoco.DatasetWarning)
                ev.update(truth, Predictions.from_records(copy.deepcopy(dets)))
            assert ev.compute().metrics == want, iou_type


def test_classes_that_share_a_name_warn_once_at_load(tmp_path):
    """An id identifies a class and a name only refers to one, but parents go
    by name, so two classes with one name are a ``DatasetWarning`` at load."""
    data = copy.deepcopy(DATA)
    data["categories"] += [{"id": 7, "name": "cat"}, {"id": 8, "name": "dog"}, {"id": 9, "name": "cat"}]
    said = r"2 class name\(s\) are shared by more than one class: 'cat' \(ids 2, 7, 9\), 'dog' \(ids 3, 8\)\."
    with pytest.warns(hotcoco.DatasetWarning, match=said) as caught:
        gt = Dataset.from_dict(copy.deepcopy(data))
    assert len(caught) == 1 and gt.to_dict()["categories"] == data["categories"]
    assert [c.name for c in gt.classes.values()] == ["person", "cat", "dog", "cat", "dog", "cat"]
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(data))
    with pytest.warns(hotcoco.DatasetWarning, match=said) as caught:
        assert Dataset.load(path).to_dict() == gt.to_dict()
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert roundtrip(gt).to_dict() == gt.to_dict() and len(gt.filter(labels=7)) == 3
        # The evaluator's numbers are the ones the dict gives.
        ev = hotcoco.detection.DetectionEval("box")
        ev.update(gt, Predictions.from_records(RECORDS))
        coco = hotcoco.COCO(copy.deepcopy(data))
        legacy = hotcoco.COCOeval(coco, coco.loadRes(copy.deepcopy(RECORDS)), "bbox")
        legacy.evaluate()
        legacy.accumulate()
        legacy.summary_lines()
        want = {k: (None if v == -1.0 else v) for k, v in zip(legacy.metric_keys(), legacy.stats)}
        assert ev.compute().metrics == want


def test_predictions_warn_once_at_load(tmp_path):
    """What loading tolerated is a ``DatasetWarning`` at load, and never again: not
    from a pickle, and not from the objects derived from the loaded one."""
    path = tmp_path / "pred.json"
    path.write_text('[{"image_id": 10, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.5, "depth": NaN}]')
    with pytest.warns(hotcoco.DatasetWarning, match="non-finite") as caught:
        pred = Predictions.load(path)
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(roundtrip(pred)) == 1
        assert len(pred.filter(labels=1)) == 1 and len(pred[0:1]) == 1 and len(pred.top_k(1)) == 1
        assert len(Predictions.concat([pred, pred])) == 2
        pred.to_records()


def test_top_k_keeps_the_highest_scores_of_each_image():
    pred = Predictions(labels=[1, 2, 3, 4, 5], scores=[0.1, 0.9, 0.5, 0.5, 0.7], image_ids=[10, 10, 10, 20, 20])
    assert pred.top_k(1).labels.tolist() == [2, 5]
    assert pred.top_k(2).labels.tolist() == [2, 3, 4, 5], "in the original order"
    assert pred.top_k(0).labels.tolist() == [] and pred.top_k(99).labels.tolist() == [1, 2, 3, 4, 5]
    assert pred.top_k(np.int64(1)).labels.tolist() == [2, 5]
    ties = Predictions(labels=[1, 2, 3], scores=[0.5, 0.5, 0.5], image_ids=[10, 10, 10])
    assert ties.top_k(2).labels.tolist() == [1, 2], "equal scores keep the earlier row"
    assert Predictions(labels=[1, 2, 3], scores=[0.1, 0.9, 0.5]).top_k(1).labels.tolist() == [2], "one image's rows"
    with pytest.raises(ValueError, match="k"):
        pred.top_k(-1)
    with pytest.raises(ValueError, match="k"):
        pred.top_k(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="k"):
        pred.top_k("3")  # type: ignore[arg-type]


def test_concat_joins_parts_that_have_the_same_columns():
    a = Predictions(labels=[1, 2], scores=[0.5, 0.6], image_ids=[10, 10], xywh=BOXES[:2])
    b = Predictions(labels=[3], scores=[0.7], image_ids=[20], xywh=BOXES[2:])
    joined = Predictions.concat([a, b, a])
    assert isinstance(joined, Predictions) and joined.labels.tolist() == [1, 2, 3, 1, 2]
    assert joined.xywh.tolist() == [*BOXES, *BOXES[:2]] and joined.scores.tolist() == [0.5, 0.6, 0.7, 0.5, 0.6]
    assert Predictions.concat((a, b)).labels.tolist() == [1, 2, 3]
    assert len(Predictions.concat([])) == 0 and Predictions.concat([a]).to_records() == a.to_records()
    assert Predictions.concat([a, Predictions(labels=[])]).labels.tolist() == [1, 2], "an empty part adds nothing"
    with pytest.raises(ValueError, match="1 of 2 parts have a scores column"):
        Predictions.concat([a, Predictions(labels=[3], image_ids=[20], xywh=BOXES[2:])])
    with pytest.raises(TypeError, match="list of Predictions, got Annotations at position 1"):
        Predictions.concat([a, Annotations(labels=[1])])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="list of Predictions, got Predictions"):
        Predictions.concat(a)  # type: ignore[arg-type]


def test_map_labels_relabels_and_drops():
    pred = Predictions(labels=[0, 1, 2, 1], scores=[0.1, 0.2, 0.3, 0.4])
    mapped = pred.map_labels({0: 1, 1: 2, 2: None})
    assert mapped.labels.tolist() == [1, 2, 2] and mapped.scores.tolist() == [0.1, 0.2, 0.4]
    assert pred.map_labels({}).labels.tolist() == [0, 1, 2, 1] and pred.map_labels({9: 3}).labels.tolist() == [
        0,
        1,
        2,
        1,
    ]
    assert pred.map_labels({np.int64(1): np.int64(7)}).labels.tolist() == [0, 7, 2, 7]
    assert pred.labels.tolist() == [0, 1, 2, 1], "the original is unchanged"
    with pytest.raises(ValueError, match="map_labels"):
        pred.map_labels({1: -1})
    with pytest.raises(TypeError, match="map_labels"):
        pred.map_labels({"cat": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        pred.map_labels([(1, 2)])  # type: ignore[arg-type]


# ------------------------------------------------------- Image and Dataset


def test_a_dataset_reads_as_a_list_of_images(gt):
    assert isinstance(gt, Dataset) and len(gt) == 3
    assert repr(gt) == "Dataset(3 images, 4 annotations, 3 classes)"
    assert isinstance(gt[0], Image) and [gt[i].id for i in range(3)] == [10, 20, 30]
    assert gt[-1].id == 30 and gt[np.int64(1)].id == 20
    assert [image.id for image in gt] == [10, 20, 30] and all(isinstance(image, Image) for image in gt)
    part = gt[1:]
    assert isinstance(part, Dataset) and [image.id for image in part] == [20, 30]
    assert part.annotations.ids.tolist() == [103, 104] and list(part.classes) == [1, 2, 3]
    assert [image.id for image in gt[::2]] == [10, 30] and len(gt[3:]) == 0
    assert_brackets_take_only_a_position_or_a_slice(gt)
    # An image id is not a position: brackets never take one.
    with pytest.raises(IndexError):
        gt[10]
    assert gt.get(image_id=10).id == 10 and gt.get(image_id=np.int64(30)).id == 30
    assert gt.get(image_id=20.0).id == 20
    with pytest.raises(KeyError, match="no image has id 99"):
        gt.get(image_id=99)
    with pytest.raises(TypeError):
        gt.get(10)  # type: ignore[misc]
    with pytest.raises(ValueError, match="image_id"):
        gt.get(image_id=-1)
    with pytest.raises(TypeError, match="image_id"):
        gt.get(image_id="a.jpg")  # type: ignore[arg-type]


def test_an_image_reads_every_fact(gt):
    a, b, c = gt
    assert (a.id, a.file_name, a.width, a.height) == (10, "a.jpg", W, H)
    assert (a.license, a.coco_url, a.flickr_url) == (3, "http://example.com/a.jpg", "http://flickr.example/a")
    assert a.date_captured == "2020-01-02" and a.extra == {"split": "val"}
    assert a.absent_labels == [] and a.partial_labels == []
    assert (b.absent_labels, b.partial_labels, b.extra) == ([3], [2], {})
    assert (b.license, b.coco_url, b.flickr_url, b.date_captured) == (None, None, None, None)
    assert (c.id, c.file_name, c.width, c.height) == (30, None, None, None)
    # Reading None changes nothing that is written back: the record had no
    # such key, and has none.
    assert gt.to_dict()["images"][2] == {"id": 30}
    assert repr(a) == f"Image(id=10, {W}x{H}, 2 objects)" and repr(c) == "Image(id=30, 0 objects)"
    a.extra["split"] = "train"
    a.absent_labels.append(1)
    assert a.extra == {"split": "val"} and a.absent_labels == []
    with pytest.raises(AttributeError):
        a.width = 1  # type: ignore[misc]
    assert isinstance(a.annotations, Annotations) and a.annotations.ids.tolist() == [101, 102]
    assert b.annotations.labels.tolist() == [3, 2] and len(c.annotations) == 0
    assert a.annotations.image_ids.tolist() == [10, 10]


def test_dataset_annotations_are_every_object(gt):
    rows = gt.annotations
    assert isinstance(rows, Annotations) and len(rows) == 4
    assert rows.ids.tolist() == [101, 102, 103, 104] and rows.image_ids.tolist() == [10, 10, 20, 20]
    assert rows.labels.tolist() == [1, 2, 3, 2] and rows.crowd.tolist() == [False, True, False, False]
    # A row with no box is NaN, and a row with no area too.
    assert rows.xywh[:3].tolist() == BOXES and np.isnan(rows.xywh[3]).all() and np.isnan(rows.xyxy[3]).all()
    assert rows.cxcywh[0].tolist() == cxcywh(BOXES[0])
    assert rows.area[:3].tolist() == [480.0, 200.0, 32.0] and np.isnan(rows.area[3])
    # Keypoints are an array only when every row has the same number of them.
    assert rows.keypoints is None
    people = rows.filter(labels=1)
    assert people.keypoints.shape == (1, 2, 3) and people.keypoints.tolist() == [[[12, 22, 2], [30, 30, 1]]]
    # Masks: the polygon is drawn on its image, the RLE is the file's, and a row
    # with no mask holds an empty mask of no size.
    masks = rows.masks
    assert isinstance(masks, Masks) and len(masks) == 4
    assert masks.sizes.tolist() == [[H, W], [H, W], [0, 0], [0, 0]] and masks.area.tolist() == [480, 200, 0, 0]
    assert np.array_equal(masks[1].to_arrays()[0], BLOCK)
    assert masks[:2].to_arrays().shape == (2, H, W)
    assert gt[0].annotations.masks.xyxy.tolist() == [[10, 20, 40, 36], [30, 5, 50, 15]]
    with pytest.raises(ValueError, match="same size"):
        masks.to_arrays()
    assert rows.to_records() == DATA["annotations"]


def test_a_dataset_round_trips_through_a_dict_a_file_and_a_pickle(gt, tmp_path):
    out = gt.to_dict()
    assert out["annotations"] == DATA["annotations"] and out["categories"] == [
        {**c, **({"isthing": True} if "isthing" in c else {})} for c in DATA["categories"]
    ]
    assert out["images"] == DATA["images"], "an image given without a key has none"
    assert Dataset.from_dict(out).to_dict() == out
    out["annotations"].clear()
    assert len(gt.to_dict()["annotations"]) == 4, "a new dict each call"
    path = tmp_path / "gt.json"
    assert gt.save(path) is None
    loaded = Dataset.load(path)
    assert loaded.to_dict() == gt.to_dict()
    assert Dataset.load(str(path)).to_dict() == gt.to_dict()
    assert loaded.annotations.masks.area.tolist() == [480, 200, 0, 0]
    back = roundtrip(gt)
    assert isinstance(back, Dataset) and back.to_dict() == gt.to_dict()
    assert back.annotations.masks.sizes.tolist() == gt.annotations.masks.sizes.tolist()
    with_parents = roundtrip(Dataset.from_dict(DATA))
    assert with_parents.classes[2].parents == ["animal"]


def test_an_image_pickles_with_its_objects_and_classes(gt):
    image = roundtrip(gt[1])
    assert isinstance(image, Image) and (image.id, image.absent_labels, image.partial_labels) == (20, [3], [2])
    assert image.annotations.to_records() == DATA["annotations"][2:]
    first = roundtrip(gt[0])
    assert first.extra == {"split": "val"} and first.annotations.masks.area.tolist() == [480, 200]


def test_dataset_load_and_from_dict_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.json"):
        Dataset.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2")
    with pytest.raises(ValueError):
        Dataset.load(bad)
    with pytest.raises(TypeError):
        Dataset.from_dict([DATA])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"annotations\[1\]: field 'bbox'"):
        Dataset.from_dict({**DATA, "annotations": [DATA["annotations"][0], {**DATA["annotations"][1], "bbox": [1, 2]}]})
    with pytest.raises(ValueError, match=r"images\[0\]: field 'id'"):
        Dataset.from_dict({**DATA, "images": [{"id": "ten"}]})
    with pytest.raises(ValueError, match="category id 1 appears more than once"):
        Dataset.from_dict({**DATA, "categories": [{"id": 1, "name": "a"}, {"id": 1, "name": "b"}]})
    with pytest.raises(OSError, match="nowhere"):
        Dataset.from_dict(DATA).save(tmp_path / "nowhere" / "gt.json")
    assert len(Dataset.from_dict({})) == 0


def test_a_dataset_warns_once_at_load(tmp_path):
    twice = {**DATA, "annotations": [DATA["annotations"][0], DATA["annotations"][0]]}
    with pytest.warns(hotcoco.DatasetWarning, match="duplicate annotation id") as caught:
        gt = Dataset.from_dict(twice)
    assert len(caught) == 1
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(twice))
    with pytest.warns(hotcoco.DatasetWarning, match="duplicate annotation id"):
        Dataset.load(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(roundtrip(gt)) == 3 and len(gt.filter(labels=1)) == 3 and len(gt[0:1]) == 1
        assert roundtrip(gt[0]).id == 10
        gt.to_dict(), gt.annotations, gt.classes


def test_dataset_filter_drops_objects_and_keeps_images(gt):
    """Filtering to one class must keep an image left with no objects: a
    prediction on it is still a false positive. Only ``image_ids`` names images."""
    people = gt.filter(labels=1)
    assert isinstance(people, Dataset)
    assert [image.id for image in people] == [10, 20, 30], "every image is kept"
    assert people.annotations.ids.tolist() == [101] and len(people[1].annotations) == 0
    assert list(people.classes) == [1, 2, 3], "the class list is kept whole"
    nothing = gt.filter(labels=[])
    assert len(nothing) == 3 and len(nothing.annotations) == 0

    one = gt.filter(image_ids=20)
    assert [image.id for image in one] == [20] and one.annotations.ids.tolist() == [103, 104]
    assert [image.id for image in gt.filter(image_ids=[30, 10, 99])] == [10, 30], "file order"
    assert len(gt.filter(image_ids=[])) == 0
    both = gt.filter(image_ids=[10, 20], labels=2)
    assert [image.id for image in both] == [10, 20] and both.annotations.ids.tolist() == [102, 104]
    empty_image = gt.filter(image_ids=20, labels=1)
    assert [image.id for image in empty_image] == [20] and len(empty_image.annotations) == 0
    assert len(gt) == 3 and len(gt.annotations) == 4, "the original is unchanged"


def test_dataset_filter_takes_an_array_or_a_function_over_annotations(gt):
    ids = lambda ds: ds.annotations.ids.tolist()  # noqa: E731
    assert ids(gt.filter()) == [101, 102, 103, 104] and len(gt.filter()) == 3
    big = gt.filter(lambda a: a.area > 100)
    assert ids(big) == [101, 102] and [image.id for image in big] == [10, 20, 30], "every image is kept"
    assert ids(gt.filter(gt.annotations.crowd)) == [102]
    assert ids(gt.filter([True, False, False, True])) == [101, 104]
    assert ids(gt.filter(lambda a: ~a.crowd, labels=[2, 3])) == [103, 104], "positional and keywords both hold"
    assert ids(gt.filter(lambda a: a.area > 100, image_ids=10, labels=2)) == [102]
    assert ids(gt.filter(~gt.annotations.crowd).filter(labels=2)) == [104], "filter chains"
    seen = []
    gt.filter(lambda a: seen.append(a) or np.ones(len(a), dtype=bool))
    assert len(seen) == 1 and seen[0] is gt.annotations, "the function is given gt.annotations"
    animals = gt.classes.filter(supercategory="animal")
    assert ids(gt.filter(labels=animals)) == [102, 103, 104], "a Classes means its labels"
    assert ids(gt.filter(labels=gt.classes.filter(frequency="r"), image_ids=20)) == [104]
    with pytest.raises(ValueError, match="4"):
        gt.filter([True, False, True])  # one entry per annotation, not per image
    with pytest.raises(TypeError, match="bool"):
        gt.filter(np.arange(4))
    with pytest.raises(TypeError, match="bool"):
        gt.filter(1)  # a label is a keyword
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        gt.filter(supercategory="animal")  # pick the classes, then pass them as labels
    with pytest.raises(ValueError, match=r"image_ids\[0\]"):
        gt.filter(image_ids=[-1])
    with pytest.raises(TypeError, match="image_ids"):
        gt.filter(image_ids=animals)


def test_the_classes_are_immutable_and_have_no_public_constructor():
    for cls in (Masks, Class, Classes, Image, Dataset):
        with pytest.raises(TypeError, match="cannot create"):
            cls()
    rows = Annotations(labels=[1])
    for obj, name in ((rows, "labels"), (Predictions(labels=[1]), "scores"), (Masks.from_arrays(STACK), "area")):
        with pytest.raises(AttributeError):
            setattr(obj, name, None)


def test_a_pickle_refuses_a_number_it_would_lose():
    """The pickled form is JSON, which has no NaN or infinity. A row holding one is
    refused by name; it does not come back as a row with no value."""
    for rows, column in [
        (Predictions(labels=[1, 2], scores=[0.5, float("inf")]), "scores"),
        (Annotations(labels=[1, 2], area=[1.0, float("nan")]), "areas"),
        (Annotations(labels=[1, 2], xywh=[BOXES[0], [0.0, 0.0, float("inf"), 1.0]]), "boxes"),
    ]:
        with pytest.raises(ValueError, match=f"row 1 holds .* in {column}"):
            pickle.dumps(rows)
    # A row with no value is not a number to lose: annotation 104 has no box and no area.
    gt = Dataset.from_dict(DATA)
    assert np.isnan(roundtrip(gt.annotations).area[3]) and np.isnan(roundtrip(gt).annotations.xywh[3]).all()


# ------------------------------------------------- save writes what it holds

# One record of each kind with every optional field, and one with none: what a
# saved file must hold again, key for key.
SOURCE = {
    "info": {"description": "a source file", "year": 2024},
    "licenses": [{"id": 3, "name": "CC"}],
    "images": [
        {**DATA["images"][0], "neg_category_ids": [], "not_exhaustive_category_ids": [2]},
        {"id": 20, "file_name": "", "width": 0, "height": H},  # a key that holds what no key means
        {"id": 30},
    ],
    "categories": [*DATA["categories"], {"id": 4}],
    "annotations": [
        {**DATA["annotations"][0], "obb": [20.0, 30.0, 10.0, 5.0, 0.5], "is_group_of": True, "track": {"id": 7}},
        DATA["annotations"][1],
        {"id": 103, "image_id": 20, "category_id": 3, "iscrowd": 0},
    ],
}


@pytest.mark.filterwarnings("ignore:.*without a name:hotcoco.DatasetWarning")
def test_a_saved_dataset_is_its_source_as_json(tmp_path):
    """``save`` writes the records the dataset holds: no ``null`` for a field a
    record lacks, ``iscrowd`` as 0 or 1, and no key the source did not have."""
    source, out = tmp_path / "source.json", tmp_path / "out.json"
    source.write_text(json.dumps(SOURCE))
    Dataset.load(source).save(out)
    assert json.loads(out.read_text()) == SOURCE
    assert "null" not in out.read_text() and "false" not in out.read_text()
    Dataset.from_dict(copy.deepcopy(SOURCE)).save(out)
    assert json.loads(out.read_text()) == SOURCE
    # ``to_dict`` is the same records: an image given without a key has none.
    assert Dataset.load(source).to_dict() == SOURCE
    assert Dataset.from_dict(copy.deepcopy(SOURCE)).to_dict() == SOURCE
    assert roundtrip(Dataset.load(source)).to_dict() == SOURCE


def test_saved_predictions_are_their_source_as_json(tmp_path):
    out = tmp_path / "out.json"
    records = [
        *RECORDS,
        {"image_id": 20, "category_id": 1, "segmentation": BLOCK_RLE, "score": 0.5, "iscrowd": 1, "area": 200.0},
        {"image_id": 20, "category_id": 1, "keypoints": [1.0, 2.0, 2.0], "num_keypoints": 1, "score": 0.25},
    ]
    source = tmp_path / "source.json"
    source.write_text(json.dumps(records))
    Predictions.load(source).save(out)
    assert json.loads(out.read_text()) == records
    with_ids = [{**r, "id": i + 5} for i, r in enumerate(records)]
    Predictions.from_records(with_ids).save(out)
    assert json.loads(out.read_text()) == with_ids
    # Built from arrays: a column that was not given is not written.
    built = Predictions(labels=[1, 2], xywh=[[0, 0, 4, 4], [1, 1, 2, 2]], scores=[0.5, 0.25], crowd=[False, True])
    built.save(out)
    want = [
        {"category_id": 1, "bbox": [0.0, 0.0, 4.0, 4.0], "score": 0.5},
        {"category_id": 2, "bbox": [1.0, 1.0, 2.0, 2.0], "score": 0.25, "iscrowd": 1},
    ]
    assert json.loads(out.read_text()) == want == built.to_records()


def test_saved_mask_predictions_load_in_pycocotools(tmp_path):
    """A mask result has no ``bbox``; written as ``null`` it broke ``loadRes``."""
    coco = pytest.importorskip("pycocotools.coco")
    gt_path, out = tmp_path / "gt.json", tmp_path / "pred.json"
    Dataset.from_dict(copy.deepcopy(DATA)).save(gt_path)
    stack = np.zeros((2, H, W), dtype=bool)
    stack[0, 5:15, 30:50] = True
    stack[1, 0:4, 0:4] = True
    Predictions(labels=[2, 3], masks=stack, scores=[0.9, 0.5], image_ids=[10, 20]).save(out)
    written = json.loads(out.read_text())
    assert [sorted(r) for r in written] == [["category_id", "image_id", "score", "segmentation"]] * 2
    results = coco.COCO(str(gt_path)).loadRes(str(out))
    assert [a["area"] for a in results.dataset["annotations"]] == [200, 16]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_save_refuses_a_number_json_cannot_hold(tmp_path, bad):
    """As a pickle does, and in its words: ``null`` would lose the value."""
    out = tmp_path / "out.json"
    box = Predictions(labels=[1], xyxy=[[0, 0, bad, 5]], scores=[0.5])
    with pytest.raises(ValueError, match="row 0 holds (NaN|inf) in boxes, which JSON cannot write") as saved:
        box.save(out)
    with pytest.raises(ValueError) as pickled:
        pickle.dumps(box)
    assert str(saved.value) in str(pickled.value)
    assert not out.exists()
    if bad == float("inf"):
        with pytest.raises(ValueError, match="row 0 holds inf in scores"):
            Predictions(labels=[1], scores=[bad]).save(out)
    data = copy.deepcopy(DATA)
    data["annotations"][0]["area"] = bad
    with pytest.raises(ValueError, match="row 0 holds (NaN|inf) in areas"):
        Dataset.from_dict(data).save(out)


# ------------------------------------------------------------ smaller rules


@pytest.mark.parametrize("cls", [Annotations, Predictions])
def test_objects_with_no_rows_keep_their_columns_in_a_pickle(cls):
    scores = {"scores": []} if cls is Predictions else {}
    empty = cls(
        labels=[],
        xyxy=np.zeros((0, 4)),
        masks=np.zeros((0, 4, 4), dtype=bool),
        image_ids=[],
        area=[],
        keypoints=np.zeros((0, 2, 3)),
        **scores,
    )
    for back in (roundtrip(empty), roundtrip(roundtrip(empty))):
        assert back.xyxy.shape == (0, 4) and len(back.masks) == 0 and back.image_ids.shape == (0,)
        assert back.area.shape == (0,)
        if cls is Predictions:
            assert back.scores.shape == (0,)
    bare = roundtrip(cls(labels=[]))
    assert bare.xyxy is None and bare.masks is None and bare.image_ids is None and bare.area is None
    sliced = roundtrip(cls(labels=[1], xyxy=[[0, 0, 1, 1]], image_ids=[4])[:0])
    assert sliced.xyxy.shape == (0, 4) and sliced.image_ids.shape == (0,) and sliced.masks is None


def test_a_position_too_large_for_any_list_is_an_index_error(gt):
    rows = [gt, gt.annotations, Predictions.from_records(RECORDS), Masks.from_arrays(STACK)]
    for obj in rows:
        for key in (10**30, -(10**30)):
            with pytest.raises(IndexError, match="out of range"):
                obj[key]


@pytest.mark.parametrize("cls", [Annotations, Predictions])
@pytest.mark.parametrize("column", ["labels", "image_ids"])
def test_an_integer_column_holds_what_an_int64_array_can(cls, column):
    """So that anything built can be read back."""
    columns = {"labels": [1], "image_ids": [2]}
    columns[column] = np.array([2**63], dtype=np.uint64)
    with pytest.raises(ValueError, match=rf"{column} holds 9223372036854775808, which does not fit an int64 array"):
        cls(**columns)
    columns[column] = np.array([2**63 - 1], dtype=np.uint64)
    assert getattr(cls(**columns), column).tolist() == [2**63 - 1]


def test_filter_takes_any_iterable_of_ints(gt):
    pred = Predictions.from_records(RECORDS)
    for spell in (set, frozenset, tuple, iter, lambda ids: (i for i in ids), lambda ids: dict.fromkeys(ids).keys()):
        assert pred.filter(labels=spell([2, 3])).to_records() == RECORDS[1:]
        assert pred.filter(image_ids=spell([20])).to_records() == RECORDS[2:]
        assert gt.annotations.filter(labels=spell([1, 3])).ids.tolist() == [101, 103]
        assert len(gt.filter(image_ids=spell([10, 30]))) == 2
        assert len(gt.filter(labels=spell([2])).annotations) == 2
        assert list(gt.classes.filter(labels=spell([1, 2]))) == [1, 2]
    assert pred.filter(image_ids=range(10, 11)).to_records() == RECORDS[:2]
    for bad in ("12", b"12", {1: 2}):
        with pytest.raises((TypeError, ValueError)):
            pred.filter(labels=bad)
    with pytest.raises(ValueError):
        pred.filter(labels={1.5})


# ------------------------------------------------- The verbs COCO has too
#
# `split`, `sample`, `merge`, `stats`, and `healthcheck` are held to what the
# `COCO` method gives for the same data, then `map_labels`.


def verb_data(seed=0, n_images=37):
    """Images that differ in the keys they have, objects on most of them, one
    object on an image the dataset lacks, and a class with no objects."""
    rng = np.random.default_rng(seed)
    images = []
    for i in range(1, n_images + 1):
        image = {"id": i * 3, "width": 640, "height": 480, "file_name": f"{i}.jpg"}
        if i % 4 == 0:
            del image["file_name"]
        if i % 5 == 0:
            del image["height"], image["width"]
        if i % 6 == 0:
            image["neg_category_ids"] = [4]
            image["camera"] = "left"
        images.append(image)
    annotations = []
    for image in images[:-2]:
        for _ in range(int(rng.integers(0, 5))):
            x, y, w, h = (float(v) for v in rng.uniform(4, 200, size=4))
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image["id"],
                    "category_id": int(rng.integers(1, 4)),
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": int(rng.random() < 0.1),
                }
            )
    annotations.append({"id": 9000, "image_id": 7, "category_id": 1, "bbox": [1.0, 2.0, 3.0, 4.0], "iscrowd": 0})
    categories = [
        {"id": 1, "name": "person", "supercategory": "person"},
        {"id": 2, "name": "cat", "supercategory": "animal"},
        {"id": 3, "name": "dog", "supercategory": "animal"},
        {"id": 4, "name": "kite"},
    ]
    return {"images": images, "annotations": annotations, "categories": categories}


def both(data):
    return hotcoco.COCO(copy.deepcopy(data)), Dataset.from_dict(copy.deepcopy(data))


def assert_is_the_part(part, legacy, data):
    """`part` holds the images `legacy` does, each as its source dict, and
    `legacy`'s annotations and categories."""
    out = part.to_dict()
    ids = [image["id"] for image in legacy.dataset["images"]]
    assert [image["id"] for image in out["images"]] == ids
    assert out["images"] == [image for image in data["images"] if image["id"] in set(ids)], "keys as given"
    assert out["annotations"] == legacy.dataset["annotations"]
    assert out["categories"] == legacy.dataset["categories"] == data["categories"], "the whole class list"


def assert_still_a_dataset(dataset, tmp_path):
    """A dataset a verb returned saves, loads, and pickles as itself."""
    assert isinstance(dataset, Dataset)
    path = tmp_path / "verb.json"
    dataset.save(path)
    assert Dataset.load(path).to_dict() == dataset.to_dict()
    back = roundtrip(dataset)
    assert back.to_dict() == dataset.to_dict()
    assert [back.classes[c].parents for c in back.classes] == [dataset.classes[c].parents for c in dataset.classes]


def raised(call):
    with pytest.raises(Exception) as caught:
        call()
    return type(caught.value), str(caught.value)


SEEDS = [0, 1, 7, 42, 2**64 - 1]


@pytest.mark.parametrize(
    "fractions", [(), (0.2,), (0.0,), (1.0,), (0.29,), (0.33, 0.33), (0.5, 0.5), (0.125, 0.0), (0.0, 1.0)]
)
def test_split_deals_the_images_as_coco_does(fractions, tmp_path):
    data = verb_data()
    coco, gt = both(data)
    for seed in SEEDS:
        want, got = coco.split(*fractions, seed=seed), gt.split(*fractions, seed=seed)
        assert isinstance(got, tuple) and len(got) == len(want) == (3 if len(fractions) == 2 else 2)
        for part, legacy in zip(got, want):
            assert_is_the_part(part, legacy, data)
        assert sum(len(part) for part in got) == len(gt)
    for part in gt.split(*fractions):
        assert_still_a_dataset(part, tmp_path)
    assert gt.to_dict() == Dataset.from_dict(data).to_dict(), "the original is unchanged"


def test_split_defaults_and_errors():
    data = verb_data(1)
    coco, gt = both(data)
    train, val = gt.split()
    assert (len(train), len(val)) == (30, 7)
    for part, legacy in zip(gt.split(), coco.split(val_frac=0.2, test_frac=None, seed=42)):
        assert_is_the_part(part, legacy, data)
    for part, legacy in zip(gt.split(0.25, 0.25, 3), coco.split(val_frac=0.25, test_frac=0.25, seed=3)):
        assert_is_the_part(part, legacy, data)
    for args in [
        (-0.1,),
        (1.5,),
        (float("nan"),),
        (0.5, -0.5),
        (0.9, 0.9),
        ("half",),
        (0.2, None, -1),
        (0.2, None, 1.5),
    ]:
        kind, message = raised(lambda: gt.split(*args))
        assert (kind, message) == raised(lambda: coco.split(*args)), args
        assert kind in (ValueError, TypeError)
    with pytest.raises(ValueError, match="val_frac must be between 0 and 1"):
        gt.split(2)


@pytest.mark.parametrize(
    "pick", [{"n": 0}, {"n": 5}, {"n": 1000}, {"frac": 0.0}, {"frac": 0.29}, {"frac": 0.5}, {"frac": 1.0}]
)
def test_sample_picks_the_images_coco_does(pick, tmp_path):
    data = verb_data(2)
    coco, gt = both(data)
    for seed in SEEDS:
        assert_is_the_part(gt.sample(**pick, seed=seed), coco.sample(**pick, seed=seed), data)
    assert_is_the_part(gt.sample(**pick), coco.sample(**pick, seed=42), data)
    assert_still_a_dataset(gt.sample(**pick), tmp_path)


def test_sample_errors_and_n_past_the_end():
    data = verb_data(3)
    coco, gt = both(data)
    assert len(gt.sample(n=1000)) == len(gt) == len(coco.sample(n=1000).dataset["images"])
    assert_is_the_part(gt.sample(4, None, 9), coco.sample(4, None, 9), data)
    for pick in [
        {"frac": -0.1},
        {"frac": 1.5},
        {"frac": float("nan")},
        {"n": -1},
        {"n": 1.5},
        {"frac": "half"},
        {"seed": -1},
    ]:
        kind, message = raised(lambda: gt.sample(**pick))
        assert (kind, message) == raised(lambda: coco.sample(**pick)), pick
    with pytest.raises(ValueError, match="frac must be between 0 and 1"):
        gt.sample(frac=1.5)


def with_images_from(data, by):
    """A copy of `data` with every image id raised by `by`."""
    data = copy.deepcopy(data)
    for image in data["images"]:
        image["id"] += by
    for ann in data["annotations"]:
        ann["image_id"] += by
    return data


def test_concat_keeps_the_image_ids_that_predictions_name():
    data = verb_data(7)
    gt = Dataset.from_dict(copy.deepcopy(data))
    train, val = gt.split(0.3, seed=1)
    joined = Dataset.concat([val, train]).to_dict()
    for key in ("images", "annotations"):
        assert joined[key] == val.to_dict()[key] + train.to_dict()[key]

    def perfect(dataset):
        anns = dataset.to_dict()["annotations"]
        return Predictions.from_records(
            [{**{k: a[k] for k in ("image_id", "category_id", "bbox")}, "score": 0.9} for a in anns if not a["iscrowd"]]
        )

    def ap(gt, pred):
        evaluator = hotcoco.detection.DetectionEval("box")
        evaluator.update(gt, pred)
        return evaluator.compute().metrics["AP"]

    data["annotations"].pop()  # an object on an image the dataset lacks
    one = Dataset.from_dict(copy.deepcopy(data))
    two = Dataset.from_dict(with_images_from(data, 1000))
    alone = ap(one, perfect(one))
    assert alone > 0.99
    assert ap(Dataset.concat([one, two]), Predictions.concat([perfect(one), perfect(two)])) == pytest.approx(alone)

    part = one.filter(image_ids=[6, 9])
    with pytest.raises(ValueError, match=r"datasets 1 and 2 both have an image with id 6 .* dataset: 2\)"):
        Dataset.concat([two, one, part])


def test_merge_joins_datasets_by_the_rules_of_coco(tmp_path):
    first, second, third = verb_data(4), verb_data(5, n_images=11), verb_data(6, n_images=5)
    # The same classes under other ids, which a merge matches by name.
    for category in second["categories"]:
        category["id"] += 10
    for ann in second["annotations"]:
        ann["category_id"] += 10
    second["categories"].reverse()
    legacy = [hotcoco.COCO(copy.deepcopy(d)) for d in (first, second, third)]
    # `COCO.merge` offsets the image ids, which end at 37 * 3 and 11 * 3 more.
    second, third = with_images_from(second, 111), with_images_from(third, 144)
    native = [Dataset.from_dict(copy.deepcopy(d)) for d in (first, second, third)]
    native[0] = Dataset.from_dict({**copy.deepcopy(first), "info": {"description": "first"}})
    want, merged = hotcoco.COCO.merge(legacy), Dataset.concat(native)
    out = merged.to_dict()
    assert len(merged) == 37 + 11 + 5 and out["info"] == {"description": "first"}
    assert [image["id"] for image in out["images"]] == [image["id"] for image in want.dataset["images"]]
    assert out["annotations"] == want.dataset["annotations"]
    assert out["categories"] == want.dataset["categories"] == first["categories"]
    assert out["images"] == first["images"] + second["images"] + third["images"]
    assert merged.to_dict() == Dataset.concat(tuple(native)).to_dict(), "any sequence"
    assert_still_a_dataset(merged, tmp_path)
    assert native[0].to_dict()["images"] == first["images"], "the parts are unchanged"

    assert Dataset.concat([native[2]]).to_dict() == native[2].to_dict()
    assert Dataset.concat([]).to_dict() == hotcoco.COCO.merge([]).dataset

    # The first dataset's class list, with the parents it was given.
    with_parents = Dataset.from_dict(with_images_from(third, 144))
    assert Dataset.concat([with_parents, native[2]]).classes[2].parents == ["animal"]

    fewer = copy.deepcopy(third)
    fewer["categories"].pop()
    renamed = copy.deepcopy(third)
    renamed["categories"][0]["name"] = "other"
    regrouped = copy.deepcopy(third)
    regrouped["categories"][1]["supercategory"] = "pet"
    for other in (fewer, renamed, regrouped):
        kind, message = raised(lambda: Dataset.concat([native[2], Dataset.from_dict(copy.deepcopy(other))]))
        assert kind is ValueError and message.startswith("Cannot merge")
        assert (kind, message) == raised(lambda: hotcoco.COCO.merge([legacy[2], hotcoco.COCO(copy.deepcopy(other))]))
    for bad in ([1], [legacy[2]], 3, None):
        with pytest.raises(TypeError):
            Dataset.concat(bad)  # type: ignore[arg-type]
    for bad in ([1], [native[2]], 3, None):
        with pytest.raises(TypeError):
            hotcoco.COCO.merge(bad)  # type: ignore[arg-type]


def test_merge_and_concat_remap_lvis_image_category_lists():
    first = {
        "images": [{"id": 1, "width": 64, "height": 64, "neg_category_ids": [2], "not_exhaustive_category_ids": [3]}],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "person"},
            {"id": 2, "name": "cat", "supercategory": "animal"},
            {"id": 3, "name": "dog", "supercategory": "animal"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0.0, 0.0, 10.0, 10.0], "area": 100.0, "iscrowd": 0}
        ],
    }
    second = {
        "images": [
            {"id": 2, "width": 64, "height": 64, "neg_category_ids": [10, 30], "not_exhaustive_category_ids": [20]}
        ],
        "categories": [
            {"id": 30, "name": "dog", "supercategory": "animal"},
            {"id": 10, "name": "person", "supercategory": "person"},
            {"id": 20, "name": "cat", "supercategory": "animal"},
        ],
        "annotations": [
            {"id": 1, "image_id": 2, "category_id": 20, "bbox": [0.0, 0.0, 10.0, 10.0], "area": 100.0, "iscrowd": 0}
        ],
    }

    coco_merged = hotcoco.COCO.merge([hotcoco.COCO(copy.deepcopy(first)), hotcoco.COCO(copy.deepcopy(second))])
    assert coco_merged.dataset["images"][0]["neg_category_ids"] == [2]
    assert coco_merged.dataset["images"][0]["not_exhaustive_category_ids"] == [3]
    assert coco_merged.dataset["images"][1]["neg_category_ids"] == [1, 3]
    assert coco_merged.dataset["images"][1]["not_exhaustive_category_ids"] == [2]

    native_merged = Dataset.concat([Dataset.from_dict(copy.deepcopy(first)), Dataset.from_dict(copy.deepcopy(second))])
    assert native_merged[0].absent_labels == [2]
    assert native_merged[0].partial_labels == [3]
    assert native_merged[1].absent_labels == [1, 3]
    assert native_merged[1].partial_labels == [2]


@pytest.mark.parametrize("broken", [False, True])
def test_stats_and_healthcheck_are_what_coco_returns(broken):
    data = verb_data(7)
    if broken:
        data["annotations"][0]["image_id"] = 999
        data["annotations"][1]["bbox"] = [0.0, 0.0, -4.0, 2.0]
        data["annotations"][2]["category_id"] = 77
        data["categories"].append({"id": 9})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hotcoco.HotcocoWarning)
        coco, gt = both(data)
        parts = zip(gt.split(0.5, seed=3), coco.split(0.5, seed=3))
    for native, legacy in [(gt, coco), *parts]:
        stats = native.stats()
        assert stats == legacy.stats() and type(stats) is dict
        assert stats["image_count"] == len(native) and type(stats["per_category"]) is list
        health = native.healthcheck()
        assert health == legacy.healthcheck()
        assert list(health) == ["errors", "warnings", "summary"]
        assert health["summary"]["num_images"] == len(native)
    codes = {finding["code"] for finding in gt.healthcheck()["errors"]}
    assert ("orphan_category_id" in codes) == broken, codes
    assert gt.stats() is not gt.stats(), "a new dict each call"
    with pytest.raises(TypeError):
        gt.healthcheck(gt)  # type: ignore[call-arg]


def class_list(dataset):
    return [(dataset.classes[c].label, dataset.classes[c].name) for c in dataset.classes]


def test_dataset_map_labels_moves_objects_and_their_classes(gt, tmp_path):
    assert class_list(gt) == [(1, "person"), (2, "cat"), (3, "dog")]
    assert gt.annotations.labels.tolist() == [1, 2, 3, 2]
    before = gt.to_dict()

    assert gt.map_labels({}).to_dict() == before and gt.map_labels({2: 2}).to_dict() == before

    # Onto a class that stays: the objects join it.
    joined = gt.map_labels({3: 2})
    assert joined.annotations.labels.tolist() == [1, 2, 2, 2]
    assert class_list(joined) == [(1, "person"), (2, "cat")]
    assert len(joined) == 3 and joined.annotations.ids.tolist() == [101, 102, 103, 104]

    # To a label that is no class: the class is renumbered and keeps its facts.
    moved = gt.map_labels({2: 9})
    assert moved.annotations.labels.tolist() == [1, 9, 3, 9]
    assert class_list(moved) == [(1, "person"), (9, "cat"), (3, "dog")]
    assert (moved.classes[9].frequency, moved.classes[9].synset, moved.classes[9].parents) == (
        "r",
        "cat.n.01",
        ["animal"],
    )
    assert moved.to_dict()["categories"][1] == {**DATA["categories"][1], "id": 9}

    # Dropped: the objects and the class. Every image stays.
    dropped = gt.map_labels({2: None})
    assert dropped.annotations.labels.tolist() == [1, 3] and dropped.annotations.ids.tolist() == [101, 103]
    assert class_list(dropped) == [(1, "person"), (3, "dog")] and len(dropped) == 3
    assert [len(image.annotations) for image in dropped] == [1, 1, 0]

    # Two onto one: a new label takes the first class in list order.
    pets = gt.map_labels({3: 8, 2: 8})
    assert pets.annotations.labels.tolist() == [1, 8, 8, 8]
    assert class_list(pets) == [(1, "person"), (8, "cat")]
    everything = gt.map_labels({2: 1, 3: 1})
    assert everything.annotations.labels.tolist() == [1, 1, 1, 1] and class_list(everything) == [(1, "person")]

    # Every entry at once.
    swapped = gt.map_labels({1: 2, 2: 1})
    assert swapped.annotations.labels.tolist() == [2, 1, 3, 1]
    assert class_list(swapped) == [(2, "person"), (1, "cat"), (3, "dog")]
    shifted = gt.map_labels({np.int64(1): np.int64(2), 2: 3, 3: 4})
    assert shifted.annotations.labels.tolist() == [2, 3, 4, 3]
    assert class_list(shifted) == [(2, "person"), (3, "cat"), (4, "dog")]

    # An image's absent and partial classes move too. Image 20 has dog absent
    # and cat partial.
    assert (moved[1].absent_labels, moved[1].partial_labels) == ([3], [9])
    assert (dropped[1].absent_labels, dropped[1].partial_labels) == ([3], [])
    assert (joined[1].absent_labels, joined[1].partial_labels) == ([], [2]), "cat was not absent, so the pair is not"
    assert (gt.map_labels({3: 5})[1].absent_labels) == [5]

    # The objects go by the rule `Predictions.map_labels` has.
    pred = Predictions.from_records([{**a, "score": 0.5} for a in DATA["annotations"]])
    for mapping in ({3: 2}, {2: 9}, {2: None}, {3: 8, 2: 8}, {1: 2, 2: 1}):
        mapped = gt.map_labels(mapping)
        assert pred.map_labels(mapping).labels.tolist() == mapped.annotations.labels.tolist()
        assert_still_a_dataset(mapped, tmp_path)
    assert gt.to_dict() == before, "the original is unchanged"

    with pytest.raises(KeyError, match=r"\[7, 9\]") as unknown:
        gt.map_labels({7: 1, 1: 2, 9: None})
    assert "evaluator" not in str(unknown.value), "a dataset's labels are not an evaluator's"
    with pytest.raises(ValueError, match="map_labels"):
        gt.map_labels({1: -1})
    with pytest.raises(ValueError, match="map_labels"):
        gt.map_labels({1: True})
    with pytest.raises(TypeError, match="map_labels"):
        gt.map_labels({"cat": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        gt.map_labels([(1, 2)])  # type: ignore[arg-type]


@pytest.mark.parametrize("protocol", ["coco", "lvis"])
def test_a_mapped_dataset_evaluates_as_hand_mapped_records(protocol):
    """23 classes onto 10 is this, smaller: 1 joins 2, 3 and 5 become 9, 4 is
    dropped, 6 stays."""
    rng = np.random.default_rng(11)
    mapping = {1: 2, 3: 9, 4: None, 5: 9}
    by_hand = {1: 2, 2: 2, 3: 9, 5: 9, 6: 6}
    categories = [{"id": c, "name": f"c{c}", "frequency": "rcf"[c % 3]} for c in range(1, 7)]
    images = [{"id": i, "width": 640, "height": 480} for i in range(1, 25)]
    annotations, dets = [], []
    for image in images[:-1]:
        for _ in range(int(rng.integers(1, 7))):
            box = [float(v) for v in rng.uniform(4, 220, size=4)]
            label = int(rng.integers(1, 7))
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image["id"],
                    "category_id": label,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": int(rng.random() < 0.05),
                }
            )
            for _ in range(2):
                jitter = [float(v * rng.uniform(0.85, 1.15)) for v in box]
                guess = label if rng.random() < 0.8 else int(rng.integers(1, 7))
                score = float(rng.integers(0, 12)) / 11
                dets.append({"image_id": image["id"], "category_id": guess, "bbox": jitter, "score": score})
    gt = {"images": images, "annotations": annotations, "categories": categories}

    def relabeled(records):
        kept = [r for r in records if r["category_id"] in by_hand]
        return [{**r, "category_id": by_hand[r["category_id"]]} for r in kept]

    hand = {
        "images": images,
        "annotations": relabeled(annotations),
        "categories": [{**categories[1]}, {**categories[2], "id": 9}, {**categories[5]}],
    }
    mapped = Dataset.from_dict(copy.deepcopy(gt)).map_labels(mapping)
    assert mapped.to_dict() == hand

    coco = hotcoco.COCO(copy.deepcopy(hand))
    legacy = hotcoco.COCOeval(coco, coco.loadRes(relabeled(dets)), "bbox", lvis_style=protocol == "lvis")
    legacy.evaluate()
    legacy.accumulate()
    legacy.summary_lines()
    want = {k: (None if v == -1.0 else v) for k, v in zip(legacy.metric_keys(), legacy.stats)}
    assert want["AP"] > 0.05

    ev = hotcoco.detection.DetectionEval("box", protocol=protocol)
    ev.update(mapped, Predictions.from_records(copy.deepcopy(dets)).map_labels(mapping))
    assert ev.compute().metrics == want
    # Unmapped predictions name classes the mapped dataset lacks.
    unmapped = hotcoco.detection.DetectionEval("box", protocol=protocol)
    unmapped.update(mapped, Predictions.from_records(copy.deepcopy(dets)).filter(labels=[2, 6]))
    assert unmapped.compute().metrics != want


# ---------------------------------------------------------------------------
# 1.6.1: what the adversarial review of the preview found
# ---------------------------------------------------------------------------


def _three_images():
    return Dataset.from_dict(
        {
            "images": [{"id": i, "width": 10, "height": 10} for i in (1, 2, 3)],
            "categories": [{"id": 1, "name": "a"}],
            "annotations": [],
        }
    )


@pytest.mark.parametrize(
    "call", [lambda d: d.split(seed=-1), lambda d: d.sample(n=-1), lambda d: d.sample(n=1, seed=-1)]
)
def test_a_negative_count_or_seed_is_a_bad_value(call):
    """It was ``OverflowError``, the conversion's own."""
    with pytest.raises(ValueError, match=r"must be a whole number from 0 to 2\*\*64 - 1"):
        call(_three_images())


def test_split_and_sample_keep_their_defaults_and_their_wrong_kind():
    gt = _three_images()
    assert [image.id for image in gt.sample(n=2)] == [image.id for image in gt.sample(n=2, seed=42)]
    assert [len(part) for part in gt.split()] == [len(part) for part in gt.split(seed=42)]
    with pytest.raises(ValueError, match="n must be a whole number"):
        gt.sample(n=10**30)
    with pytest.raises(TypeError):
        gt.sample(n=1.5)
    with pytest.raises(TypeError):
        gt.split(seed="a")


@pytest.mark.parametrize("make", [lambda: Annotations(labels=[1]), lambda: Predictions(labels=[1], scores=[0.5])])
def test_filtering_by_a_column_the_objects_lack_is_refused(make):
    """It gave no rows, which reads as "none on that image"."""
    with pytest.raises(ValueError, match="these objects have none"):
        make().filter(image_ids=1)
    assert len(make().filter(labels=1)) == 1


# ---------------------------------------------------------------------------
# 1.6.1, second batch: sample() takes one of n and frac, the types compare by
# value, and combining is concat.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pick, given", [({}, "neither"), ({"n": 1, "frac": 0.5}, "both")])
def test_sample_takes_n_or_frac_and_not_both(pick, given):
    gt = _three_images()
    with pytest.raises(ValueError, match=f"takes n or frac, and got {given}"):
        gt.sample(**pick)


def _objects(**changed):
    columns = {
        "xyxy": np.array([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 3.0, 5.0]]),
        "labels": np.array([1, 2]),
        "image_ids": np.array([10, 11]),
    }
    return {**columns, **changed}


@pytest.mark.parametrize("kind", [Annotations, Predictions])
def test_objects_with_the_same_columns_are_equal(kind):
    scores = {"scores": np.array([0.9, 0.2])} if kind is Predictions else {}
    one = kind(**_objects(), **scores)
    assert one == kind(**_objects(), **scores)
    assert one == one[:]
    assert one != kind(**_objects(labels=np.array([1, 3])), **scores)
    assert one != kind(**_objects(xyxy=np.array([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 3.0, 6.0]])), **scores)
    assert one != one[:1]
    assert one != "objects"
    if scores:
        assert one != kind(**_objects(), scores=np.array([0.9, 0.3]))
    with pytest.raises(TypeError, match="unhashable"):
        hash(one)


def test_annotations_never_equal_predictions():
    assert Annotations(**_objects()) != Predictions(**_objects(), scores=np.array([0.9, 0.2]))


def test_masks_in_objects_are_equal_by_their_pixels():
    square = np.zeros((1, 6, 6), dtype=np.uint8)
    square[0, 1:4, 1:4] = 1
    other = square.copy()
    other[0, 5, 5] = 1
    one = Annotations(masks=square, labels=np.array([1]))
    assert one == Annotations(masks=Masks.from_arrays(square), labels=np.array([1]))
    polygon = Masks.from_polygons([[[1.0, 1.0, 4.0, 1.0, 4.0, 4.0, 1.0, 4.0]]], height=6, width=6)
    assert one == Annotations(masks=polygon, labels=np.array([1])), "a polygon of the same pixels"
    assert one != Annotations(masks=other, labels=np.array([1]))


def test_a_dataset_and_its_images_are_equal_by_value():
    data = verb_data(3)
    gt, again = Dataset.from_dict(copy.deepcopy(data)), Dataset.from_dict(copy.deepcopy(data))
    assert gt == again and gt[0] == again[0]
    assert gt[0] != gt[1]
    assert gt != gt[:1] and gt != "dataset"
    moved = copy.deepcopy(data)
    moved["annotations"][0]["bbox"][0] += 1.0
    changed = Dataset.from_dict(moved)
    assert gt != changed
    at = [image.id for image in gt].index(moved["annotations"][0]["image_id"])
    assert gt[at] != changed[at]
    renamed = copy.deepcopy(data)
    renamed["categories"][0]["name"] += "_x"
    assert gt != Dataset.from_dict(renamed)
    for value in (gt, gt[0]):
        with pytest.raises(TypeError, match="unhashable"):
            hash(value)


def test_combining_datasets_is_concat_as_for_predictions():
    gt = _three_images()
    assert len(Dataset.concat([gt.filter(image_ids=[1]), gt.filter(image_ids=[2, 3])])) == len(gt)
    assert not hasattr(Dataset, "merge")


def test_a_class_list_and_its_classes_are_equal_by_value():
    data = verb_data(3)
    one, again = Dataset.from_dict(copy.deepcopy(data)).classes, Dataset.from_dict(copy.deepcopy(data)).classes
    label = one.keys()[0]
    assert one == again and one[label] == again[label]
    assert one[label] != one[one.keys()[1]]
    assert one != one.filter(labels=[label]) and one != "classes"
    for value in (one, one[label]):
        with pytest.raises(TypeError, match="unhashable"):
            hash(value)


# ---------------------------------------------------------------------------
# Seam 1: Sequence, Dataset.from_sequences, tracking columns, RLE strings
# ---------------------------------------------------------------------------


def test_masks_from_rle_strings_and_to_bboxes():
    a = np.zeros((3, 10, 12), dtype=bool)
    a[0, 2:6, 3:8] = True  # [x=3, y=2, w=5, h=4]
    a[1, 0:1, 11:12] = True  # [x=11, y=0, w=1, h=1]
    # a[2] is empty -> [0, 0, 0, 0]
    from_arr = Masks.from_arrays(a)
    rles = from_arr.to_rle()
    counts = [r["counts"].decode("utf-8") if isinstance(r["counts"], bytes) else r["counts"] for r in rles]
    sizes = [tuple(r["size"]) for r in rles]

    from_str = Masks.from_rle_strings(counts, sizes)
    assert from_str == from_arr
    assert np.array_equal(from_str.to_arrays(), a)
    assert np.array_equal(from_str.area, from_arr.area)
    assert np.array_equal(from_str.sizes, np.array([[10, 12], [10, 12], [10, 12]]))

    expected_bboxes = np.array([[3.0, 2.0, 5.0, 4.0], [11.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert np.array_equal(from_str.to_bboxes(), expected_bboxes)


def test_annotations_and_predictions_tracking_columns_round_trip():
    boxes = [[1.0, 2.0, 10.0, 12.0], [20.0, 30.0, 5.0, 6.0], [0.0, 0.0, 4.0, 4.0]]
    anns = Annotations(labels=[1, 2, 1], xywh=boxes, track_ids=[7, 8, 7], frame_ids=[1, 1, 2])
    preds = Predictions(
        labels=[1, 2, 1], xywh=boxes, scores=[0.9, 0.8, 0.7], track_ids=[70, 80, 70], frame_ids=[1, 1, 2]
    )

    for obj, expected_tracks in ((anns, [7, 8, 7]), (preds, [70, 80, 70])):
        assert obj.track_ids is not None and obj.track_ids.dtype == np.int64
        assert obj.track_ids.tolist() == expected_tracks
        assert obj.frame_ids is not None and obj.frame_ids.dtype == np.int64
        assert obj.frame_ids.tolist() == [1, 1, 2]
        assert obj.sequence_names is None

        sub = obj[1:]
        assert sub.track_ids is not None and sub.track_ids.tolist() == expected_tracks[1:]
        assert sub.frame_ids is not None and sub.frame_ids.tolist() == [1, 2]

        filtered = obj.filter(labels=[1])
        assert filtered.track_ids is not None
        assert filtered.track_ids.tolist() == [expected_tracks[0], expected_tracks[2]]
        assert filtered.frame_ids is not None and filtered.frame_ids.tolist() == [1, 2]

        restored = pickle.loads(pickle.dumps(obj))
        assert restored == obj
        assert restored.track_ids.tolist() == expected_tracks
        assert restored.frame_ids.tolist() == [1, 1, 2]

    plain = Annotations(labels=[1], xywh=[[0, 0, 1, 1]])
    assert plain.track_ids is None and plain.frame_ids is None and plain.sequence_names is None


def test_sequence_properties_frames_and_pickling():
    anns = Annotations(
        labels=[2, 10, 2],
        xywh=[[1, 1, 4, 4], [5, 5, 3, 3], [2, 2, 4, 4]],
        crowd=[False, True, False],
        track_ids=[10, 0, 10],
        frame_ids=[1, 1, 3],
    )
    seq = Sequence(
        anns,
        name="walk-01",
        num_frames=3,
        width=64,
        height=48,
        frame_rate=25.0,
        classes=[{"id": 2, "name": "pedestrian"}, {"id": 10, "name": "ignore"}],
    )
    assert seq.id == 1
    assert seq.name == "walk-01"
    assert seq.num_frames == 3 and len(seq) == 3
    assert seq.width == 64 and seq.height == 48 and seq.frame_rate == 25.0
    assert seq.annotations == anns
    assert seq.classes[2].name == "pedestrian"
    assert "walk-01" in repr(seq) and "3 frames" in repr(seq)

    frames = seq.frames
    assert len(frames) == 3
    assert [f.id for f in frames] == [1, 2, 3]
    assert len(frames[0].annotations) == 2
    assert len(frames[1].annotations) == 0
    assert len(frames[2].annotations) == 1
    assert frames[0].width == 64 and frames[0].height == 48

    empty_seq = Sequence(Annotations(labels=[]), name="empty", num_frames=4)
    assert len(empty_seq.frames) == 4
    assert all(len(f.annotations) == 0 for f in empty_seq.frames)

    restored = pickle.loads(pickle.dumps(seq))
    assert restored == seq
    assert restored.name == seq.name and restored.num_frames == 3
    assert len(restored.frames) == 3
    assert seq != empty_seq and seq != "not a sequence"
    with pytest.raises(TypeError, match="unhashable"):
        hash(seq)


def test_dataset_from_sequences_and_sequence_lookup():
    img_only = _three_images()
    assert img_only.sequences == []
    with pytest.raises(KeyError, match="seq-a"):
        img_only.sequence("seq-a")

    seq_a = Sequence(
        Annotations(labels=[2], xywh=[[0, 0, 5, 5]], track_ids=[1], frame_ids=[2]),
        name="seq-a",
        num_frames=2,
        width=20,
        height=20,
        classes=[{"id": 2, "name": "pedestrian"}],
    )
    seq_b = Sequence(
        Annotations(labels=[1], xywh=[[1, 1, 6, 6]], track_ids=[3], frame_ids=[1]),
        name="seq-b",
        num_frames=3,
        width=30,
        height=20,
        classes=[{"id": 1, "name": "car"}],
    )
    ds = Dataset.from_sequences([seq_a, seq_b])
    assert len(ds) == 5
    assert [s.name for s in ds.sequences] == ["seq-a", "seq-b"]
    assert [s.id for s in ds.sequences] == [1, 2]
    assert ds.sequence("seq-b").num_frames == 3
    assert [f.id for f in ds.sequence("seq-b").frames] == [3, 4, 5]
    assert ds.annotations.sequence_names == ["seq-a", "seq-b"]
    assert ds.classes.keys() == [2, 1]

    with pytest.raises(KeyError, match="missing"):
        ds.sequence("missing")

    # Explicit classes override
    ds_explicit = Dataset.from_sequences(
        [seq_a, seq_b], classes=[{"id": 1, "name": "vehicle"}, {"id": 2, "name": "ped"}]
    )
    assert ds_explicit.classes[1].name == "vehicle"

    restored = pickle.loads(pickle.dumps(ds))
    assert restored == ds
    assert [s.name for s in restored.sequences] == ["seq-a", "seq-b"]

    # Class filter preserves sequences when all frames remain.
    filtered = ds.filter(labels=[2])
    assert [s.name for s in filtered.sequences] == ["seq-a", "seq-b"]
    assert len(filtered.sequence("seq-a").annotations) == 1
    assert len(filtered.sequence("seq-b").annotations) == 0

    # map_labels preserves sequences.
    remapped = ds.map_labels({1: 10, 2: 20})
    assert [s.name for s in remapped.sequences] == ["seq-a", "seq-b"]
    assert remapped.sequence("seq-a").annotations.labels.tolist() == [20]

    # Overflowing num_frames / width raises ValueError (not OverflowError).
    with pytest.raises(ValueError, match="num_frames"):
        Sequence(Annotations(labels=[]), name="bad", num_frames=2**64)
    with pytest.raises(ValueError, match="width"):
        Sequence(Annotations(labels=[]), name="bad", num_frames=1, width=2**32)

    # Masks.from_rle_strings rejects bytearray rows and handles non-contiguous sizes.
    from hotcoco import mask as mask_mod

    arr = np.zeros((4, 4), dtype=np.uint8, order="F")
    arr[0:2, 0:2] = 1
    rle = mask_mod.encode(arr)["counts"].decode("ascii")
    with pytest.raises(TypeError):
        Masks.from_rle_strings([rle], [bytearray(b"\x04\x04")])
    strided_sizes = np.array([[4, 4], [9, 9]], dtype=np.int64)[::2]
    m_strided = Masks.from_rle_strings([rle], strided_sizes)
    assert m_strided.sizes.tolist() == [[4, 4]]


def _two_sequences(**kwargs):
    def seq(name):
        return Sequence(
            Annotations(labels=[1, 1], xywh=[[0, 0, 10, 10]] * 2, track_ids=[1, 1], frame_ids=[1, 2]),
            name=name,
            num_frames=2,
            classes=[{"id": 1, "name": "car"}],
        )

    return Dataset.from_sequences([seq("a"), seq("b")], **kwargs)


def test_a_sequence_finds_its_frames_by_id_in_a_reordered_dataset():
    ds = _two_sequences()
    images_only = Dataset.from_dict(
        {"images": [{"id": 90}, {"id": 91}], "annotations": [], "categories": [{"id": 1, "name": "car"}]}
    )
    for other in (ds, ds[::-1], Dataset.concat([images_only, ds])):
        assert {s.name: [f.id for f in s.frames] for s in other.sequences} == {"a": [1, 2], "b": [3, 4]}
        assert [f.id for f in other.sequence("b").frames] == [3, 4]
        restored = pickle.loads(pickle.dumps(other))
        assert restored == other and [i.id for i in restored] == [i.id for i in other]
        assert [s.name for s in restored.sequences] == ["a", "b"]


def test_a_pickled_sequence_keeps_its_frames_and_their_ids():
    ds = _two_sequences()
    for seq in (ds.sequence("b"), ds[::-1].sequence("b"), copy.deepcopy(ds).sequence("b")):
        restored = pickle.loads(pickle.dumps(seq))
        assert restored == seq
        assert [f.id for f in restored.frames] == [f.id for f in seq.frames] == [3, 4]


def test_concat_of_two_sequence_datasets_names_the_way_to_do_it():
    ds = _two_sequences()
    with pytest.raises(ValueError, match=r"Dataset\.from_sequences\(\)"):
        Dataset.concat([ds, ds])


def test_saving_as_coco_json_warns_about_the_tracking_columns_it_leaves_out(tmp_path):
    ds = _two_sequences()
    with pytest.warns(DatasetWarning, match="sequences, track_ids, frame_ids, sequence_names"):
        ds.save(tmp_path / "gt.json")
    pred = Predictions(labels=[1], xywh=[[0, 0, 10, 10]], scores=[0.5], image_ids=[1], track_ids=[1])
    with pytest.warns(DatasetWarning, match="leaves out track_ids"):
        pred.save(tmp_path / "pred.json")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred_plain = Predictions(labels=[1], xywh=[[0, 0, 10, 10]], scores=[0.5], image_ids=[1])
        pred_plain.save(tmp_path / "plain.json")
        Dataset.load(tmp_path / "gt.json").save(tmp_path / "again.json")


def test_sequence_federated_category_ids_validation_and_pickle():
    anns = Annotations(labels=[1], xywh=[[0, 0, 10, 10]], track_ids=[1], frame_ids=[1])
    base = Sequence(anns, name="v0", num_frames=1)
    assert base.neg_category_ids == []
    assert base.not_exhaustive_category_ids == []

    fed = Sequence(anns, name="v0", num_frames=1, neg_category_ids=[3, 7], not_exhaustive_category_ids=(2,))
    assert fed.neg_category_ids == [3, 7]
    assert fed.not_exhaustive_category_ids == [2]
    assert isinstance(fed.neg_category_ids, list)
    assert isinstance(fed.not_exhaustive_category_ids, list)
    assert fed != base

    restored = pickle.loads(pickle.dumps(fed))
    assert restored == fed
    assert restored.neg_category_ids == [3, 7]
    assert restored.not_exhaustive_category_ids == [2]

    # Accepts 1-D integer numpy arrays.
    from_np = Sequence(anns, name="v0", num_frames=1, neg_category_ids=np.array([3, 7], dtype=np.int64))
    assert from_np.neg_category_ids == [3, 7]

    # Rejects bools, negatives, floats, and bad container types.
    for kw in ("neg_category_ids", "not_exhaustive_category_ids"):
        for bad in ([True], [np.bool_(True)], [-1], [1.0], [1.5], np.array([1.0]), np.array([[1]])):
            with pytest.raises(ValueError):
                Sequence(anns, name="v0", num_frames=1, **{kw: bad})
        for bad_type in ("12", 12, {1: 2}, ["1"]):
            with pytest.raises(TypeError):
                Sequence(anns, name="v0", num_frames=1, **{kw: bad_type})


def test_io_load_tao_and_predictions(tmp_path):
    from hotcoco import io

    rle = mask.encode(np.asfortranarray(np.ones((4, 4), dtype=np.uint8)))["counts"].decode("ascii")
    gt_file = tmp_path / "tao_gt.json"
    gt_file.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "id": 42,
                        "name": "seq_a",
                        "width": 4,
                        "height": 4,
                        "neg_category_ids": [3],
                        "not_exhaustive_category_ids": [2],
                    }
                ],
                "images": [
                    {"id": 5002, "video_id": 42, "file_name": "f2.png", "width": 4, "height": 4, "frame_index": 2},
                    {"id": 5001, "video_id": 42, "file_name": "f1.png", "width": 4, "height": 4, "frame_index": 1},
                ],
                "categories": [
                    {"id": 1, "name": "dog", "frequency": "f"},
                    {"id": 2, "name": "fox", "frequency": "c"},
                    {"id": 3, "name": "lynx", "frequency": "r"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 5001,
                        "video_id": 42,
                        "category_id": 1,
                        "track_id": 9,
                        "bbox": [0.0, 0.0, 4.0, 4.0],
                        "segmentation": {"size": [4, 4], "counts": rle},
                    }
                ],
            }
        )
    )

    gt = io.load_tao(gt_file)
    assert [s.id for s in gt.sequences] == [42]
    seq = gt.sequence("seq_a")
    assert seq.neg_category_ids == [3]
    assert seq.not_exhaustive_category_ids == [2]
    assert [f.id for f in seq.frames] == [5001, 5002]
    assert gt.classes[3].frequency == "r"
    assert gt.annotations.image_ids.tolist() == [5001]
    assert gt.annotations.masks is not None and len(gt.annotations.masks) == 1

    restored = pickle.loads(pickle.dumps(gt))
    assert restored == gt
    assert restored.sequence("seq_a").neg_category_ids == [3]

    pred_file = tmp_path / "tao_pred.json"
    pred_file.write_text(
        json.dumps(
            [
                {
                    "image_id": 5002,
                    "video_id": 42,
                    "category_id": 1,
                    "track_id": 9,
                    "score": 0.95,
                    "bbox": [0.0, 0.0, 4.0, 4.0],
                    "segmentation": {"size": [4, 4], "counts": rle},
                }
            ]
        )
    )
    preds = io.load_tao_predictions(pred_file, gt=gt)
    assert preds.sequence_names == ["seq_a"]
    assert preds.frame_ids.tolist() == [2]
    assert preds.track_ids.tolist() == [9]
    assert preds.image_ids.tolist() == [5002]

    preds_no_gt = io.load_tao_predictions(pred_file)
    assert preds_no_gt.image_ids.tolist() == [5002]
    assert preds_no_gt.sequence_names is None
    assert preds_no_gt.frame_ids is None

    bad_pred = tmp_path / "bad_pred.json"
    bad_pred.write_text(
        json.dumps(
            [{"image_id": 5002, "video_id": 999, "category_id": 1, "track_id": 9, "score": 0.5, "bbox": [0, 0, 1, 1]}]
        )
    )
    with pytest.raises(ValueError, match="video_id"):
        io.load_tao_predictions(bad_pred, gt=gt)

    with pytest.raises(FileNotFoundError):
        io.load_tao(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        io.load_tao_predictions(tmp_path / "missing.json")


def test_io_load_ytvis_and_predictions_and_save_warning(tmp_path):
    from hotcoco import io

    rle = mask.encode(np.asfortranarray(np.ones((6, 8), dtype=np.uint8)))["counts"].decode("ascii")
    gt_file = tmp_path / "ytvis_gt.json"
    gt_file.write_text(
        json.dumps(
            {
                "videos": [
                    {"id": 10, "width": 8, "height": 6, "file_names": ["clip_a/000.jpg", "clip_a/001.jpg"]},
                    {"id": 20, "name": "clip_b", "width": 8, "height": 6, "length": 2},
                ],
                "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
                "annotations": [
                    {
                        "id": 77,
                        "video_id": 10,
                        "category_id": 1,
                        "iscrowd": 0,
                        "bboxes": [[0.0, 0.0, 8.0, 6.0], None],
                        "areas": [48.0, None],
                        "segmentations": [{"size": [6, 8], "counts": rle}, None],
                    },
                    {
                        "id": 88,
                        "video_id": 20,
                        "category_id": 2,
                        "iscrowd": 1,
                        "bboxes": [None, [1.0, 1.0, 4.0, 4.0]],
                        "segmentations": [None, [[1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]]],
                    },
                ],
            }
        )
    )

    with warnings.catch_warnings():
        # Must NOT emit a duplicate-id DatasetWarning for multi-frame tracks.
        warnings.simplefilter("error")
        gt = io.load_ytvis(gt_file)

    assert [s.id for s in gt.sequences] == [10, 20]
    assert [s.name for s in gt.sequences] == ["clip_a", "clip_b"]
    assert gt.sequence("clip_a").num_frames == 2
    assert gt.sequence("clip_b").num_frames == 2
    assert gt.annotations.track_ids.tolist() == [77, 88]
    assert gt.annotations.frame_ids.tolist() == [1, 2]
    assert gt.annotations.crowd.tolist() == [False, True]
    assert gt.annotations.masks is not None and len(gt.annotations.masks) == 2

    # Saving YouTube-VIS Dataset as COCO JSON still keeps DatasetWarning (COCO-video JSON saving deferred).
    with pytest.warns(DatasetWarning, match="sequences, track_ids, frame_ids, sequence_names"):
        gt.save(tmp_path / "out_gt.json")

    restored = pickle.loads(pickle.dumps(gt))
    assert restored == gt
    assert [s.id for s in restored.sequences] == [10, 20]

    pred_file = tmp_path / "ytvis_pred.json"
    pred_file.write_text(
        json.dumps(
            [
                {
                    "video_id": 10,
                    "category_id": 1,
                    "score": 0.9,
                    "bboxes": [[0.0, 0.0, 8.0, 6.0], None],
                    "segmentations": [{"size": [6, 8], "counts": rle}, None],
                },
                {
                    "video_id": 20,
                    "category_id": 2,
                    "score": 0.8,
                    "segmentations": [None, [[1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]]],
                },
            ]
        )
    )
    preds = io.load_ytvis_predictions(pred_file, gt=gt)
    assert preds.sequence_names == ["clip_a", "clip_b"]
    assert preds.track_ids.tolist() == [1, 2]
    assert preds.frame_ids.tolist() == [1, 2]
    assert preds.image_ids.tolist() == [gt.sequence("clip_a").frames[0].id, gt.sequence("clip_b").frames[1].id]
    assert preds.masks.sizes.tolist() == [[6, 8], [6, 8]]

    with pytest.warns(DatasetWarning, match="leaves out track_ids"):
        preds.save(tmp_path / "out_pred.json")

    # gt=None populates sequence_ids and frame_ids without sequence_names/image_ids (when masks carry sizes).
    pred_rle_file = tmp_path / "ytvis_pred_rle.json"
    pred_rle_file.write_text(
        json.dumps(
            [{"video_id": 10, "category_id": 1, "score": 0.9, "segmentations": [{"size": [6, 8], "counts": rle}, None]}]
        )
    )
    preds_no_gt = io.load_ytvis_predictions(pred_rle_file)
    assert preds_no_gt.sequence_names is None
    assert preds_no_gt.image_ids is None
    assert preds_no_gt.frame_ids.tolist() == [1]
    assert preds_no_gt.track_ids.tolist() == [1]
