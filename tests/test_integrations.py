"""Tests for .imgs/.anns/.cats getters, CocoEvaluator, CocoDetection, and COCO(dict)."""

import json
import os
import tempfile

import numpy as np
import pytest
from helpers import VAL2017
from hotcoco import COCO, CallOrderWarning, CocoDetection, CocoEvaluator

GT_FILE = str(VAL2017["bbox"]["gt"])
DT_FILE = str(VAL2017["bbox"]["dt"])

# `data/` is gitignored, so a fresh clone / CI has no val2017 files. Tests that
# read them must *skip*, not error — apply this marker to every class that
# touches GT_FILE/DT_FILE (TestCOCODict stays unguarded on purpose).
requires_data = pytest.mark.skipif(
    not os.path.exists(GT_FILE), reason="requires gitignored data/ (COCO val2017 annotations)"
)


@pytest.fixture(scope="module")
def coco_gt():
    return COCO(GT_FILE)


# ---------------------------------------------------------------------------
# .imgs / .anns / .cats getters
# ---------------------------------------------------------------------------


@requires_data
class TestImgsAnnsCats:
    def test_imgs_keys_are_ids(self, coco_gt):
        imgs = coco_gt.imgs
        assert isinstance(imgs, dict)
        assert len(imgs) == 5000
        for img_id, img_dict in list(imgs.items())[:5]:
            assert img_dict["id"] == img_id
            assert "file_name" in img_dict
            assert "height" in img_dict
            assert "width" in img_dict

    def test_anns_keys_are_ids(self, coco_gt):
        anns = coco_gt.anns
        assert isinstance(anns, dict)
        assert len(anns) == 36781
        for ann_id, ann_dict in list(anns.items())[:5]:
            assert ann_dict["id"] == ann_id
            assert "image_id" in ann_dict
            assert "category_id" in ann_dict

    def test_cats_keys_are_ids(self, coco_gt):
        cats = coco_gt.cats
        assert isinstance(cats, dict)
        assert len(cats) == 80
        for cat_id, cat_dict in list(cats.items())[:5]:
            assert cat_dict["id"] == cat_id
            assert "name" in cat_dict

    def test_imgs_matches_get_img_ids(self, coco_gt):
        assert set(coco_gt.imgs.keys()) == set(coco_gt.get_img_ids())

    def test_anns_matches_get_ann_ids(self, coco_gt):
        assert set(coco_gt.anns.keys()) == set(coco_gt.get_ann_ids())

    def test_cats_matches_get_cat_ids(self, coco_gt):
        assert set(coco_gt.cats.keys()) == set(coco_gt.get_cat_ids())

    def test_empty_coco(self):
        empty = COCO()
        assert empty.imgs == {}
        assert empty.anns == {}
        assert empty.cats == {}


# ---------------------------------------------------------------------------
# CocoEvaluator
# ---------------------------------------------------------------------------


class FakeTensor:
    """Duck-typed tensor for testing without torch."""

    def __init__(self, data):
        self._data = np.array(data)

    def tolist(self):
        return self._data.tolist()

    def cpu(self):
        return self

    def numpy(self):
        return self._data

    @property
    def shape(self):
        return self._data.shape

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return FakeTensor(self._data[idx])


@requires_data
class TestCocoEvaluator:
    def test_string_iou_type_wrapped(self, coco_gt):
        ev = CocoEvaluator(coco_gt, "bbox")
        assert ev.iou_types == ["bbox"]

    def test_empty_results_warns(self, coco_gt, capsys):
        ev = CocoEvaluator(coco_gt, ["bbox"])
        with pytest.warns(CallOrderWarning, match="no results"):
            ev.accumulate()
        assert capsys.readouterr().out == ""

    def test_an_image_updated_twice_counts_once(self, coco_gt):
        """A ``DistributedSampler`` pads with repeats; their detections were
        appended again, half of them false positives."""
        img_ids = sorted(coco_gt.get_img_ids())[:2]

        def batch(ids):
            return {
                i: {
                    "boxes": FakeTensor(np.array([[10.0, 10.0, 50.0, 50.0]])),
                    "scores": FakeTensor([0.9]),
                    "labels": FakeTensor([1]),
                }
                for i in ids
            }

        ev = CocoEvaluator(coco_gt, ["bbox"])
        ev.update(batch(img_ids))
        ev.update(batch(img_ids[:1]))
        assert [r["image_id"] for r in ev.results["bbox"]] == img_ids

    def test_empty_results_still_leave_an_evaluator(self, coco_gt):
        """``coco_eval["bbox"]`` stayed ``None``, and a first epoch that
        predicted nothing failed on ``.stats``."""
        ev = CocoEvaluator(coco_gt, ["bbox"])
        with pytest.warns(CallOrderWarning, match="no results"):
            ev.accumulate()
        assert ev.coco_eval["bbox"] is not None

    def test_bbox_eval_from_dicts(self, coco_gt):
        """Full pipeline using pre-computed detection dicts (no torch needed)."""
        ev = CocoEvaluator(coco_gt, ["bbox"])

        # Load detections as COCO-format dicts and feed directly into results

        with open(DT_FILE) as f:
            det_dicts = json.load(f)

        # Bypass update() (which expects tensors) — push dicts directly
        ev.results["bbox"] = det_dicts

        ev.accumulate()
        ev.summarize()

        results = ev.get_results()
        assert "bbox" in results
        bbox = results["bbox"]

        # Known val2017 bbox AP values for this detection file
        assert abs(bbox["AP"] - 0.578) < 0.001
        assert abs(bbox["AP50"] - 0.861) < 0.001
        assert abs(bbox["AP75"] - 0.600) < 0.001

    def test_get_results_empty_before_accumulate(self, coco_gt):
        ev = CocoEvaluator(coco_gt, ["bbox"])
        assert ev.get_results() == {}

    def test_synchronize_noop_without_dist(self, coco_gt):
        """synchronize_between_processes is a no-op without torch.distributed."""
        ev = CocoEvaluator(coco_gt, ["bbox"])
        ev.results["bbox"] = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]
        ev.synchronize_between_processes()
        assert len(ev.results["bbox"]) == 1

    def test_update_bbox(self, coco_gt):
        """update() converts XYXY tensors to XYWH COCO dicts."""
        ev = CocoEvaluator(coco_gt, ["bbox"])
        img_id = sorted(coco_gt.get_img_ids())[0]
        predictions = {
            img_id: {
                "boxes": FakeTensor([[10.0, 20.0, 50.0, 80.0]]),  # XYXY
                "scores": FakeTensor([0.95]),
                "labels": FakeTensor([1]),
            }
        }
        ev.update(predictions)
        assert len(ev.results["bbox"]) == 1
        r = ev.results["bbox"][0]
        assert r["image_id"] == img_id
        assert r["category_id"] == 1
        assert r["score"] == pytest.approx(0.95)
        # XYXY (10,20,50,80) → XYWH (10,20,40,60)
        assert r["bbox"] == pytest.approx([10.0, 20.0, 40.0, 60.0])

    def test_update_keypoints(self, coco_gt):
        """update() flattens (N, K, 3) keypoints."""
        ev = CocoEvaluator(coco_gt, ["keypoints"])
        img_id = sorted(coco_gt.get_img_ids())[0]
        # 1 detection, 2 keypoints, each (x, y, v)
        kpts = [[[100.0, 200.0, 2.0], [150.0, 250.0, 1.0]]]
        predictions = {img_id: {"keypoints": FakeTensor(kpts), "scores": FakeTensor([0.8]), "labels": FakeTensor([1])}}
        ev.update(predictions)
        assert len(ev.results["keypoints"]) == 1
        r = ev.results["keypoints"][0]
        assert r["keypoints"] == pytest.approx([100.0, 200.0, 2.0, 150.0, 250.0, 1.0])

    def test_update_segm(self, coco_gt):
        """update() encodes binary masks to RLE."""
        ev = CocoEvaluator(coco_gt, ["segm"])
        img_id = sorted(coco_gt.get_img_ids())[0]
        # 1 detection, mask shape (1, 1, 10, 10), all ones
        mask = np.ones((1, 1, 10, 10), dtype=np.float32)
        predictions = {img_id: {"masks": FakeTensor(mask), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
        ev.update(predictions)
        assert len(ev.results["segm"]) == 1
        r = ev.results["segm"][0]
        assert "segmentation" in r
        seg = r["segmentation"]
        assert "size" in seg
        assert "counts" in seg
        assert seg["size"] == [10, 10]

    def test_update_multiple_batches(self, coco_gt):
        """Multiple update() calls accumulate results."""
        ev = CocoEvaluator(coco_gt, ["bbox"])
        ids = sorted(coco_gt.get_img_ids())
        for i in range(3):
            predictions = {
                ids[i]: {
                    "boxes": FakeTensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": FakeTensor([0.5]),
                    "labels": FakeTensor([1]),
                }
            }
            ev.update(predictions)
        assert len(ev.results["bbox"]) == 3

    def test_update_empty_scores_skipped(self, coco_gt):
        """Images with no detections produce no results."""
        ev = CocoEvaluator(coco_gt, ["bbox"])
        img_id = sorted(coco_gt.get_img_ids())[0]
        predictions = {
            img_id: {"boxes": FakeTensor(np.empty((0, 4))), "scores": FakeTensor([]), "labels": FakeTensor([])}
        }
        ev.update(predictions)
        assert len(ev.results["bbox"]) == 0


# ---------------------------------------------------------------------------
# CocoDetection
# ---------------------------------------------------------------------------


@requires_data
class TestCocoDetection:
    def test_len(self, coco_gt):
        ds = CocoDetection(root="/tmp", ann_file=GT_FILE)
        assert len(ds) == 5000

    def test_ids_sorted(self):
        ds = CocoDetection(root="/tmp", ann_file=GT_FILE)
        assert ds.ids == sorted(ds.ids)

    def test_repr(self):
        ds = CocoDetection(root="/tmp", ann_file=GT_FILE)
        r = repr(ds)
        assert "CocoDetection" in r
        assert "5000" in r

    def test_getitem_no_pil_raises(self):
        """__getitem__ requires PIL — import error is clear if missing."""
        # We can't truly test missing PIL since it may be installed,
        # but we can verify __getitem__ runs the code path up to image load.
        ds = CocoDetection(root="/nonexistent", ann_file=GT_FILE)
        # Should fail on file-not-found (PIL installed) or ImportError (PIL missing)
        with pytest.raises((FileNotFoundError, ImportError, OSError)):
            ds[0]

    def test_coco_attr(self):
        ds = CocoDetection(root="/tmp", ann_file=GT_FILE)
        assert hasattr(ds, "coco")
        assert len(ds.coco.get_cat_ids()) == 80

    def test_getitem_loads_image_and_annotations(self):
        """__getitem__ returns (PIL.Image, list[dict]) with a real temp image."""
        from PIL import Image

        # First image in val2017: id=139, file_name="000000000139.jpg"
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a placeholder JPEG matching the expected filename
            img = Image.new("RGB", (640, 426), color=(128, 64, 32))
            img.save(os.path.join(tmpdir, "000000000139.jpg"))

            ds = CocoDetection(root=tmpdir, ann_file=GT_FILE)
            image, target = ds[0]

            assert isinstance(image, Image.Image)
            assert image.mode == "RGB"
            assert image.size == (640, 426)
            assert isinstance(target, list)
            assert len(target) > 0
            assert "category_id" in target[0]

    def test_transforms_applied(self):
        """transform, target_transform, and transforms are all called."""
        from PIL import Image

        transform_called = []
        target_transform_called = []
        joint_called = []

        def my_transform(img):
            transform_called.append(True)
            return img

        def my_target_transform(tgt):
            target_transform_called.append(True)
            return tgt

        def my_transforms(img, tgt):
            joint_called.append(True)
            return img, tgt

        with tempfile.TemporaryDirectory() as tmpdir:
            img = Image.new("RGB", (640, 426))
            img.save(os.path.join(tmpdir, "000000000139.jpg"))

            ds = CocoDetection(
                root=tmpdir,
                ann_file=GT_FILE,
                transform=my_transform,
                target_transform=my_target_transform,
                transforms=my_transforms,
            )
            ds[0]

            assert len(transform_called) == 1
            assert len(target_transform_called) == 1
            assert len(joint_called) == 1


# ---------------------------------------------------------------------------
# COCO(dict) constructor
# ---------------------------------------------------------------------------


class TestCOCODict:
    def test_coco_from_dict_empty(self):
        """COCO(dict) with empty lists works."""
        c = COCO({"images": [], "annotations": [], "categories": []})
        assert c.imgs == {}
        assert c.anns == {}
        assert c.cats == {}

    def test_coco_from_dict_basic(self):
        """COCO(dict) with images, annotations, categories."""
        dataset = {
            "images": [
                {"id": 1, "width": 640, "height": 480, "file_name": "a.jpg"},
                {"id": 2, "width": 800, "height": 600, "file_name": "b.jpg"},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0},
                {"id": 2, "image_id": 2, "category_id": 2, "bbox": [50, 60, 70, 80], "area": 5600, "iscrowd": 0},
            ],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        }
        c = COCO(dataset)
        assert len(c.imgs) == 2
        assert len(c.anns) == 2
        assert len(c.cats) == 2
        assert set(c.get_cat_ids()) == {1, 2}
        assert c.cats[1]["name"] == "cat"
        assert c.anns[1]["bbox"] == pytest.approx([10, 20, 30, 40])

    def test_coco_from_dict_load_res(self):
        """COCO(dict) -> load_res works for detection results."""
        dataset = {
            "images": [{"id": 1, "width": 640, "height": 480}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0}
            ],
            "categories": [{"id": 1, "name": "cat"}],
        }
        gt = COCO(dataset)
        dt = gt.load_res([{"image_id": 1, "category_id": 1, "bbox": [12, 22, 28, 38], "score": 0.9}])
        assert len(dt.anns) == 1

    def test_coco_from_dict_type_error(self):
        """COCO() with invalid type raises TypeError."""
        with pytest.raises(TypeError):
            COCO(42)


# ---------------------------------------------------------------------------
# CocoEvaluator.synchronize_between_processes — multi-rank gather
# ---------------------------------------------------------------------------


class TestCocoEvaluatorSynchronize:
    """The gather must be an object gather: NCCL rejects the CPU tensors a byte gather needs."""

    @pytest.fixture
    def fake_dist(self, monkeypatch):
        torch = pytest.importorskip("torch")
        dist = torch.distributed
        calls = {"all_gather_object": 0}
        # What ranks 1 and 2 hold; rank 0 is this process.
        other_ranks = [
            [{"image_id": 2, "category_id": 1, "bbox": [1, 1, 5, 5], "score": 0.5}],
            [{"image_id": 3, "category_id": 1, "bbox": [2, 2, 6, 6], "score": 0.4}],
        ]

        def all_gather_object(out, obj, group=None):
            calls["all_gather_object"] += 1
            assert len(out) == 3
            for rank, value in enumerate([obj, *other_ranks]):
                out[rank] = value

        def all_gather(*args, **kwargs):
            raise AssertionError("tensor all_gather fails under NCCL on CPU tensors")

        monkeypatch.setattr(dist, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 3)
        monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
        monkeypatch.setattr(dist, "all_gather", all_gather)
        return calls

    def test_gathers_objects_in_rank_order(self, fake_dist):
        ev = CocoEvaluator(None, ["bbox"])
        ev.results["bbox"] = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]
        ev.synchronize_between_processes()
        assert fake_dist["all_gather_object"] == 1
        assert [r["image_id"] for r in ev.results["bbox"]] == [1, 2, 3]

    def test_one_gather_per_iou_type(self, fake_dist):
        ev = CocoEvaluator(None, ["bbox", "segm"])
        ev.synchronize_between_processes()
        assert fake_dist["all_gather_object"] == 2


# ---------------------------------------------------------------------------
# CocoEvaluator columnar fast path & lazy results compatibility (no data/)
# ---------------------------------------------------------------------------


class _FakeTorchTensor:
    """Duck-typed autograd/bfloat16 tensor without requiring torch."""

    def __init__(self, data, *, dtype="torch.float32", requires_grad=False):
        self._data = np.asarray(data)
        self.dtype = dtype
        self._requires_grad = requires_grad
        self.detached = False

    def detach(self):
        out = _FakeTorchTensor(self._data, dtype=self.dtype, requires_grad=False)
        out.detached = True
        return out

    def cpu(self):
        return self

    def float(self):
        if self._requires_grad:
            raise RuntimeError("must detach before float()")
        return _FakeTorchTensor(self._data.astype(np.float32), dtype="torch.float32")

    def numpy(self):
        if self._requires_grad:
            raise RuntimeError("must detach before numpy()")
        if self.dtype == "torch.bfloat16":
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._data

    def __len__(self):
        return len(self._data)


def _synthetic_gt():
    import hotcoco

    m1 = np.zeros((32, 32), dtype=np.uint8, order="F")
    m1[4:16, 4:16] = 1
    m2 = np.zeros((32, 32), dtype=np.uint8, order="F")
    m2[10:26, 8:24] = 1
    rle1 = hotcoco.mask.encode(m1)
    rle2 = hotcoco.mask.encode(m2)
    return COCO(
        {
            "images": [
                {"id": 1, "width": 32, "height": 32, "file_name": "a.jpg"},
                {"id": 2, "width": 32, "height": 32, "file_name": "b.jpg"},
            ],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [4, 4, 12, 12],
                    "area": float(hotcoco.mask.area(rle1)),
                    "iscrowd": 0,
                    "segmentation": rle1,
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 2,
                    "bbox": [8, 10, 16, 16],
                    "area": float(hotcoco.mask.area(rle2)),
                    "iscrowd": 0,
                    "segmentation": rle2,
                },
            ],
        }
    )


class TestCocoEvaluatorColumnarFastPath:
    def test_bbox_fast_path_matches_dicts_without_materializing(self):
        from hotcoco import COCOeval

        gt = _synthetic_gt()
        ev = CocoEvaluator(gt, ["bbox"])
        ev.update(
            {
                1: {
                    "boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0], [0.0, 0.0, 5.0, 5.0]]),
                    "scores": FakeTensor([0.95, 0.2]),
                    "labels": FakeTensor([1, 2]),
                },
                2: {
                    "boxes": FakeTensor([[8.0, 10.0, 24.0, 26.0]]),
                    "scores": FakeTensor([0.85]),
                    "labels": FakeTensor([2]),
                },
            }
        )
        ev.accumulate()
        ev.summarize()
        assert "bbox" not in ev._dict_results

        ref_dt = gt.load_res(
            [
                {"image_id": 1, "category_id": 1, "bbox": [4.0, 4.0, 12.0, 12.0], "score": 0.95},
                {"image_id": 1, "category_id": 2, "bbox": [0.0, 0.0, 5.0, 5.0], "score": 0.2},
                {"image_id": 2, "category_id": 2, "bbox": [8.0, 10.0, 16.0, 16.0], "score": 0.85},
            ]
        )
        ref = COCOeval(gt, ref_dt, "bbox")
        ref.evaluate()
        ref.accumulate()
        ref.summarize()
        assert ev.get_results()["bbox"] == ref.get_results()

    def test_segm_fast_path_matches_dicts_without_materializing(self):
        import hotcoco
        from hotcoco import COCOeval

        gt = _synthetic_gt()
        m1 = np.zeros((1, 1, 32, 32), dtype=np.float32)
        m1[0, 0, 4:16, 4:16] = 0.9
        m2 = np.zeros((1, 1, 32, 32), dtype=np.float32)
        m2[0, 0, 10:26, 8:24] = 0.8

        ev = CocoEvaluator(gt, ["segm"])
        ev.update(
            {
                1: {"masks": FakeTensor(m1), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])},
                2: {"masks": FakeTensor(m2), "scores": FakeTensor([0.8]), "labels": FakeTensor([2])},
            }
        )
        ev.accumulate()
        ev.summarize()
        assert "segm" not in ev._dict_results

        rle1 = hotcoco.mask.encode(np.asfortranarray((m1[0, 0] > 0.5).astype(np.uint8)))
        rle2 = hotcoco.mask.encode(np.asfortranarray((m2[0, 0] > 0.5).astype(np.uint8)))
        ref_dt = gt.load_res(
            [
                {"image_id": 1, "category_id": 1, "segmentation": rle1, "score": 0.9},
                {"image_id": 2, "category_id": 2, "segmentation": rle2, "score": 0.8},
            ]
        )
        ref = COCOeval(gt, ref_dt, "segm")
        ref.evaluate()
        ref.accumulate()
        ref.summarize()
        assert ev.get_results()["segm"] == ref.get_results()

    def test_lazy_results_read_assign_and_subsequent_update(self):
        gt = _synthetic_gt()
        ev = CocoEvaluator(gt, ["bbox"])
        ev.update(
            {1: {"boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0]]), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
        )
        # Reading materializes pending chunks into dicts.
        materialized = ev.results["bbox"]
        assert len(materialized) == 1
        assert materialized[0]["bbox"] == pytest.approx([4.0, 4.0, 12.0, 12.0])

        # Updating again after materialization stays consistent on read & accumulate.
        ev.update(
            {
                2: {
                    "boxes": FakeTensor([[8.0, 10.0, 24.0, 26.0]]),
                    "scores": FakeTensor([0.8]),
                    "labels": FakeTensor([2]),
                }
            }
        )
        assert [r["image_id"] for r in ev.results["bbox"]] == [1, 2]
        ev.accumulate()
        ev.summarize()
        assert ev.get_results()["bbox"]["AP"] == pytest.approx(1.0)

        # Assigning replaces both pending chunks and materialized dicts.
        ev.results["bbox"] = [{"image_id": 1, "category_id": 1, "bbox": [4.0, 4.0, 12.0, 12.0], "score": 0.9}]
        assert len(ev.results["bbox"]) == 1

    def test_first_seen_chunks_keeps_first_rank(self):
        from hotcoco.integrations import _first_seen_chunks

        seen = set()
        r0 = [(1, np.zeros((2, 7)), None), (2, np.zeros((1, 7)), None)]
        r1 = [(2, np.ones((3, 7)), None), (3, np.ones((1, 7)), None)]
        out = _first_seen_chunks(r0, seen) + _first_seen_chunks(r1, seen)
        assert [(img_id, len(rows)) for img_id, rows, _ in out] == [(1, 2), (2, 1), (3, 1)]

    def test_autograd_bfloat16_3d_bool_and_empty_masks(self):
        gt = _synthetic_gt()
        # 3D bool mask (N=2, H=32, W=32) with one valid mask and one all-zero mask.
        bool_masks = np.zeros((2, 32, 32), dtype=bool)
        bool_masks[0, 4:16, 4:16] = True

        ev = CocoEvaluator(gt, ["bbox", "segm"])
        ev.update(
            {
                1: {
                    "boxes": _FakeTorchTensor(
                        [[4.0, 4.0, 16.0, 16.0], [0.0, 0.0, 1.0, 1.0]], dtype="torch.bfloat16", requires_grad=True
                    ),
                    "masks": _FakeTorchTensor(bool_masks, dtype="bool", requires_grad=True),
                    "scores": _FakeTorchTensor([0.9, 0.1], dtype="torch.bfloat16", requires_grad=True),
                    "labels": _FakeTorchTensor([1, 2], dtype="torch.int64"),
                }
            }
        )
        ev.accumulate()
        ev.summarize()
        assert ev.get_results()["bbox"]["AP"] > 0.0
        assert ev.get_results()["segm"]["AP"] > 0.0
        # Materializing segm decodes RLE counts to str.
        segm_dicts = ev.results["segm"]
        assert len(segm_dicts) == 2
        assert isinstance(segm_dicts[0]["segmentation"]["counts"], str)

    def test_results_is_real_dict_for_json_copy_deepcopy_pickle(self):
        import copy
        import pickle

        gt = _synthetic_gt()
        ev = CocoEvaluator(gt, ["bbox"])
        ev.update(
            {1: {"boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0]]), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
        )
        # json.dumps and .copy() work directly on ev.results.
        payload = json.loads(json.dumps(ev.results))
        assert payload["bbox"][0]["image_id"] == 1
        copied = ev.results.copy()
        assert len(copied["bbox"]) == 1

        # Fresh evaluator without touching .results still deepcopies and pickles cleanly.
        ev2 = CocoEvaluator(gt, ["bbox"])
        ev2.update(
            {1: {"boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0]]), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
        )
        dc = copy.deepcopy(ev2)
        assert dc.results["bbox"][0]["image_id"] == 1
        ev2_rt = pickle.loads(pickle.dumps(ev2.results))
        assert ev2_rt["bbox"][0]["image_id"] == 1

    def test_reading_empty_results_before_update_preserves_fast_path(self):
        gt = _synthetic_gt()
        ev = CocoEvaluator(gt, ["bbox"])
        assert ev.results["bbox"] == []
        ev.update(
            {1: {"boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0]]), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
        )
        ev.accumulate()
        ev.summarize()
        assert ev._dict_results["bbox"] == []
        assert ev.get_results()["bbox"]["AP"] > 0.0

    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    def test_large_ids_above_2_to_53_stay_exact(self, iou_type):
        import hotcoco

        big_id = (1 << 53) + 1
        mask = np.zeros((16, 16), dtype=np.uint8, order="F")
        mask[2:10, 2:10] = 1
        rle = hotcoco.mask.encode(mask)
        gt = COCO(
            {
                "images": [{"id": big_id, "width": 16, "height": 16, "file_name": "big.jpg"}],
                "categories": [{"id": big_id, "name": "big"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": big_id,
                        "category_id": big_id,
                        "bbox": [2, 2, 8, 8],
                        "area": float(hotcoco.mask.area(rle)),
                        "iscrowd": 0,
                        "segmentation": rle,
                    }
                ],
            }
        )
        ev = CocoEvaluator(gt, [iou_type])
        pred = {"scores": FakeTensor([0.95]), "labels": FakeTensor(np.array([big_id], dtype=np.int64))}
        if iou_type == "bbox":
            pred["boxes"] = FakeTensor([[2.0, 2.0, 10.0, 10.0]])
        else:
            m = np.zeros((1, 1, 16, 16), dtype=np.float32)
            m[0, 0, 2:10, 2:10] = 0.9
            pred["masks"] = FakeTensor(m)
        ev.update({big_id: pred})
        ev.accumulate()
        ev.summarize()
        assert ev.get_results()[iou_type]["AP"] == pytest.approx(1.0)

    def test_mismatched_lengths_and_shapes_raise_value_error(self):
        gt = _synthetic_gt()
        ev_box = CocoEvaluator(gt, ["bbox"])
        with pytest.raises(ValueError, match="labels length"):
            ev_box.update(
                {
                    1: {
                        "boxes": FakeTensor([[1, 1, 5, 5], [2, 2, 6, 6], [3, 3, 7, 7]]),
                        "scores": FakeTensor([0.9, 0.8, 0.7]),
                        "labels": FakeTensor([1]),
                    }
                }
            )
        with pytest.raises(ValueError, match="boxes must have shape"):
            ev_box.update(
                {1: {"boxes": FakeTensor([[1, 1, 5]]), "scores": FakeTensor([0.9]), "labels": FakeTensor([1])}}
            )
        ev_segm = CocoEvaluator(gt, ["segm"])
        with pytest.raises(ValueError, match="masks length"):
            ev_segm.update(
                {
                    1: {
                        "masks": FakeTensor(np.zeros((1, 1, 16, 16), dtype=np.float32)),
                        "scores": FakeTensor([0.9, 0.8, 0.7]),
                        "labels": FakeTensor([1, 1, 1]),
                    }
                }
            )

    @pytest.mark.parametrize("rank0_materialized", [False, True])
    def test_synchronize_mixed_ranks_chunks_and_dicts(self, monkeypatch, rank0_materialized):
        torch = pytest.importorskip("torch")
        dist = torch.distributed

        chunk_r = (2, np.array([[2, 8, 10, 16, 16, 0.8, 2]], dtype=np.float64), None)
        dict_r = {"image_id": 1, "category_id": 1, "bbox": [4.0, 4.0, 12.0, 12.0], "score": 0.9}

        def all_gather_object(out, obj, group=None):
            if rank0_materialized:
                out[0] = obj
                out[1] = [chunk_r]
            else:
                out[0] = obj
                out[1] = [dict_r]

        monkeypatch.setattr(dist, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(dist, "all_gather_object", all_gather_object)

        ev = CocoEvaluator(_synthetic_gt(), ["bbox"])
        ev.update(
            {
                (1 if rank0_materialized else 2): {
                    "boxes": FakeTensor([[4.0, 4.0, 16.0, 16.0]] if rank0_materialized else [[8.0, 10.0, 24.0, 26.0]]),
                    "scores": FakeTensor([0.9] if rank0_materialized else [0.8]),
                    "labels": FakeTensor([1] if rank0_materialized else [2]),
                }
            }
        )
        if rank0_materialized:
            _ = ev.results["bbox"]
        ev.synchronize_between_processes()
        assert sorted(r["image_id"] for r in ev.results["bbox"]) == [1, 2]
