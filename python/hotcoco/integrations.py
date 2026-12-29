"""PyTorch ecosystem integrations for hotcoco.

Provides ``CocoEvaluator`` and ``CocoDetection`` as drop-in replacements for
the equivalent classes in torchvision's detection reference scripts. No
torchvision or pycocotools dependency is required.

PyTorch and Pillow are optional — only needed when calling methods that use
them: ``CocoDetection.__getitem__`` needs PIL, and ``synchronize_between_processes``
needs torch.distributed).
"""

from __future__ import annotations

import os
import warnings
from collections import defaultdict

import numpy as _np

from . import mask as mask_utils
from .hotcoco import COCO, CallOrderWarning, COCOeval, Params


class CocoDetection:
    """A COCO-format detection dataset compatible with ``torch.utils.data.DataLoader``.

    Drop-in replacement for ``torchvision.datasets.CocoDetection`` backed by
    hotcoco instead of pycocotools. Does not inherit from any torch class —
    duck-typing is sufficient for ``DataLoader``.

    Parameters
    ----------
    root : str
        Root directory of images.
    ann_file : str
        Path to COCO-format annotation JSON file.
    transform : callable, optional
        Transform applied to the PIL image.
    target_transform : callable, optional
        Transform applied to the list of annotation dicts.
    transforms : callable, optional
        Joint transform applied to ``(image, target)``. Applied *after*
        individual transforms.
    """

    def __init__(self, root, ann_file, transform=None, target_transform=None, transforms=None):
        self.root = root
        self.coco = COCO(ann_file)
        self.ids = sorted(self.coco.get_img_ids())
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms

    def _load_image(self, img_id):
        try:
            from PIL import Image
        except ImportError:
            raise ImportError("Pillow is required for CocoDetection. Install it with: pip install Pillow") from None
        img_info = self.coco.load_imgs([img_id])[0]
        path = os.path.join(self.root, img_info["file_name"])
        return Image.open(path).convert("RGB")

    def __getitem__(self, index):
        img_id = self.ids[index]
        ann_ids = self.coco.get_ann_ids(img_ids=[img_id])
        target = self.coco.load_anns(ann_ids)
        image = self._load_image(img_id)

        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self):
        return len(self.ids)

    def __repr__(self):
        return f"{self.__class__.__name__}(root={self.root!r}, num_images={len(self)})"


_MAX_F64_EXACT_INT = 1 << 53


def _exact_in_f64(value: int) -> bool:
    """Whether a non-negative Python integer round-trips exactly through float64."""
    return 0 <= value <= _MAX_F64_EXACT_INT


def _labels_exact_in_f64(labels) -> bool:
    """Whether every label in a 1-D numpy array round-trips exactly through float64."""
    if labels.dtype == _np.bool_:
        return True
    if _np.issubdtype(labels.dtype, _np.integer):
        if len(labels) == 0:
            return True
        if _np.issubdtype(labels.dtype, _np.unsignedinteger):
            return bool(_np.all(labels <= _MAX_F64_EXACT_INT))
        return bool(_np.all((labels >= 0) & (labels <= _MAX_F64_EXACT_INT)))
    if labels.dtype == object:
        return all(
            isinstance(v, (int, _np.integer)) and not isinstance(v, bool) and _exact_in_f64(int(v)) for v in labels
        )
    return True


def _to_numpy(value):
    """Convert a tensor, numpy array, or array-like to a CPU numpy array.

    Handles PyTorch tensors (including autograd tensors requiring ``detach()``
    and ``bfloat16`` tensors that numpy cannot represent) without importing
    ``torch``.
    """
    if isinstance(value, _np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16" and hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "numpy"):
        return _np.asarray(value.numpy())
    return _np.asarray(value)


def _first_seen(results, seen):
    """The detections of images not in ``seen``, whose ids join it.

    One call's detections for an image are kept together; the image's
    detections from a later call are the repeat.
    """
    fresh = {r["image_id"] for r in results} - seen
    seen |= fresh
    return [r for r in results if r["image_id"] in fresh]


def _first_seen_chunks(chunks, seen):
    """Columnar analogue of :func:`_first_seen` for ``(img_id, rows, rles)`` chunks."""
    fresh = {img_id for img_id, _, _ in chunks} - seen
    seen |= fresh
    return [chunk for chunk in chunks if chunk[0] in fresh]


def _materialize_chunk(iou_type, rows, rles):
    """Convert one columnar ``(rows, rles)`` chunk into COCO annotation dicts."""
    n = len(rows)
    if n == 0:
        return []
    img_ids = rows[:, 0].astype(_np.int64).tolist()
    scores = rows[:, 5].tolist()
    labels = rows[:, 6].astype(_np.int64).tolist()
    if iou_type == "bbox":
        bboxes = rows[:, 1:5].tolist()
        return [
            {"image_id": img_ids[i], "category_id": labels[i], "bbox": bboxes[i], "score": scores[i]} for i in range(n)
        ]
    if iou_type == "segm" and rles is not None:
        out = []
        for i in range(n):
            rle = rles[i]
            counts = rle["counts"]
            rle_seg = {"size": rle["size"], "counts": counts.decode("utf-8") if isinstance(counts, bytes) else counts}
            out.append({"image_id": img_ids[i], "category_id": labels[i], "segmentation": rle_seg, "score": scores[i]})
        return out
    return []


def _encode_mask_batch(masks, n):
    """Validate mask shape and RLE-encode an ``(N, 1, H, W)`` or ``(N, H, W)`` batch."""
    if masks.ndim == 4:
        if masks.shape[1] != 1:
            raise ValueError(f"masks must have shape (N, 1, H, W) or (N, H, W), got {masks.shape}")
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"masks must have shape (N, 1, H, W) or (N, H, W), got {masks.shape}")
    if masks.shape[0] != n:
        raise ValueError(f"masks length ({masks.shape[0]}) does not match scores length ({n})")
    binary = _np.ascontiguousarray(masks if masks.dtype == _np.bool_ else masks > 0.5)
    return mask_utils.encode(binary.transpose(1, 2, 0))


def _dict_records_for_image(original_id, iou_type, prediction, scores, labels, rles=None):
    """Build exact COCO dicts for one image's predictions."""
    n = len(scores)
    score_list = scores.tolist()
    label_list = labels.tolist()
    if iou_type == "bbox":
        boxes = _to_numpy(prediction["boxes"])
        if boxes.ndim != 2 or boxes.shape != (n, 4):
            raise ValueError(f"boxes must have shape ({n}, 4), got {boxes.shape}")
        return [
            {
                "image_id": original_id,
                "category_id": label_list[i],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score_list[i],
            }
            for i, (x1, y1, x2, y2) in enumerate(boxes.tolist())
        ]
    if iou_type == "segm":
        if rles is None:
            rles = _encode_mask_batch(_to_numpy(prediction["masks"]), n)
        out = []
        for i, rle in enumerate(rles):
            counts = rle["counts"]
            rle_seg = {"size": rle["size"], "counts": counts.decode("utf-8") if isinstance(counts, bytes) else counts}
            out.append(
                {"image_id": original_id, "category_id": label_list[i], "segmentation": rle_seg, "score": score_list[i]}
            )
        return out
    keypoints = _to_numpy(prediction["keypoints"])
    if keypoints.ndim < 2 or keypoints.shape[0] != n:
        raise ValueError(
            f"keypoints length ({keypoints.shape[0] if keypoints.ndim else 0}) does not match scores ({n})"
        )
    flat_kpts = keypoints.reshape(n, -1).tolist()
    return [
        {"image_id": original_id, "category_id": label_list[i], "keypoints": flat_kpts[i], "score": score_list[i]}
        for i in range(n)
    ]


class CocoEvaluator:
    """Distributed COCO evaluator for PyTorch training loops.

    Drop-in replacement for the ``CocoEvaluator`` in torchvision's detection
    reference scripts. Wraps hotcoco's ``COCOeval`` with a tensor-friendly
    ``update()`` interface and optional distributed synchronization.

    ``"bbox"`` and ``"segm"`` batches stay in columnar numpy arrays and use
    batch RLE encoding until :meth:`accumulate` passes them directly to Rust;
    reading ``evaluator.results`` materializes COCO dicts on demand into a real
    ``defaultdict(list)``.

    Parameters
    ----------
    coco_gt : COCO
        Ground-truth COCO object.
    iou_types : list[str]
        IoU types to evaluate, such as ``["bbox"]`` or ``["bbox", "segm"]``.

    Example
    -------
    ::

        evaluator = CocoEvaluator(coco_gt, ["bbox"])
        for images, targets in data_loader:
            outputs = model(images)
            predictions = {t["image_id"]: o for t, o in zip(targets, outputs)}
            evaluator.update(predictions)
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        evaluator.summarize()
    """

    def __init__(self, coco_gt, iou_types):
        if isinstance(iou_types, str):
            iou_types = [iou_types]
        self.coco_gt = coco_gt
        self.iou_types = iou_types
        self.coco_eval = {}
        self._chunks = defaultdict(list)
        self._dict_results = defaultdict(list)
        # Image ids already counted, per iou_type: a `DistributedSampler` pads
        # the last batch with repeats, and counting an image's detections
        # twice turns half of them into false positives.
        self._seen = defaultdict(set)

        for iou_type in iou_types:
            self.coco_eval[iou_type] = None

    def _flush_chunks(self, iou_type=None):
        """Materialize pending columnar chunks into ``self._dict_results``."""
        keys = [iou_type] if iou_type is not None else list(self._chunks)
        for key in keys:
            chunks = self._chunks.pop(key, None)
            if not chunks:
                continue
            target = self._dict_results[key]
            for _, rows, rles in chunks:
                target.extend(_materialize_chunk(key, rows, rles))

    @property
    def results(self):
        """COCO-format annotation dicts grouped by ``iou_type``.

        Reading this property materializes any pending columnar chunks for
        ``"bbox"`` and ``"segm"`` into a real ``defaultdict(list)`` so
        ``json.dumps``, ``copy``, and ``pickle`` behave normally.
        """
        self._flush_chunks()
        return self._dict_results

    @results.setter
    def results(self, value):
        self._chunks.clear()
        self._dict_results = value

    def update(self, predictions):
        """Accumulate predictions from one batch.

        Parameters
        ----------
        predictions : dict[int, dict]
            Mapping from image ID to a dict with keys depending on iou_type:

            - ``"bbox"``: ``{"boxes": Tensor(N,4), "scores": Tensor(N), "labels": Tensor(N)}``
              Boxes are in XYXY format; converted to XYWH internally.
            - ``"segm"``: ``{"masks": Tensor(N,1,H,W), "scores": Tensor(N), "labels": Tensor(N)}``
              Masks are thresholded at 0.5 and RLE-encoded internally.
            - ``"keypoints"``: ``{"keypoints": Tensor(N,K,3), "scores": Tensor(N),
              "labels": Tensor(N)}``
        """
        for iou_type in self.iou_types:
            seen = self._seen[iou_type]
            if iou_type in ("bbox", "segm") and not self._dict_results.get(iou_type):
                chunks, dicts = _prepare_chunks_or_dicts(predictions, iou_type, seen)
                if dicts:
                    self._flush_chunks(iou_type)
                    for _, rows, rles in chunks:
                        self._dict_results[iou_type].extend(_materialize_chunk(iou_type, rows, rles))
                    self._dict_results[iou_type].extend(dicts)
                    seen |= {img_id for img_id, _, _ in chunks}
                    seen |= {r["image_id"] for r in dicts}
                elif chunks:
                    self._chunks[iou_type].extend(_first_seen_chunks(chunks, seen))
            else:
                results = _prepare_for_coco(predictions, iou_type, seen)
                if results:
                    self._flush_chunks(iou_type)
                    self._dict_results[iou_type].extend(_first_seen(results, seen))

    def synchronize_between_processes(self):
        """Gather results across all distributed processes.

        No-op when ``torch.distributed`` is not initialized or the world
        size is 1. Works with any backend, including NCCL.
        """
        try:
            import torch.distributed as dist
        except ImportError:
            return
        if not dist.is_available() or not dist.is_initialized():
            return
        world_size = dist.get_world_size()
        if world_size == 1:
            return

        for iou_type in self.iou_types:
            # An object gather, not a byte-tensor gather: NCCL rejects CPU
            # tensors, and all_gather_object stages through the current CUDA
            # device itself under NCCL (torchvision's CocoEvaluator does the same).
            gathered: list[list] = [[] for _ in range(world_size)]
            use_chunks = iou_type in ("bbox", "segm") and not self._dict_results.get(iou_type)
            if use_chunks:
                local_payload = self._chunks[iou_type]
            else:
                self._flush_chunks(iou_type)
                local_payload = self._dict_results[iou_type]

            dist.all_gather_object(gathered, local_payload)
            has_dicts = any(isinstance(item, dict) for rank_items in gathered for item in rank_items)
            # An image more than one rank evaluated counts once, the first
            # rank's, as torchvision's merge keeps the first of each image id.
            seen: set = set()
            if has_dicts:
                all_results = []
                for rank_items in gathered:
                    flat = []
                    for item in rank_items:
                        if isinstance(item, dict):
                            flat.append(item)
                        else:
                            _, rows, rles = item
                            flat.extend(_materialize_chunk(iou_type, rows, rles))
                    all_results.extend(_first_seen(flat, seen))
                self._dict_results[iou_type] = all_results
                self._chunks.pop(iou_type, None)
            else:
                all_chunks = []
                for rank_chunks in gathered:
                    all_chunks.extend(_first_seen_chunks(rank_chunks, seen))
                self._chunks[iou_type] = all_chunks
                self._dict_results.pop(iou_type, None)
            self._seen[iou_type] = seen

    def accumulate(self):
        """Create COCOeval objects and run evaluate + accumulate."""
        for iou_type in self.iou_types:
            chunks = self._chunks.get(iou_type)
            use_fast_path = iou_type in ("bbox", "segm") and not self._dict_results.get(iou_type) and bool(chunks)
            if use_fast_path:
                assert chunks is not None
                rows = _np.concatenate([r for _, r, _ in chunks], axis=0)
                if iou_type == "bbox":
                    coco_dt = self.coco_gt.load_res(rows)
                else:
                    rles = [rle for _, _, segs in chunks for rle in segs]
                    coco_dt = self.coco_gt.load_res(rows, segmentation=rles)
                    coco_dt.update_anns(
                        ids=_np.arange(1, len(rows) + 1), area=mask_utils.area(rles).astype(_np.float64)
                    )
            else:
                self._flush_chunks(iou_type)
                results = self._dict_results[iou_type]
                if not results:
                    warnings.warn(
                        f"hotcoco: no results for iou_type={iou_type!r}: "
                        "update() was not called, or every batch was empty",
                        CallOrderWarning,
                        stacklevel=2,
                    )
                    # Still evaluated, as torchvision evaluates an empty `COCO()`:
                    # a first epoch that predicts nothing reads
                    # `coco_eval["bbox"].stats` like any other.

                coco_dt = self.coco_gt.load_res(results)

            coco_eval = COCOeval(self.coco_gt, coco_dt, iou_type)

            # Set params to use all image IDs from GT so images with no
            # detections are still counted (affects recall).
            params = Params(iou_type=iou_type)
            params.img_ids = sorted(self.coco_gt.get_img_ids())
            coco_eval.params = params

            coco_eval.evaluate()
            coco_eval.accumulate()
            self.coco_eval[iou_type] = coco_eval

    def summarize(self):
        """Print evaluation metrics for each iou_type."""
        for iou_type in self.iou_types:
            ev = self.coco_eval.get(iou_type)
            if ev is None:
                warnings.warn(
                    f"hotcoco: no evaluation for iou_type={iou_type!r}: accumulate() was not called, or had no results",
                    CallOrderWarning,
                    stacklevel=2,
                )
                continue
            print(f"IoU metric: {iou_type}")
            ev.summarize()

    def get_results(self):
        """Return metrics as ``{iou_type: {metric_name: value}}``."""
        results = {}
        for iou_type in self.iou_types:
            ev = self.coco_eval.get(iou_type)
            if ev is not None:
                results[iou_type] = ev.get_results()
        return results


def _prepare_chunks_or_dicts(predictions, iou_type, seen):
    """Convert a batch of bbox or segm tensor predictions.

    Returns ``(chunks, dicts)``. Predictions whose ``image_id`` and
    ``category_id`` values round-trip exactly through float64 stay in
    ``chunks``; any prediction with an id outside ``[0, 2**53]`` emits exact
    COCO dicts into ``dicts`` instead of losing precision.
    """
    chunks = []
    dicts = []
    for img_id, prediction in predictions.items():
        original_id = img_id if isinstance(img_id, int) else int(img_id)
        if original_id in seen:
            continue

        raw_scores = prediction.get("scores", [])
        if len(raw_scores) == 0:
            continue

        scores = _to_numpy(raw_scores).reshape(-1)
        labels = _to_numpy(prediction["labels"]).reshape(-1)
        n = len(scores)
        if len(labels) != n:
            raise ValueError(f"labels length ({len(labels)}) does not match scores length ({n})")

        if not _exact_in_f64(original_id) or not _labels_exact_in_f64(labels):
            dicts.extend(_dict_records_for_image(original_id, iou_type, prediction, scores, labels))
            continue

        rows = _np.empty((n, 7), dtype=_np.float64)
        rows[:, 0] = original_id
        rows[:, 5] = scores.astype(_np.float64, copy=False)
        rows[:, 6] = labels.astype(_np.float64, copy=False)

        if iou_type == "bbox":
            boxes = _to_numpy(prediction["boxes"])
            if boxes.ndim != 2 or boxes.shape != (n, 4):
                raise ValueError(f"boxes must have shape ({n}, 4), got {boxes.shape}")
            boxes_f64 = boxes.astype(_np.float64, copy=False)
            rows[:, 1:3] = boxes_f64[:, :2]
            rows[:, 3:5] = boxes_f64[:, 2:4] - boxes_f64[:, :2]
            chunks.append((original_id, rows, None))
        else:
            rles = _encode_mask_batch(_to_numpy(prediction["masks"]), n)
            rows[:, 1:5] = mask_utils.to_bbox(rles)
            chunks.append((original_id, rows, rles))

    return chunks, dicts


def _prepare_for_coco(predictions, iou_type, seen=()):
    """Convert tensor predictions to COCO-format annotation dicts."""
    coco_results = []
    for img_id, prediction in predictions.items():
        original_id = img_id if isinstance(img_id, int) else int(img_id)
        if original_id in seen:
            continue

        raw_scores = prediction.get("scores", [])
        if len(raw_scores) == 0:
            continue

        scores = _to_numpy(raw_scores).reshape(-1)
        labels = _to_numpy(prediction["labels"]).reshape(-1)
        if len(labels) != len(scores):
            raise ValueError(f"labels length ({len(labels)}) does not match scores length ({len(scores)})")

        coco_results.extend(_dict_records_for_image(original_id, iou_type, prediction, scores, labels))

    return coco_results
