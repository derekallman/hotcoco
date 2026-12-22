"""Type stubs for hotcoco — a pure Rust port of pycocotools."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Sequence as _Sequence
from typing import Any, ClassVar, TypeAlias, overload

import numpy as np
import numpy.typing as npt

# Submodule namespaces. Re-exported explicitly (`as` form) so `from hotcoco
# import metrics` type-checks, not only `import hotcoco.metrics` — a stub
# package shadows the runtime `__init__.py`, so a checker sees only what this
# file declares. `mask` gets the same treatment: its signatures live in
# mask.pyi, which also makes `import hotcoco.mask` (the pycocotools migration
# form) resolve for the type checker.
from . import detection as detection
from . import mask as mask
from . import metrics as metrics
from . import panoptic as panoptic
from . import primitives as primitives
from . import semantic as semantic
from . import tracking as tracking

__version__: str

# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------

class COCO:
    """COCO dataset API — load, query, and convert annotations."""

    image_dir: str | None

    def __init__(
        self, annotation_file: str | os.PathLike[str] | dict[str, Any] | None = None, image_dir: str | None = None
    ) -> None: ...

    # --- Query ---
    def get_ann_ids(
        self,
        img_ids: int | Iterable[int] | None = ...,
        cat_ids: int | Iterable[int] | None = ...,
        area_rng: _Sequence[float] | None = None,
        iscrowd: bool | None = None,
    ) -> list[int]: ...
    def get_cat_ids(
        self, cat_nms: str | list[str] = ..., sup_nms: str | list[str] = ..., cat_ids: int | Iterable[int] | None = ...
    ) -> list[int]: ...
    def get_img_ids(
        self, img_ids: int | Iterable[int] | None = ..., cat_ids: int | Iterable[int] | None = ...
    ) -> list[int]: ...

    # --- Load ---
    def load_anns(self, ids: int | Iterable[int] | None = None) -> list[dict[str, Any]]: ...
    def load_cats(self, ids: int | Iterable[int] | None = None) -> list[dict[str, Any]]: ...
    def load_imgs(self, ids: int | Iterable[int] | None = None) -> list[dict[str, Any]]: ...
    def load_res(
        self,
        res: str | list[dict[str, Any]] | npt.NDArray[Any],
        *,
        segmentation: list[dict[str, Any] | list[list[float]]] | None = None,
    ) -> COCO: ...
    def cap_detections_per_image(self, max_det: int | None) -> COCO: ...

    # --- Masks ---
    def ann_to_rle(self, ann: dict[str, Any]) -> dict[str, Any]:
        """RLE in pycocotools format: ``{"size": [h, w], "counts": bytes}``."""
        ...
    def ann_to_mask(self, ann: dict[str, Any]) -> npt.NDArray[np.uint8]: ...

    # --- Properties ---
    @property
    def dataset(self) -> dict[str, Any]:
        """The dataset dict itself — the same object on every access; an edit is read back before the next call."""
        ...
    @dataset.setter
    def dataset(self, value: dict[str, Any]) -> None: ...
    @property
    def load_warnings(self) -> list[str]:
        """Warnings collected while loading/indexing; empty for a clean load."""
        ...
    @property
    def imgs(self) -> dict[int, dict[str, Any]]: ...
    @property
    def anns(self) -> dict[int, dict[str, Any]]: ...
    @property
    def cats(self) -> dict[int, dict[str, Any]]: ...

    # pycocotools' and lvis-api's index maps, each a ``defaultdict(list)``
    # built on the first read and kept until the dataset changes. Plain
    # attributes so that a subclass may assign them, as MMDetection's wrapper does.
    imgToAnns: dict[int, list[dict[str, Any]]]
    catToImgs: dict[int, list[int]]
    img_ann_map: dict[int, list[dict[str, Any]]]
    cat_img_map: dict[int, list[int]]

    # --- Utilities ---
    def create_index(self) -> None: ...
    def update_anns(
        self,
        anns: list[dict[str, Any]] | None = None,
        *,
        create: bool = False,
        ids: npt.ArrayLike | None = None,
        area: npt.ArrayLike | None = None,
    ) -> None:
        """Merge each dict into the annotation with its ``id``; an unknown id, or a
        misspelled field, raises ``KeyError`` unless ``create=True``.

        The column form, ``update_anns(ids=ids, area=area)``, writes ``area[i]`` to
        annotation ``ids[i]`` with no dict per annotation. Pass either the list or
        ``ids=``, not both."""
        ...
    def stats(self) -> dict[str, Any]: ...
    def healthcheck(self, dt: COCO | None = None) -> dict[str, Any]: ...
    def filter(
        self,
        cat_ids: list[int] | None = None,
        img_ids: list[int] | None = None,
        area_rng: list[float] | None = None,
        drop_empty_images: bool = True,
    ) -> COCO: ...
    def save(self, path: str) -> None: ...
    def split(
        self, val_frac: float = 0.2, test_frac: float | None = None, seed: int = 42
    ) -> tuple[COCO, COCO] | tuple[COCO, COCO, COCO]: ...
    def sample(self, n: int | None = None, frac: float | None = None, seed: int = 42) -> COCO: ...

    # --- Conversion ---
    def to_yolo(self, output_dir: str) -> dict[str, int]: ...
    def to_voc(self, output_dir: str) -> dict[str, int]: ...
    def to_cvat(self, output_path: str) -> dict[str, int]: ...
    def to_dota(self, output_dir: str) -> dict[str, int]: ...
    def to_oid(self, output_csv: str) -> dict[str, int]: ...
    def load_res_oid(self, csv_path: str, class_descriptions: str | None = None) -> COCO: ...
    @classmethod
    def from_arrays(
        cls,
        images: list[dict[str, Any]],
        categories: list[dict[str, Any]],
        image_ids: npt.ArrayLike,
        category_ids: npt.ArrayLike,
        boxes: npt.ArrayLike,
        *,
        ids: npt.ArrayLike | None = None,
        area: npt.ArrayLike | None = None,
        iscrowd: npt.ArrayLike | None = None,
        segmentation: list[dict[str, Any] | list[list[float]]] | None = None,
    ) -> COCO:
        """A dataset from columns, equal to ``COCO(dict)`` over the same annotations."""
        ...
    @classmethod
    def merge(cls, datasets: list[COCO]) -> COCO: ...
    @classmethod
    def from_yolo(cls, yolo_dir: str, images_dir: str | None = None) -> COCO: ...
    @classmethod
    def from_voc(cls, voc_dir: str) -> COCO: ...
    @classmethod
    def from_cvat(cls, cvat_path: str) -> COCO: ...
    @classmethod
    def from_dota(cls, label_dir: str, images_dir: str | None = None, categories: list[str] | None = None) -> COCO: ...
    @classmethod
    def from_oid(cls, csv_path: str, class_descriptions: str | None = None, images_dir: str | None = None) -> COCO: ...

    # --- Browse (Python-only) ---
    def browse(
        self,
        image_dir: str | None = None,
        dt: COCO | str | None = None,
        iou_type: str = "bbox",
        iou_thr: float = 0.5,
        eval: COCOeval | None = None,
        slices: dict[str, list[int]] | str | None = None,
        batch_size: int = 12,
        port: int = 7860,
    ) -> None: ...

    # --- pycocotools camelCase aliases ---
    def createIndex(self) -> None: ...
    def getAnnIds(
        self,
        imgIds: int | Iterable[int] = ...,
        catIds: int | Iterable[int] = ...,
        areaRng: _Sequence[float] | None = None,
        iscrowd: int | bool | None = None,
    ) -> list[int]:
        """pycocotools spellings: ``areaRng=[]`` means no range filter, ``iscrowd`` takes ``0``/``1``."""
        ...
    def getCatIds(
        self, catNms: str | list[str] = ..., supNms: str | list[str] = ..., catIds: int | Iterable[int] = ...
    ) -> list[int]: ...
    def getImgIds(self, imgIds: int | Iterable[int] = ..., catIds: int | Iterable[int] = ...) -> list[int]: ...
    def loadAnns(self, ids: int | Iterable[int]) -> list[dict[str, Any]]: ...
    def loadCats(self, ids: int | Iterable[int]) -> list[dict[str, Any]]: ...
    def loadImgs(self, ids: int | Iterable[int]) -> list[dict[str, Any]]: ...
    def loadRes(
        self,
        res: str | list[dict[str, Any]] | npt.NDArray[Any],
        *,
        segmentation: list[dict[str, Any] | list[list[float]]] | None = None,
    ) -> COCO: ...
    def annToRLE(self, ann: dict[str, Any]) -> dict[str, Any]: ...
    def annToMask(self, ann: dict[str, Any]) -> npt.NDArray[np.uint8]: ...
    # No camelCase converter aliases: an alias exists only where pycocotools has
    # that exact method name, and pycocotools has no converters.

# ---------------------------------------------------------------------------
# COCOeval
# ---------------------------------------------------------------------------

class COCOeval:
    """COCO evaluation — compute AP, AR, and diagnostic metrics."""

    def __init__(
        self,
        coco_gt: COCO | None = None,
        coco_dt: COCO | None = None,
        iou_type: str | None = None,
        lvis_style: bool = False,
        oid_style: bool = False,
        hierarchy: Hierarchy | None = None,
        *,
        cocoGt: COCO | None = None,
        cocoDt: COCO | None = None,
        iouType: str | None = None,
    ) -> None: ...

    # --- Core pipeline ---
    def evaluate(self) -> None: ...
    def accumulate(self) -> None: ...
    def summarize(self) -> None: ...
    def run(self) -> None: ...

    # --- Results ---
    def summary_lines(self) -> list[str]: ...
    def metric_keys(self) -> list[str]: ...
    def metric_defs(self) -> list[dict[str, Any]]: ...
    def get_results(self, prefix: str | None = None, per_class: bool = False) -> dict[str, float]: ...
    def print_results(self) -> None: ...
    def report(self) -> dict[str, Any]: ...
    def provenance(self) -> str: ...
    def is_benchmark_standard(self) -> bool: ...
    def reference_deviations(self) -> list[str]: ...
    def results(self, per_class: bool = False) -> dict[str, Any]: ...
    def save_results(self, path: str, per_class: bool = False) -> None: ...
    def f_scores(self, beta: float = 1.0) -> dict[str, float]: ...

    # --- Diagnostics ---
    def confusion_matrix(
        self, iou_thr: float = 0.5, max_det: int | None = None, min_score: float | None = None
    ) -> dict[str, Any]: ...
    def tide_errors(self, pos_thr: float = 0.5, bg_thr: float = 0.1) -> dict[str, Any]: ...
    def calibration(self, n_bins: int = 10, iou_threshold: float = 0.5) -> dict[str, Any]: ...
    def slice_by(self, slices: dict[str, list[int]] | Callable[[dict[str, Any]], str]) -> dict[str, Any]: ...
    def image_diagnostics(self, iou_thr: float = 0.5, score_thr: float = 0.5) -> dict[str, Any]: ...

    # --- Properties ---
    @property
    def params(self) -> Params:
        """The same live Params object every access; attribute *reads* on it return copies."""
        ...
    @params.setter
    def params(self, value: Params) -> None:
        """Stores a copy of ``value`` — mutate before assigning, or mutate ``ev.params`` after."""
        ...
    @property
    def stats(self) -> npt.NDArray[np.float64] | list[float]:
        """``[]`` before ``summarize()``; numpy float64 array after (pycocotools semantics)."""
        ...
    @stats.setter
    def stats(self, value: Any) -> None:
        """For a subclass whose ``summarize()`` computes its own values. Kept until the next
        ``evaluate()``, ``accumulate()``, or ``summarize()``."""
        ...
    @property
    def coco_gt(self) -> COCO:
        """A new object sharing the evaluator's data — assignments never reach the evaluator."""
        ...
    @property
    def coco_dt(self) -> COCO:
        """A new object sharing the evaluator's data — assignments never reach the evaluator."""
        ...
    @property
    def eval_imgs(self) -> list[dict[str, Any]]:
        """Per-image match records: one per image, category and area range that has
        a ground truth or a detection."""
        ...

    @property
    def ious(self) -> dict[tuple[int, int], npt.NDArray[np.float64] | list[Any]]:
        """pycocotools' ``ious``: ``{(image_id, category_id): (D, G) array or []}``; ``{}`` before ``evaluate()``."""
        ...
    @property
    def eval(self) -> dict[str, Any] | None: ...
    @property
    def virtual_cat_names(self) -> list[str]: ...

    # --- pycocotools camelCase aliases ---
    @property
    def cocoGt(self) -> COCO: ...
    @property
    def cocoDt(self) -> COCO: ...
    @property
    def evalImgs(self) -> list[dict[str, Any] | None]:
        """pycocotools' layout of ``eval_imgs``: ``K * A * I`` entries, category by area
        range by image, ``None`` where an image has nothing of the category."""
        ...

# ---------------------------------------------------------------------------
# StreamingEval
# ---------------------------------------------------------------------------

class StreamingEval:
    """Incremental evaluation — feed detector batches as they come, get a ``COCOeval`` back.

    ``dt_anns`` is a list of dicts or the ``(N, 7)`` float array ``load_res`` accepts.

    ``update()`` raises ``KeyError`` naming every category id in the batch that
    ``categories`` does not list, and leaves the evaluator as it was.

    The state pickles and copies with ``copy.copy`` and ``copy.deepcopy``.
    ``StreamingEval.merge(...)`` combines the evaluators of a run split across
    ranks, and ``to_bytes()`` / ``from_bytes()`` move the state between
    processes.
    """

    def __init__(
        self,
        categories: list[dict[str, Any]],
        iou_type: str | None = None,
        lvis_style: bool = False,
        params: Params | None = None,
    ) -> None: ...
    def update(
        self,
        images: list[dict[str, Any]],
        gt_anns: list[dict[str, Any]],
        dt_anns: list[dict[str, Any]] | npt.NDArray[np.floating],
        *,
        segmentation: list[dict[str, Any] | list[list[float]]] | None = None,
    ) -> None: ...
    def finalize(self) -> COCOeval: ...
    @classmethod
    def merge(cls, evaluators: Iterable[StreamingEval]) -> StreamingEval: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> StreamingEval: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def __setstate__(self, state: bytes) -> None: ...

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------

class Params:
    """Evaluation parameters controlling IoU thresholds, area ranges, and max detections.

    Attribute reads return **copies**: ``p.max_dets.append(200)`` mutates a
    temporary and is a silent no-op. Assign whole values instead:
    ``p.max_dets = [1, 10, 100, 200]``.

    ``iou_thrs`` and ``rec_thrs`` are stored as given. The default grid rounded
    through ``float32``, as ``torch.linspace`` builds it, is evaluated as
    pycocotools evaluates it and counts as the default: no warning, and
    ``provenance()`` stays ``'parity_verified'``.
    """

    def __init__(self, iou_type: str = "bbox") -> None: ...

    iou_type: str
    img_ids: list[int]
    cat_ids: list[int]
    iou_thrs: list[float]
    rec_thrs: list[float]
    max_dets: list[int]
    area_rng: list[list[float]]
    area_rng_lbl: list[str]
    use_cats: bool
    expand_dt: bool
    kpt_oks_sigmas: list[float]

    # --- pycocotools camelCase aliases ---
    iouType: str
    imgIds: list[int]
    catIds: list[int]
    iouThrs: npt.NDArray[np.float64]
    recThrs: npt.NDArray[np.float64]
    maxDets: list[int]
    areaRng: list[list[float]]
    areaRngLbl: list[str]
    useCats: bool
    # `expand_dt` has no alias here: it is hotcoco's Open Images extension, and
    # pycocotools has no field of that name to be compatible with.

# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------

class Hierarchy:
    """Category hierarchy for OID-style evaluation."""

    @staticmethod
    def from_parent_map(parent_map: dict[int, int]) -> Hierarchy: ...
    @staticmethod
    def from_file(path: str, label_to_id: dict[str, int] | None = None) -> Hierarchy: ...
    @staticmethod
    def from_dict(tree_dict: dict[str, Any], label_to_id: dict[str, int] | None = None) -> Hierarchy: ...
    def ancestors(self, cat_id: int) -> list[int]: ...
    def children(self, cat_id: int) -> list[int]: ...
    def parent(self, cat_id: int) -> int | None: ...

# ---------------------------------------------------------------------------
# Module-level functions
# ---------------------------------------------------------------------------

@overload
def compare(
    eval_a: detection.DetectionEval,
    eval_b: detection.DetectionEval,
    n_bootstrap: int = 0,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]: ...
@overload
def compare(
    eval_a: COCOeval, eval_b: COCOeval, n_bootstrap: int = 0, seed: int = 42, confidence: float = 0.95
) -> dict[str, Any]: ...
def init_as_pycocotools() -> None: ...
def init_as_lvis() -> None: ...

# ---------------------------------------------------------------------------
# Warning categories
# ---------------------------------------------------------------------------

class HotcocoWarning(UserWarning):
    """Base class for every Python warning hotcoco emits; never emitted itself."""

class ReferenceDeviationWarning(HotcocoWarning):
    """The run is configured differently from the reference implementation."""

class CallOrderWarning(HotcocoWarning):
    """A method was called before the step it needs."""

class ConversionWarning(HotcocoWarning):
    """A format converter imported part of its input."""

class DatasetWarning(HotcocoWarning):
    """A dataset loaded with a problem the loader tolerated; the text is also on ``COCO.load_warnings``."""

class DropInWarning(HotcocoWarning):
    """A drop-in shim could not take over everything, such as ``init_as_pycocotools()`` after the real import."""

class HotcocoDeprecationWarning(HotcocoWarning, DeprecationWarning):
    """The call uses a name that goes away in hotcoco 2.0; the message says what to use instead."""

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The data model: Masks, Class, Classes, Annotations, Predictions, Image, Dataset
# ---------------------------------------------------------------------------

# An image id or a label is an ``int`` or a ``str``, whichever the data was given,
# and it comes back as given. Only the caller knows which that is, so it is ``Any``
# here: a union would have every caller check for the kind their data never has.
_GivenId: TypeAlias = Any
# A column of them: ``int64``, or an ``object`` array of ``str``.
_IdColumn: TypeAlias = npt.NDArray[Any]
# One id or several, to look up.
_Ids: TypeAlias = int | str | Iterable[int] | Iterable[str] | npt.NDArray[Any]

class Masks:
    """A batch of masks, checked once when made. One mask is a batch of one."""

    @staticmethod
    def from_arrays(masks: npt.NDArray[np.bool_] | npt.NDArray[np.uint8]) -> Masks: ...
    @staticmethod
    def from_rle(rles: _Sequence[dict[str, Any]]) -> Masks: ...
    @staticmethod
    def from_polygons(polygons: _Sequence[_Sequence[_Sequence[float]]], *, height: int, width: int) -> Masks: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: int | slice) -> Masks: ...
    @property
    def area(self) -> npt.NDArray[np.int64]: ...
    @property
    def xyxy(self) -> npt.NDArray[np.float64]: ...
    @property
    def sizes(self) -> npt.NDArray[np.int64]: ...
    def to_arrays(self) -> npt.NDArray[np.bool_]: ...
    def to_rle(self) -> list[dict[str, Any]]: ...
    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __reduce__(self) -> tuple[Any, ...]: ...

class Class:
    """One class of a dataset: its label, its name, and the facts recorded about it."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    @property
    def label(self) -> _GivenId: ...
    @property
    def name(self) -> str: ...
    @property
    def supercategory(self) -> str | None: ...
    @property
    def frequency(self) -> str | None: ...
    @property
    def isthing(self) -> bool | None: ...
    @property
    def keypoints(self) -> list[str] | None: ...
    @property
    def skeleton(self) -> list[list[int]] | None: ...
    @property
    def synset(self) -> str | None: ...
    @property
    def parents(self) -> list[str]: ...
    @property
    def ancestors(self) -> list[str]: ...
    @property
    def extra(self) -> dict[str, Any]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Classes:
    """The class list of a dataset, keyed by label. Goes wherever labels go."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    def __len__(self) -> int: ...
    def __getitem__(self, label: int | str) -> Class: ...
    def __contains__(self, label: object) -> bool: ...
    def __iter__(self) -> Iterator[_GivenId]: ...
    def keys(self) -> list[_GivenId]: ...
    def values(self) -> list[Class]: ...
    def items(self) -> list[tuple[_GivenId, Class]]: ...
    def filter(
        self,
        condition: Callable[[Class], bool] | None = None,
        /,
        *,
        labels: _Ids | Classes | None = None,
        name: str | _Sequence[str] | None = None,
        supercategory: str | _Sequence[str] | None = None,
        frequency: str | _Sequence[str] | None = None,
        isthing: bool | None = None,
        synset: str | _Sequence[str] | None = None,
        parents: str | _Sequence[str] | None = None,
        ancestors: str | _Sequence[str] | None = None,
    ) -> Classes: ...
    def with_parents(self, mapping: dict[str, str | _Sequence[str]]) -> Classes: ...
    def with_oid_hierarchy(
        self, path: str | os.PathLike[str], class_descriptions: str | os.PathLike[str] | None = None
    ) -> Classes: ...
    def with_synsets(self, mapping: dict[_GivenId, str]) -> Classes: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Annotations:
    """Labeled objects, as equal-length columns: a whole dataset's, or one image's."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    def __init__(
        self,
        *,
        labels: npt.ArrayLike | None = None,
        xyxy: npt.ArrayLike | None = None,
        xywh: npt.ArrayLike | None = None,
        cxcywh: npt.ArrayLike | None = None,
        masks: Masks | npt.NDArray[np.bool_] | npt.NDArray[np.uint8] | None = None,
        image_ids: npt.ArrayLike | None = None,
        crowd: npt.ArrayLike | None = None,
        area: npt.ArrayLike | None = None,
        keypoints: npt.ArrayLike | None = None,
        group_of: npt.ArrayLike | None = None,
        track_ids: npt.ArrayLike | None = None,
        visibility: npt.ArrayLike | None = None,
        ignore: npt.ArrayLike | None = None,
    ) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: int | slice) -> Annotations: ...
    @property
    def labels(self) -> _IdColumn | None: ...
    @property
    def image_ids(self) -> _IdColumn | None: ...
    @property
    def ids(self) -> _IdColumn | None: ...
    @property
    def track_ids(self) -> _IdColumn | None: ...
    @property
    def sequence_ids(self) -> _IdColumn | None: ...
    @property
    def frame_ids(self) -> npt.NDArray[np.int64] | None: ...
    @property
    def xyxy(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def xywh(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def cxcywh(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def masks(self) -> Masks | None: ...
    @property
    def crowd(self) -> npt.NDArray[np.bool_]: ...
    @property
    def area(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def keypoints(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def group_of(self) -> npt.NDArray[np.bool_] | None: ...
    @property
    def visibility(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def ignore(self) -> npt.NDArray[np.bool_] | None: ...
    def filter(
        self,
        condition: Callable[[Annotations], npt.ArrayLike] | npt.NDArray[np.bool_] | _Sequence[bool] | None = None,
        /,
        *,
        image_ids: _Ids | None = None,
        labels: _Ids | Classes | None = None,
        sequence_ids: _Ids | None = None,
        track_ids: _Ids | None = None,
    ) -> Annotations: ...
    def to_records(self) -> list[dict[str, Any]]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Predictions:
    """A model's objects: the same columns as ``Annotations``, plus scores."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    def __init__(
        self,
        *,
        labels: npt.ArrayLike | None = None,
        xyxy: npt.ArrayLike | None = None,
        xywh: npt.ArrayLike | None = None,
        cxcywh: npt.ArrayLike | None = None,
        scores: npt.ArrayLike | None = None,
        masks: Masks | npt.NDArray[np.bool_] | npt.NDArray[np.uint8] | None = None,
        image_ids: npt.ArrayLike | None = None,
        crowd: npt.ArrayLike | None = None,
        area: npt.ArrayLike | None = None,
        keypoints: npt.ArrayLike | None = None,
        track_ids: npt.ArrayLike | None = None,
        sequence_ids: npt.ArrayLike | None = None,
        frame_ids: npt.ArrayLike | None = None,
    ) -> None: ...
    @staticmethod
    def load(path: str | os.PathLike[str]) -> Predictions: ...
    @staticmethod
    def from_records(records: _Sequence[dict[str, Any]]) -> Predictions: ...
    @staticmethod
    def from_oid(csv_path: str | os.PathLike[str], images_dir: str | os.PathLike[str] | None = None) -> Predictions: ...
    @staticmethod
    def from_mot(pred_folder: str | os.PathLike[str]) -> Predictions: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: int | slice) -> Predictions: ...
    @property
    def labels(self) -> _IdColumn | None: ...
    @property
    def image_ids(self) -> _IdColumn | None: ...
    @property
    def ids(self) -> _IdColumn | None: ...
    @property
    def track_ids(self) -> _IdColumn | None: ...
    @property
    def sequence_ids(self) -> _IdColumn | None: ...
    @property
    def frame_ids(self) -> npt.NDArray[np.int64] | None: ...
    @property
    def scores(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def xyxy(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def xywh(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def cxcywh(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def masks(self) -> Masks | None: ...
    @property
    def crowd(self) -> npt.NDArray[np.bool_]: ...
    @property
    def area(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def keypoints(self) -> npt.NDArray[np.float64] | None: ...
    def filter(
        self,
        condition: Callable[[Predictions], npt.ArrayLike] | npt.NDArray[np.bool_] | _Sequence[bool] | None = None,
        /,
        *,
        image_ids: _Ids | None = None,
        labels: _Ids | Classes | None = None,
        sequence_ids: _Ids | None = None,
        track_ids: _Ids | None = None,
    ) -> Predictions: ...
    def top_k(self, k: int) -> Predictions: ...
    @staticmethod
    def concat(parts: _Sequence[Predictions]) -> Predictions: ...
    def map_labels(self, mapping: dict[_GivenId, _GivenId | None]) -> Predictions: ...
    def to_records(self) -> list[dict[str, Any]]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Image:
    """One image of a dataset and its facts."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    @property
    def id(self) -> _GivenId: ...
    @property
    def file_name(self) -> str | None: ...
    @property
    def width(self) -> int | None: ...
    @property
    def height(self) -> int | None: ...
    @property
    def annotations(self) -> Annotations: ...
    @property
    def absent_labels(self) -> list[_GivenId]: ...
    @property
    def partial_labels(self) -> list[_GivenId]: ...
    @property
    def license(self) -> int | None: ...
    @property
    def coco_url(self) -> str | None: ...
    @property
    def flickr_url(self) -> str | None: ...
    @property
    def date_captured(self) -> str | None: ...
    @property
    def sequence_id(self) -> _GivenId | None: ...
    @property
    def frame_id(self) -> int | None: ...
    @property
    def extra(self) -> dict[str, Any]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Sequence:
    """One video of a dataset: its frames in order, and its facts."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int) -> Image: ...
    @overload
    def __getitem__(self, key: slice) -> list[Image]: ...
    def __iter__(self) -> Iterator[Image]: ...
    @property
    def id(self) -> _GivenId: ...
    @property
    def name(self) -> str | None: ...
    @property
    def width(self) -> int | None: ...
    @property
    def height(self) -> int | None: ...
    @property
    def frame_rate(self) -> float | None: ...
    @property
    def absent_labels(self) -> list[_GivenId]: ...
    @property
    def partial_labels(self) -> list[_GivenId]: ...
    @property
    def annotations(self) -> Annotations: ...
    @property
    def extra(self) -> dict[str, Any]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Dataset:
    """A ground truth: a list of images, the class list, and every annotation."""

    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

    @staticmethod
    def load(path: str | os.PathLike[str]) -> Dataset: ...
    @staticmethod
    def from_dict(data: dict[str, Any]) -> Dataset: ...
    @staticmethod
    def from_yolo(yolo_dir: str | os.PathLike[str], images_dir: str | os.PathLike[str] | None = None) -> Dataset: ...
    @staticmethod
    def from_voc(voc_dir: str | os.PathLike[str]) -> Dataset: ...
    @staticmethod
    def from_cvat(cvat_path: str | os.PathLike[str]) -> Dataset: ...
    @staticmethod
    def from_dota(
        label_dir: str | os.PathLike[str],
        images_dir: str | os.PathLike[str] | None = None,
        classes: _Sequence[str] | None = None,
    ) -> Dataset: ...
    @staticmethod
    def from_oid(
        csv_path: str | os.PathLike[str],
        class_descriptions: str | os.PathLike[str] | None = None,
        images_dir: str | os.PathLike[str] | None = None,
    ) -> Dataset: ...
    @staticmethod
    def from_mot(gt_folder: str | os.PathLike[str]) -> Dataset: ...
    def to_dict(self) -> dict[str, Any]: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    def to_yolo(self, output_dir: str | os.PathLike[str]) -> dict[str, int]: ...
    def to_voc(self, output_dir: str | os.PathLike[str]) -> dict[str, int]: ...
    def to_cvat(self, output_path: str | os.PathLike[str]) -> dict[str, int]: ...
    def to_dota(self, output_dir: str | os.PathLike[str]) -> dict[str, int]: ...
    def to_oid(self, output_csv: str | os.PathLike[str]) -> dict[str, int]: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int) -> Image: ...
    @overload
    def __getitem__(self, key: slice) -> Dataset: ...
    def __iter__(self) -> Iterator[Image]: ...
    @property
    def annotations(self) -> Annotations: ...
    @property
    def classes(self) -> Classes: ...
    @property
    def sequences(self) -> list[Sequence]: ...
    @overload
    def get(self, *, image_id: int | str) -> Image: ...
    @overload
    def get(self, *, sequence_id: int | str) -> Sequence: ...
    def filter(
        self,
        condition: Callable[[Annotations], npt.ArrayLike] | npt.NDArray[np.bool_] | _Sequence[bool] | None = None,
        /,
        *,
        image_ids: _Ids | None = None,
        labels: _Ids | Classes | None = None,
        sequence_ids: _Ids | None = None,
        track_ids: _Ids | None = None,
    ) -> Dataset: ...
    def split(
        self, val_frac: float = 0.2, test_frac: float | None = None, seed: int = 42
    ) -> tuple[Dataset, Dataset] | tuple[Dataset, Dataset, Dataset]: ...
    def sample(self, n: int | None = None, frac: float | None = None, seed: int = 42) -> Dataset: ...
    @staticmethod
    def concat(datasets: _Sequence[Dataset]) -> Dataset: ...
    def map_labels(self, mapping: dict[_GivenId, _GivenId | None]) -> Dataset: ...
    def stats(self) -> dict[str, Any]: ...
    def healthcheck(self) -> dict[str, Any]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

class Report:
    """The result of an evaluation, the same shape for every family.

    Made by an evaluator's ``compute()`` or by ``Report.load()``; there is no
    public constructor, so ``provenance`` is always the producer's.
    """

    @property
    def task(self) -> str: ...
    @property
    def provenance(self) -> str: ...
    @property
    def hotcoco_version(self) -> str: ...
    @property
    def deviations(self) -> list[str]: ...
    @property
    def metrics(self) -> dict[str, float | None]: ...
    @property
    def per_class(self) -> dict[str, dict[str, float]]: ...
    @property
    def per_group(self) -> dict[str, dict[str, float]]: ...
    @property
    def curves(self) -> dict[str, npt.NDArray[np.float64]]: ...
    @property
    def params(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @staticmethod
    def load(path: str | os.PathLike[str]) -> Report: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

# ---------------------------------------------------------------------------
# LVIS drop-in surface (lvis-api spellings)
# ---------------------------------------------------------------------------

class LVISeval:
    """Drop-in for lvis-api ``LVISEval`` — constructs a ``COCOeval`` with ``lvis_style=True``."""

    def __new__(cls, gt: COCO, dt: COCO, iou_type: str = "segm") -> COCOeval: ...

# lvis-api spells it `LVISEval` (capital E); Detectron2 and MMDetection import
# that spelling.
LVISEval = LVISeval

class LVIS(COCO):
    """lvis-api's dataset class: a ``COCO`` with lvis-api's names, such as
    ``get_ann_ids`` and ``load_anns``. ``LVISResults`` makes one too."""

class LVISResults:
    """Drop-in for lvis-api ``LVISResults`` — ``lvis_gt.loadRes(results)`` capped
    to each image's ``max_dets`` highest-scoring detections (``-1`` or ``None``
    keeps all; an integral float is that integer).

    ``LVISeval`` evaluates the result as is, without its default 300 cap."""

    def __new__(
        cls, lvis_gt: COCO, results: str | list[dict[str, Any]] | npt.NDArray[Any], max_dets: int | float | None = 300
    ) -> LVIS: ...

# ---------------------------------------------------------------------------
# torchvision drop-in surface
# ---------------------------------------------------------------------------

class CocoDetection:
    """Drop-in for ``torchvision.datasets.CocoDetection`` backed by hotcoco."""

    root: str
    coco: COCO
    ids: list[int]
    transform: Callable[[Any], Any] | None
    target_transform: Callable[[Any], Any] | None
    transforms: Callable[[Any, Any], tuple[Any, Any]] | None

    def __init__(
        self,
        root: str,
        ann_file: str,
        transform: Callable[[Any], Any] | None = None,
        target_transform: Callable[[Any], Any] | None = None,
        transforms: Callable[[Any, Any], tuple[Any, Any]] | None = None,
    ) -> None: ...
    def __getitem__(self, index: int) -> tuple[Any, Any]: ...
    def __len__(self) -> int: ...

class CocoEvaluator:
    """Drop-in for the ``CocoEvaluator`` in torchvision's detection reference scripts."""

    coco_gt: COCO
    iou_types: list[str]
    coco_eval: dict[str, COCOeval | None]
    results: dict[str, list[dict[str, Any]]]

    def __init__(self, coco_gt: COCO, iou_types: str | list[str]) -> None: ...
    def update(self, predictions: dict[int, dict[str, Any]]) -> None: ...
    def synchronize_between_processes(self) -> None: ...
    def accumulate(self) -> None: ...
    def summarize(self) -> None: ...
    def get_results(self) -> dict[str, dict[str, float]]: ...
