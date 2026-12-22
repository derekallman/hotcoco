"""Type stubs for the detection family namespace.

``DetectionEval`` lives only here, so its signature is here. Every other name is
re-exported from the top level, so its signature lives in ``__init__.pyi`` and
this file only restates its identity. Keep the two in sync — `tests/test_stubs.py`
checks the names and parameters.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy.typing as npt

from . import Annotations, Classes, Dataset, Image, Predictions, Report
from . import COCOeval as COCOeval
from . import Hierarchy as Hierarchy
from . import Params as Params
from . import StreamingEval as StreamingEval
from . import compare as compare

class DetectionEval:
    """Detection evaluation: ``update(gt, pred)``, then ``compute()`` for a ``Report``."""

    def __init__(
        self,
        geometry: str,
        *,
        protocol: str = "coco",
        classes: Classes | list[dict[str, Any]] | None = None,
        iou_thrs: list[float] | None = None,
        rec_thrs: list[float] | None = None,
        max_dets: Iterable[int] | None = None,
        area_ranges: dict[str, tuple[float, float]] | None = None,
        kpt_oks_sigmas: npt.ArrayLike | None = None,
        expand_dt: bool = False,
        use_cats: bool = True,
        keep_inputs: bool = False,
    ) -> None: ...
    def update(
        self,
        gt: Dataset | Sequence[Annotations | Image | dict[str, Any]],
        pred: Predictions | Sequence[Predictions | dict[str, Any]],
    ) -> None:
        """A ``Dataset`` and a ``Predictions``, paired by image id; or two lists
        with one item per image, paired by position. A dict item may carry
        ``image_id``. Under ``protocol="lvis"`` every ground-truth item carries
        the image's two lists: an ``Image``, or a dict with ``absent_labels``
        and ``partial_labels``."""

    def merge(self, other: DetectionEval) -> None: ...
    def compute(self) -> Report: ...

    # --- Read the matches: any time after an update ---
    def f_scores(self, beta: float = 1.0) -> dict[str, float | None]: ...
    def calibration(self, n_bins: int = 10, iou_threshold: float = 0.5) -> dict[str, Any]: ...
    def slice_by(self, slices: Mapping[str, Iterable[int] | Iterable[str]]) -> dict[str, Report]: ...

    # --- Read the inputs: after one whole ``Dataset``, or with ``keep_inputs=True`` ---
    def confusion_matrix(
        self, iou_thr: float = 0.5, max_det: int | None = None, min_score: float | None = None
    ) -> dict[str, Any]: ...
    def tide_errors(self, pos_thr: float = 0.5, bg_thr: float = 0.1) -> dict[str, Any]: ...
    def image_diagnostics(self, iou_thr: float = 0.5, score_thr: float = 0.5) -> dict[str, Any]: ...
    @property
    def geometry(self) -> str: ...
    @property
    def protocol(self) -> str: ...
    @property
    def classes(self) -> Classes | None: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

__all__ = ["COCOeval", "DetectionEval", "Hierarchy", "Params", "StreamingEval", "compare"]
