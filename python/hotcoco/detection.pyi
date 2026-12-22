"""Type stubs for the detection family namespace.

``DetectionEval`` lives only here, so its signature is here. Every other name is
re-exported from the top level, so its signature lives in ``__init__.pyi`` and
this file only restates its identity. Keep the two in sync — `tests/test_stubs.py`
checks the names and parameters.
"""

from collections.abc import Iterable, Sequence
from typing import Any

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
        use_cats: bool = True,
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
    @property
    def geometry(self) -> str: ...
    @property
    def protocol(self) -> str: ...
    @property
    def classes(self) -> Classes | None: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

__all__ = ["COCOeval", "DetectionEval", "Hierarchy", "Params", "StreamingEval", "compare"]
