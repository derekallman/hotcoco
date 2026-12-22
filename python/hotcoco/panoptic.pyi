"""Type stubs for hotcoco.panoptic — PQ, SQ, RQ."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from . import COCO, Classes, Report

METRIC_NAMES: list[str]

class PanopticEval:
    """Panoptic quality evaluation against panopticapi's protocol.

    ``PanopticEval(gt, pred)`` compares two whole datasets.
    ``PanopticEval(classes=...)`` is given its images by ``update``."""

    def __init__(
        self,
        gt: str | os.PathLike[str] | COCO | dict[str, Any] | None = None,
        pred: str | os.PathLike[str] | COCO | dict[str, Any] | None = None,
        *,
        classes: Classes | list[dict[str, Any]] | None = None,
        gt_folder: str | os.PathLike[str] | None = None,
        pred_folder: str | os.PathLike[str] | None = None,
    ) -> None: ...
    def update(
        self,
        gt: Sequence[dict[str, Any] | tuple[Any, Sequence[dict[str, Any]]]],
        pred: Sequence[dict[str, Any] | tuple[Any, Sequence[dict[str, Any]]]],
    ) -> None:
        """Two lists with one item per image, paired by position. An item is a dict
        with ``segmentation``, an ``(H, W)`` map of segment ids, and
        ``segments_info``, a list of dicts with ``id`` and ``category_id``, or the
        pair of the two. A dict item may carry ``image_id``."""

    def merge(self, other: PanopticEval) -> None: ...
    def evaluate(self) -> None: ...
    def compute(self) -> Report: ...
    def summarize(self) -> None: ...
    def summary_lines(self) -> list[str]: ...
    def run(self) -> None: ...
    @property
    def stats(self) -> list[float]: ...
    @property
    def eval_imgs(self) -> list[dict[str, Any]]:
        """Per image: ``image_id``, ``matched`` ``(gt_id, pred_id, iou)``, ``missed``,
        ``false_positives``, ``ignored``."""
        ...
    def results(self) -> dict[str, Any]: ...
    def report(self) -> dict[str, Any]: ...
    def reference_deviations(self) -> list[str]: ...
    def provenance(self) -> str: ...

def pq_compute(
    gt_json_file: str | os.PathLike[str],
    pred_json_file: str | os.PathLike[str],
    gt_folder: str | os.PathLike[str] | None = None,
    pred_folder: str | os.PathLike[str] | None = None,
) -> dict[str, Any]: ...
