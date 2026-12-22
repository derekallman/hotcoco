"""Type stubs for hotcoco.tracking — HOTA, CLEAR, and Identity on 2D boxes."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, overload

import numpy.typing as npt

from . import Annotations, Dataset, Image, Predictions, Report
from . import Sequence as Video

METRIC_NAMES: list[str]

class TrackingEval:
    """Tracking evaluation against TrackEval: ``update(gt, pred)``, then
    ``compute()`` for a ``Report``."""

    def __init__(
        self,
        geometry: str | None = "box",
        *,
        protocol: str | None = None,
        clear_threshold: float = 0.5,
        identity_threshold: float = 0.5,
        benchmark: str | None = None,
    ) -> None: ...
    @overload
    def update(self, gt: Dataset | Video, pred: Predictions) -> None:
        """Every sequence of a ``Dataset``, or one of them with its predictions."""

    @overload
    def update(
        self,
        gt: Sequence[Annotations | Image | dict[str, Any]],
        pred: Sequence[Predictions | dict[str, Any]],
        *,
        sequence_id: int | str | None = None,
    ) -> None:
        """One video: two lists with one item per frame, in order."""

    @overload
    def update(self, name: str, gt: npt.ArrayLike, pred: npt.ArrayLike, *, num_frames: int) -> None:
        """MOTChallenge rows. Goes away in hotcoco 2.0."""

    def update_folders(
        self,
        gt_folder: str | os.PathLike[str],
        pred_folder: str | os.PathLike[str],
        *,
        seqmap: str | os.PathLike[str] | None = None,
    ) -> int: ...
    def merge(self, other: TrackingEval) -> None: ...
    @property
    def geometry(self) -> str: ...
    @property
    def protocol(self) -> str | None: ...
    @property
    def benchmark(self) -> str | None: ...
    @property
    def clear_threshold(self) -> float: ...
    @property
    def identity_threshold(self) -> float: ...
    def compute(self) -> Report: ...
    def sequence_curves(self, name: int | str) -> dict[str, list[float]]: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
