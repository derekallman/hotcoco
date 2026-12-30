"""Type stubs for hotcoco.io — sequence and tracking dataset loaders."""

from __future__ import annotations

import os

from . import Dataset, Predictions

def load_mot(gt_folder: str | os.PathLike[str], *, seqmap: str | os.PathLike[str] | None = None) -> Dataset: ...
def load_mot_predictions(
    pred_folder: str | os.PathLike[str], *, seqmap: str | os.PathLike[str] | None = None, gt: Dataset | None = None
) -> Predictions: ...
def load_mots(gt_folder: str | os.PathLike[str], *, seqmap: str | os.PathLike[str] | None = None) -> Dataset: ...
def load_mots_predictions(
    pred_folder: str | os.PathLike[str], *, seqmap: str | os.PathLike[str] | None = None, gt: Dataset | None = None
) -> Predictions: ...
