"""Sequence and dataset loaders for tracking benchmarks.

Reads MOTChallenge 2D box and MOTS mask benchmark directories into
sequence-backed :class:`hotcoco.Dataset` and :class:`hotcoco.Predictions`
objects ready for :class:`hotcoco.tracking.TrackingEval`::

    from hotcoco import io
    from hotcoco.tracking import TrackingEval

    gt = io.load_mots("gt/mots/train")
    pred = io.load_mots_predictions("trackers/MyTracker/data", gt=gt)
    ev = TrackingEval("MOTS")
    ev.update_dataset(gt, pred)
    report = ev.compute()
"""

from .hotcoco import io as _io

load_mot = _io.load_mot
load_mot_predictions = _io.load_mot_predictions
load_mots = _io.load_mots
load_mots_predictions = _io.load_mots_predictions
load_tao = _io.load_tao
load_tao_predictions = _io.load_tao_predictions

__all__ = ["load_mot", "load_mot_predictions", "load_mots", "load_mots_predictions", "load_tao", "load_tao_predictions"]
