"""Multi-object tracking metrics — HOTA, CLEAR (MOTA, MOTP), and Identity (IDF1).

The fourth metric family, beside :mod:`hotcoco.detection`,
:mod:`hotcoco.panoptic`, and :mod:`hotcoco.semantic`, on the same engine: the
assignment is ``primitives.lsap``, the formulas live in ``metrics``, and this
module drives them over the sequences of a video dataset and reports a ``Report``.
The numbers and the field names are TrackEval's.

``update`` takes a whole dataset of videos and the predictions on it, such as a
MOTChallenge benchmark in the folders TrackEval reads::

    from hotcoco import Dataset, Predictions
    from hotcoco.tracking import TrackingEval

    gt = Dataset.from_mot("gt/mot_challenge/MOT17-train")
    pred = Predictions.from_mot("trackers/mot_challenge/MOT17-train/MyTracker/data")

    ev = TrackingEval(protocol="mot17")             # MOT17's clean-up; none for your own data
    ev.update(gt, pred)
    report = ev.compute()
    print(report)                                   # TrackEval's HOTA, CLEAR, Identity, Count tables
    report.metrics["HOTA"]

Or one video at a time from a loop, as a list of each frame's objects::

    ev = TrackingEval()
    ev.update(targets, outputs, sequence_id="walk-01")

Each sequence is evaluated when it is added and only its result is kept, so an
evaluator pickles and two evaluators over different sequences ``merge()``.
Only 2D boxes are covered so far; see the tracking guide for what is not.
"""

from .hotcoco import tracking as _tracking

TrackingEval = _tracking.TrackingEval
METRIC_NAMES = _tracking.METRIC_NAMES

__all__ = ["METRIC_NAMES", "TrackingEval"]
