"""Multi-object tracking metrics — HOTA, CLEAR (MOTA, MOTP), Identity (IDF1), and TrackMAP.

The fourth metric family, beside :mod:`hotcoco.detection`,
:mod:`hotcoco.panoptic`, and :mod:`hotcoco.semantic`, on the same engine: the
assignment is ``primitives.lsap``, the formulas live in ``metrics``, and this
module drives them over MOTChallenge 2D boxes, MOTS masks, TAO / BURST, and
YouTube-VIS sequences and reports a ``Report``. The numbers and the field names
are TrackEval's.

The evaluator takes one sequence per ``update`` as rows in MOTChallenge
column order — ``frame, id, x, y, w, h, conf, class, visibility`` — with the
sequence's frame count::

    import numpy as np
    from hotcoco.tracking import TrackingEval

    ev = TrackingEval("MOT17")                      # MOT17's clean-up; None for your own data
    gt = np.loadtxt("MOT17-02-FRCNN/gt/gt.txt", delimiter=",", ndmin=2)
    pred = np.loadtxt("MyTracker/data/MOT17-02-FRCNN.txt", delimiter=",", ndmin=2)
    ev.update("MOT17-02-FRCNN", gt, pred, num_frames=600)
    report = ev.compute()
    print(report)                                   # TrackEval's HOTA, CLEAR, Identity, Count tables
    report.metrics["HOTA"]

Or a whole benchmark in the folder layout TrackEval reads::

    ev.update_folders("gt/mot_challenge/MOT17-train", "trackers/mot_challenge/MOT17-train/MyTracker/data")

Or typed ``Sequence`` and ``Dataset`` objects (including MOTS mask tracking)::

    from hotcoco import io

    gt = io.load_mots("gt/mots/train")
    pred = io.load_mots_predictions("trackers/MyTracker/data", gt=gt)
    ev = TrackingEval("MOTS")
    ev.update_dataset(gt, pred)
    report = ev.compute()

Each sequence is evaluated when it is added and only its result is kept, so an
evaluator pickles and two evaluators over different sequences ``merge()``.
"""

from .hotcoco import tracking as _tracking

TrackingEval = _tracking.TrackingEval
METRIC_NAMES = _tracking.METRIC_NAMES

__all__ = ["METRIC_NAMES", "TrackingEval"]
