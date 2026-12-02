"""Detection metrics — AP, AR, and the detection diagnostic suite.

One namespace per metric family: :mod:`hotcoco.panoptic`, :mod:`hotcoco.semantic`,
and :mod:`hotcoco.tracking` follow the same shape.

``DetectionEval`` is the native evaluator: ``update(gt, pred)`` with a
``hotcoco.Dataset`` and ``hotcoco.Predictions``, then ``compute()`` for a
``hotcoco.Report``::

    from hotcoco import Dataset, Predictions, detection

    ev = detection.DetectionEval("box")
    ev.update(Dataset.load("instances_val2017.json"), Predictions.load("detections.json"))
    print(ev.compute())

``hotcoco.detection.COCOeval`` *is* ``hotcoco.COCOeval``, the pycocotools
drop-in, re-exported under the family name. The top-level names are
compatibility guarantees: if you are replacing ``pycocotools``, keep importing
from the top level.

The LVIS helpers (``LVISeval``, ``LVISResults``, ``LVIS``) deliberately stay at
the top level: they exist to mirror ``lvis-api``'s import paths, so moving them
under a family namespace would defeat their purpose.
"""

from .hotcoco import COCOeval, DetectionEval, Hierarchy, Params, StreamingEval, compare

__all__ = ["COCOeval", "DetectionEval", "Hierarchy", "Params", "StreamingEval", "compare"]
