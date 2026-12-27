"""Write ``tests/fixtures/oid_cocoeval_1_7_0.pkl``: an Open Images ``COCOeval``,
with a class hierarchy, pickled by hotcoco 1.7.0.

``tests/test_parity_oid.py`` loads it, so a change to the pickled state that
1.7.0 cannot be read back from fails there. Run it under 1.7.0 itself:

    python -m venv /tmp/hc170 && /tmp/hc170/bin/pip install hotcoco==1.7.0
    /tmp/hc170/bin/python scripts/make_oid_pickle_1_7_0.py tests/fixtures/oid_cocoeval_1_7_0.pkl
"""

import contextlib
import io
import pickle
import sys
import warnings

import hotcoco
from hotcoco import COCO, COCOeval

assert hotcoco.__version__ == "1.7.0", hotcoco.__version__

categories = [
    {"id": 1, "name": "dog", "supercategory": "animal"},
    {"id": 2, "name": "animal"},
    {"id": 3, "name": "cup", "supercategory": "kitchenware"},
]
images = [{"id": i, "width": 100, "height": 100} for i in (1, 2)]
annotations = [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400},
    {"id": 2, "image_id": 2, "category_id": 3, "bbox": [10, 10, 30, 30], "area": 900},
]
gt = COCO({"images": images, "annotations": annotations, "categories": categories})
dt = gt.loadRes(
    [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 21], "score": 0.9},
        {"image_id": 2, "category_id": 3, "bbox": [50, 50, 10, 10], "score": 0.8},
        {"image_id": 2, "category_id": 3, "bbox": [10, 10, 30, 29], "score": 0.4},
    ]
)
ev = COCOeval(gt, dt, "bbox", oid_style=True)
with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
print([float(s) for s in ev.stats])
with open(sys.argv[1], "wb") as out:
    out.write(pickle.dumps(ev))
