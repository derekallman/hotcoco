"""LVIS parity: lvis-api LVISEval vs hotcoco LVISeval.

Runs both implementations on synthetic LVIS datasets covering:
  - neg_category_ids  (DT on confirmed-absent category → FP)
  - not_exhaustive_category_ids  (unmatched DT → ignored)
  - frequency field  (APr / APc / APf grouping)
  - Standard COCO-style matching (TP, FP)
  - Mixed scenarios: some images have GT, some don't

Compares all 13 LVIS metrics between the two implementations.
Tolerance: 1e-4 (same as the COCO parity tests).

    uv run pytest tests/test_parity_lvis.py -v
"""

import numpy as np
import pytest
from helpers import compare_metrics, written_json

# Compatibility shim: lvis-api 0.5.3 uses np.float, removed in numpy 1.24. Only
# patch what lvis actually needs; do NOT patch np.bool (breaks numpy.ma).
np.float = float  # type: ignore[attr-defined]

from hotcoco import COCO, LVISeval, LVISResults  # noqa: E402
from lvis import LVIS, LVISEval  # noqa: E402
from lvis import LVISResults as LVISResultsRef  # noqa: E402

TOL = 1e-4

# Every scenario below builds bbox data, so this is the only iou_type these
# comparisons ever exercise. LVIS segm parity is *not* covered here.
IOU_TYPE = "bbox"

# The 13 LVIS metric names (12 COCO-style + AR@300, APr/APc/APf), from the
# evaluator rather than restated, so a new metric cannot silently go uncompared.
METRIC_NAMES = LVISeval(COCO(), COCO(), IOU_TYPE).metric_keys()


# ── helpers ──────────────────────────────────────────────────────────────────


def bbox(x, y, w, h):
    return [float(x), float(y), float(w), float(h)]


def make_lvis_gt(images, annotations, categories):
    return {
        "info": {"description": "synthetic LVIS parity test"},
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "licenses": [],
    }


def run_lvis_ref(gt_path, dt_list, max_dets=300):
    """Run lvis-api LVISEval and return results dict."""
    lvis_gt = LVIS(gt_path)
    lvis_dt = LVISResultsRef(lvis_gt, dt_list, max_dets=max_dets)
    ev = LVISEval(lvis_gt, lvis_dt, IOU_TYPE)
    ev.run()
    return ev.results


def run_hotcoco(gt_path, dt_list, max_dets=None):
    """Run hotcoco LVISeval and return get_results() dict.

    ``max_dets=None`` hands ``LVISeval`` a plain ``load_res`` result, the
    analogue of lvis-api's path-or-list input; an int goes through
    ``LVISResults(max_dets=)`` first.
    """
    gt = COCO(gt_path)
    dt = gt.load_res(dt_list) if max_dets is None else LVISResults(gt, dt_list, max_dets=max_dets)
    ev = LVISeval(gt, dt, IOU_TYPE)
    ev.run()
    return ev.get_results()


def assert_matches_lvis_api(name, ref, got):
    # lvis-api omits keys whose value is -1 (undefined); hotcoco reports -1.0.
    # Both are read against the evaluator's own key list, so a key missing from
    # both sides is a -1/-1 pair the comparison sees, not a metric it never meets.
    unknown = (set(ref) | set(got)) - set(METRIC_NAMES)
    assert not unknown, f"{name}: keys outside the LVIS metric list: {sorted(unknown)}"
    ref_v = [ref.get(k, -1.0) for k in METRIC_NAMES]
    got_v = [got.get(k, -1.0) for k in METRIC_NAMES]
    mismatches = compare_metrics(ref_v, got_v, METRIC_NAMES, tolerance=TOL)
    assert not mismatches, f"{name}: {len(mismatches)} metric(s) differ from lvis-api\n" + "\n".join(
        m.line() for m in mismatches
    )


# ── dataset builders ─────────────────────────────────────────────────────────
# Each returns (gt_dataset, detections).


def _build_basic():
    """
    4 images, 3 categories:
      cat 1 freq="r", cat 2 freq="c", cat 3 freq="f"

    img 1: GT for cat 1 (area 400) and cat 2 (area 2500)
           neg_category_ids=[3]  → DT on cat 3 is FP
    img 2: GT for cat 1 (area 400)
           not_exhaustive_category_ids=[2]  → unmatched DT on cat 2 is ignored
    img 3: GT for cat 3 (area 9000)  (large area)
           neg_category_ids=[], not_exhaustive=[]
    img 4: no GT; neg_category_ids=[1]  → DT on cat 1 is FP
           not_exhaustive_category_ids=[2]  → DT on cat 2 is ignored
    """
    images = [
        {
            "id": 1,
            "file_name": "img1.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [3],
            "not_exhaustive_category_ids": [],
        },
        {
            "id": 2,
            "file_name": "img2.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [2],
        },
        {
            "id": 3,
            "file_name": "img3.jpg",
            "width": 200,
            "height": 200,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
        },
        {
            "id": 4,
            "file_name": "img4.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [1],
            "not_exhaustive_category_ids": [2],
        },
    ]
    categories = [
        {"id": 1, "name": "cat_r", "frequency": "r", "supercategory": "animal"},
        {"id": 2, "name": "cat_c", "frequency": "c", "supercategory": "animal"},
        {"id": 3, "name": "cat_f", "frequency": "f", "supercategory": "animal"},
    ]
    # GT annotations
    gt_anns = [
        # img 1
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": bbox(5, 5, 20, 20),
            "area": 400.0,
            "segmentation": [],
            "iscrowd": 0,
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 2,
            "bbox": bbox(30, 30, 50, 50),
            "area": 2500.0,
            "segmentation": [],
            "iscrowd": 0,
        },
        # img 2
        {
            "id": 3,
            "image_id": 2,
            "category_id": 1,
            "bbox": bbox(10, 10, 20, 20),
            "area": 400.0,
            "segmentation": [],
            "iscrowd": 0,
        },
        # img 3
        {
            "id": 4,
            "image_id": 3,
            "category_id": 3,
            "bbox": bbox(10, 10, 95, 95),
            "area": 9025.0,
            "segmentation": [],
            "iscrowd": 0,
        },
    ]
    # Detection results
    dts = [
        # img 1, cat 1: perfect match (TP)
        {"image_id": 1, "category_id": 1, "bbox": bbox(5, 5, 20, 20), "score": 0.95, "segmentation": []},
        # img 1, cat 2: good match (TP)
        {"image_id": 1, "category_id": 2, "bbox": bbox(30, 30, 50, 50), "score": 0.90, "segmentation": []},
        # img 1, cat 3: neg category → FP
        {"image_id": 1, "category_id": 3, "bbox": bbox(5, 5, 20, 20), "score": 0.85, "segmentation": []},
        # img 2, cat 1: perfect match (TP)
        {"image_id": 2, "category_id": 1, "bbox": bbox(10, 10, 20, 20), "score": 0.88, "segmentation": []},
        # img 2, cat 2: no GT, not_exhaustive → ignored
        {"image_id": 2, "category_id": 2, "bbox": bbox(20, 20, 30, 30), "score": 0.70, "segmentation": []},
        # img 3, cat 3: perfect match (TP)
        {"image_id": 3, "category_id": 3, "bbox": bbox(10, 10, 95, 95), "score": 0.92, "segmentation": []},
        # img 4, cat 1: neg category → FP
        {"image_id": 4, "category_id": 1, "bbox": bbox(5, 5, 20, 20), "score": 0.75, "segmentation": []},
        # img 4, cat 2: no GT, not_exhaustive → ignored
        {"image_id": 4, "category_id": 2, "bbox": bbox(10, 10, 30, 30), "score": 0.60, "segmentation": []},
    ]
    return make_lvis_gt(images, gt_anns, categories), dts


def _build_three_freq():
    """
    10 categories: 3 rare, 4 common, 3 frequent. Bounding boxes.

    5 images with various GT/DT patterns; tests that APr/APc/APf are computed
    correctly across groups.

    Every annotation here carries an empty `segmentation`, so this does not
    cover LVIS *segmentation* parity. Adding it means giving these annotations
    real polygons and running with `IOU_TYPE = "segm"`.
    """
    categories = (
        [{"id": i, "name": f"rare_{i}", "frequency": "r", "supercategory": "x"} for i in range(1, 4)]
        + [{"id": i, "name": f"common_{i}", "frequency": "c", "supercategory": "x"} for i in range(4, 8)]
        + [{"id": i, "name": f"freq_{i}", "frequency": "f", "supercategory": "x"} for i in range(8, 11)]
    )
    cat_ids = [c["id"] for c in categories]

    images = []
    gt_anns = []
    dts = []
    ann_id = 1

    rng = np.random.default_rng(0)

    for img_id in range(1, 6):
        # Randomly assign neg / not_exhaustive (avoid GT cats)
        neg_cats_for_img = []
        nexh_cats_for_img = []
        images.append(
            {
                "id": img_id,
                "file_name": f"img{img_id}.jpg",
                "width": 200,
                "height": 200,
                "neg_category_ids": neg_cats_for_img,
                "not_exhaustive_category_ids": nexh_cats_for_img,
            }
        )

        # Each image has GT for 4 randomly chosen categories
        chosen = rng.choice(cat_ids, size=4, replace=False).tolist()
        for cat_id in chosen:
            x, y = rng.integers(5, 50, size=2).tolist()
            w, h = rng.integers(20, 80, size=2).tolist()
            area = float(w * h)
            gt_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cat_id),
                    "bbox": bbox(x, y, w, h),
                    "area": area,
                    "segmentation": [],
                    "iscrowd": 0,
                }
            )
            # Matching DT with high score (TP)
            dts.append(
                {
                    "image_id": img_id,
                    "category_id": int(cat_id),
                    "bbox": bbox(
                        x + rng.integers(-2, 3),
                        y + rng.integers(-2, 3),
                        w + rng.integers(-2, 3),
                        h + rng.integers(-2, 3),
                    ),
                    "score": float(rng.uniform(0.7, 0.99)),
                    "segmentation": [],
                }
            )
            ann_id += 1

            # Occasionally add a false positive (FP) DT on same cat, different box
            if rng.random() < 0.3:
                dts.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cat_id),
                        "bbox": bbox(rng.integers(5, 50), rng.integers(5, 50), 15, 15),
                        "score": float(rng.uniform(0.3, 0.6)),
                        "segmentation": [],
                    }
                )

        # For all non-GT categories, decide neg/nexh/drop
        non_gt_cats = [c for c in cat_ids if c not in chosen]
        for cat_id in non_gt_cats:
            roll = rng.random()
            if roll < 0.3:
                neg_cats_for_img.append(int(cat_id))
                # Add DT → should be FP
                dts.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cat_id),
                        "bbox": bbox(5, 5, 10, 10),
                        "score": float(rng.uniform(0.4, 0.8)),
                        "segmentation": [],
                    }
                )
            elif roll < 0.5:
                nexh_cats_for_img.append(int(cat_id))
                # Add DT → should be ignored
                dts.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cat_id),
                        "bbox": bbox(5, 5, 10, 10),
                        "score": float(rng.uniform(0.4, 0.8)),
                        "segmentation": [],
                    }
                )
            # else: truly absent, no DT (dropped by federated filter)

    return make_lvis_gt(images, gt_anns, categories), dts


def _build_edge_cases():
    """
    Edge cases:
      - Category with no GT anywhere (APl=-1 expected)
      - Image with only not_exhaustive DTs, no GT (all ignored)
      - Multiple unmatched DTs on not_exhaustive category (none should be FP)
      - DT matching crowd GT (still TP)
      - Category present in both neg and not_exhaustive for different images
    """
    categories = [
        {"id": 1, "name": "ghost", "frequency": "r", "supercategory": "x"},  # no GT anywhere
        {"id": 2, "name": "crowd_cat", "frequency": "c", "supercategory": "x"},
        {"id": 3, "name": "nexh_cat", "frequency": "f", "supercategory": "x"},
    ]
    images = [
        # img1: cat 2 has crowd GT; cat 1 in neg (no GT → DT is FP for cat 1)
        {
            "id": 1,
            "file_name": "img1.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [1],
            "not_exhaustive_category_ids": [],
        },
        # img2: cat 3 is not_exhaustive, 3 DTs → all ignored
        {
            "id": 2,
            "file_name": "img2.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [3],
        },
        # img3: standard GT for cat 2 and cat 3
        {
            "id": 3,
            "file_name": "img3.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
        },
    ]
    gt_anns = [
        # img1: crowd GT for cat 2
        {
            "id": 1,
            "image_id": 1,
            "category_id": 2,
            "bbox": bbox(0, 0, 80, 80),
            "area": 6400.0,
            "segmentation": [],
            "iscrowd": 1,
        },
        # img3: regular GT for cat 2 and cat 3
        {
            "id": 2,
            "image_id": 3,
            "category_id": 2,
            "bbox": bbox(10, 10, 40, 40),
            "area": 1600.0,
            "segmentation": [],
            "iscrowd": 0,
        },
        {
            "id": 3,
            "image_id": 3,
            "category_id": 3,
            "bbox": bbox(5, 5, 30, 30),
            "area": 900.0,
            "segmentation": [],
            "iscrowd": 0,
        },
    ]
    dts = [
        # img1, cat 1: neg category → FP
        {"image_id": 1, "category_id": 1, "bbox": bbox(5, 5, 10, 10), "score": 0.9, "segmentation": []},
        # img1, cat 2: overlaps crowd GT (TP via crowd matching, ignored as DT)
        {"image_id": 1, "category_id": 2, "bbox": bbox(0, 0, 80, 80), "score": 0.95, "segmentation": []},
        {"image_id": 1, "category_id": 2, "bbox": bbox(5, 5, 70, 70), "score": 0.80, "segmentation": []},
        # img2, cat 3: not_exhaustive, 3 DTs → all ignored
        {"image_id": 2, "category_id": 3, "bbox": bbox(0, 0, 20, 20), "score": 0.88, "segmentation": []},
        {"image_id": 2, "category_id": 3, "bbox": bbox(30, 30, 20, 20), "score": 0.75, "segmentation": []},
        {"image_id": 2, "category_id": 3, "bbox": bbox(60, 60, 15, 15), "score": 0.55, "segmentation": []},
        # img3, cat 2: matches GT (TP)
        {"image_id": 3, "category_id": 2, "bbox": bbox(10, 10, 40, 40), "score": 0.92, "segmentation": []},
        # img3, cat 3: matches GT (TP)
        {"image_id": 3, "category_id": 3, "bbox": bbox(5, 5, 30, 30), "score": 0.85, "segmentation": []},
    ]
    return make_lvis_gt(images, gt_anns, categories), dts


def _build_over_300_per_image():
    """
    One image with 302 detections across four categories, so lvis-api's
    per-image cap (``LVISResults`` keeps the top 300 by score, all categories
    together) drops two of them. A per-(image, category) cap would keep all.

      cat 1 freq="r": GT box; its only detection ties the 300th-ranked score but
                      comes later in the results, so the stable sort drops it
                      → APr = 0 under the per-image cap, 1 under a per-cell cap.
      cat 2 freq="c": confirmed absent (neg_category_ids) → 100 FPs, no GT.
      cat 3 freq="f": GT box, matched by the top-scoring detection.
      cat 4 freq="f": not in the image's GT or negative list, so the federated
                      rule discards its 200 detections — after they have spent
                      their share of the 300.
    """
    images = [
        {
            "id": 1,
            "file_name": "img1.jpg",
            "width": 200,
            "height": 200,
            "neg_category_ids": [2],
            "not_exhaustive_category_ids": [],
        },
        # A second image so cat 4 has ground truth somewhere (else it has no AP).
        {
            "id": 2,
            "file_name": "img2.jpg",
            "width": 200,
            "height": 200,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
        },
    ]
    categories = [
        {"id": 1, "name": "rare", "frequency": "r"},
        {"id": 2, "name": "common", "frequency": "c"},
        {"id": 3, "name": "freq_a", "frequency": "f"},
        {"id": 4, "name": "freq_b", "frequency": "f"},
    ]
    gt_anns = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 40, 40), "area": 1600.0, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 3, "bbox": bbox(100, 100, 50, 50), "area": 2500.0, "iscrowd": 0},
        {"id": 3, "image_id": 2, "category_id": 4, "bbox": bbox(20, 20, 60, 60), "area": 3600.0, "iscrowd": 0},
    ]
    for a in gt_anns:
        a["segmentation"] = []

    def det(cat, box, score, img=1):
        return {"image_id": img, "category_id": cat, "bbox": box, "score": score, "segmentation": []}

    dts = [det(3, bbox(100, 100, 50, 50), 0.995)]
    dts += [det(4, bbox(i % 150, (i * 7) % 150, 20, 20), round(0.99 - i * 1e-4, 6)) for i in range(200)]
    dts += [det(2, bbox((i * 3) % 150, i % 150, 15, 15), round(0.96 - i * 1e-4, 6)) for i in range(100)]
    # Ties the 300th-ranked score (cat 2's 99th, 0.9502) and comes after it.
    dts.append(det(1, bbox(10, 10, 40, 40), round(0.96 - 98 * 1e-4, 6)))
    dts.append(det(4, bbox(20, 20, 60, 60), 0.9, img=2))
    return make_lvis_gt(images, gt_anns, categories), dts


def _build_flagged_ground_truth(flags):
    """One flagged ground truth with three detections on it, among plain ones.

    The three detections are what separates the rules. A COCO crowd region
    absorbs all three; an lvis-api `ignore` ground truth takes one match and
    leaves the other two as false positives; an unflagged one is a true
    positive and two false positives. lvis-api reads `ignore` and never
    `iscrowd`, so each flag has to move the numbers exactly as it does there.
    """

    def build():
        images = [
            {"id": i, "width": 200, "height": 200, "neg_category_ids": [], "not_exhaustive_category_ids": []}
            for i in (1, 2, 3)
        ]
        categories = [
            {"id": 1, "name": "a", "frequency": "f", "image_count": 3, "instance_count": 4},
            {"id": 2, "name": "b", "frequency": "c", "image_count": 1, "instance_count": 1},
        ]

        def gt(ann_id, img, cat, box, **extra):
            return {
                "id": ann_id,
                "image_id": img,
                "category_id": cat,
                "bbox": box,
                "area": box[2] * box[3],
                "segmentation": [],
                **extra,
            }

        gt_anns = [
            gt(1, 1, 1, bbox(10, 10, 40, 40)),
            gt(2, 1, 1, bbox(100, 100, 60, 60), **flags),
            gt(3, 2, 1, bbox(20, 20, 50, 50)),
            gt(4, 3, 1, bbox(30, 30, 40, 40)),
            gt(5, 3, 2, bbox(120, 20, 40, 40)),
        ]

        def det(img, cat, box, score):
            return {"image_id": img, "category_id": cat, "bbox": box, "score": score, "segmentation": []}

        dts = [
            det(1, 1, bbox(10, 10, 40, 40), 0.95),
            det(1, 1, bbox(100, 100, 60, 60), 0.90),
            det(1, 1, bbox(102, 102, 58, 58), 0.85),
            det(1, 1, bbox(110, 110, 30, 30), 0.80),  # inside the flagged box: high IoA, low IoU
            det(2, 1, bbox(22, 22, 50, 50), 0.75),
            det(3, 1, bbox(90, 90, 40, 40), 0.70),
            det(3, 2, bbox(120, 20, 40, 40), 0.65),
        ]
        return make_lvis_gt(images, gt_anns, categories), dts

    return build


SCENARIOS = [
    ("gt_ignore", _build_flagged_ground_truth({"ignore": 1})),
    ("gt_ignore_zero", _build_flagged_ground_truth({"ignore": 0})),
    ("gt_iscrowd", _build_flagged_ground_truth({"iscrowd": 1})),
    ("gt_ignore_and_iscrowd", _build_flagged_ground_truth({"ignore": 1, "iscrowd": 1})),
    ("basic", _build_basic),
    ("three_freq", _build_three_freq),
    ("edge_cases", _build_edge_cases),
    ("over_300_per_image", _build_over_300_per_image),
]


@pytest.mark.parametrize(("name", "build"), SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_all_13_metrics_match_lvis_api(name, build):
    gt_data, dts = build()
    with written_json(gt_data, quiet=True) as (gt_path,):
        ref = run_lvis_ref(gt_path, dts)
        got = run_hotcoco(gt_path, dts)

    assert_matches_lvis_api(name, ref, got)


@pytest.mark.parametrize("max_dets", [-1, 1000])
def test_lvis_results_cap_is_not_reapplied(max_dets):
    """A results set already capped by ``LVISResults`` is evaluated as is.

    lvis-api's ``LVISEval`` takes an ``LVISResults`` instance unchanged and
    caps only a path or list it loads itself, so ``max_dets=-1`` or ``1000``
    keeps the over-300 image's tied cat-1 detection — APr is 1, not 0.
    """
    gt_data, dts = _build_over_300_per_image()
    with written_json(gt_data, quiet=True) as (gt_path,):
        ref = run_lvis_ref(gt_path, dts, max_dets=max_dets)
        got = run_hotcoco(gt_path, dts, max_dets=max_dets)
    assert ref["APr"] == pytest.approx(1.0), "the scenario must exercise the cap"
    assert_matches_lvis_api(f"max_dets={max_dets}", ref, got)


def test_the_ground_truth_flags_move_the_lvis_numbers():
    """The four flag scenarios agreeing with lvis-api proves nothing if the
    flags do nothing: `ignore` has to change the result and `iscrowd` must not."""

    def ap(flags):
        gt_data, dts = _build_flagged_ground_truth(flags)()
        with written_json(gt_data, quiet=True) as (gt_path,):
            return run_hotcoco(gt_path, dts)["AP"]

    plain = ap({})
    assert ap({"iscrowd": 1}) == plain
    assert ap({"ignore": 0}) == plain
    assert ap({"ignore": 1}) != plain
    assert ap({"ignore": 1, "iscrowd": 1}) == ap({"ignore": 1})


def test_print_results_is_lvis_apis_text(capsys):
    """Detectron2's and MMDetection's LVIS evaluators log `print_results()`, and
    hotcoco printed its own `AP = 1.000` list instead of lvis-api's table."""
    import contextlib
    import io

    images = [{"id": 1, "width": 100, "height": 100, "neg_category_ids": [], "not_exhaustive_category_ids": []}]
    cats = [{"id": 1, "name": "a", "frequency": "f"}, {"id": 2, "name": "b", "frequency": "r"}]
    anns = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 20, 20), "area": 400.0}]
    dts = [{"image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 20, 20), "score": 0.9}]
    with written_json(make_lvis_gt(images, anns, cats)) as (gt_path,):
        ref = LVISEval(LVIS(gt_path), LVISResultsRef(LVIS(gt_path), [dict(d) for d in dts]), IOU_TYPE)
        ref.run()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            ref.print_results()
        expected = printed.getvalue().splitlines()

        gt = COCO(gt_path)
        ev = LVISeval(gt, LVISResults(gt, [dict(d) for d in dts]), IOU_TYPE)
        ev.run()
        capsys.readouterr()
        ev.print_results()
    assert capsys.readouterr().out.splitlines() == expected


class TestLVISResultsCapsPerImage:
    """``LVISResults`` accepted ``max_dets`` and ignored it; lvis-api keeps
    each image's top ``max_dets`` by score, across categories."""

    def _gt_and_dets(self):
        gt = COCO(
            {
                "images": [{"id": 1, "height": 100, "width": 100}, {"id": 2, "height": 100, "width": 100}],
                "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
                "annotations": [],
            }
        )
        box = [1, 1, 5, 5]
        dets = [
            {"image_id": 1, "category_id": 1, "bbox": box, "score": 0.2},
            {"image_id": 1, "category_id": 2, "bbox": box, "score": 0.9},
            {"image_id": 1, "category_id": 1, "bbox": box, "score": 0.5},
            {"image_id": 1, "category_id": 2, "bbox": box, "score": 0.5},
            {"image_id": 2, "category_id": 1, "bbox": box, "score": 0.1},
        ]
        return gt, dets

    def test_keeps_top_max_dets_per_image_ties_in_file_order(self):
        gt, dets = self._gt_and_dets()
        res = LVISResults(gt, dets, max_dets=2)
        kept = sorted((a["image_id"], a["category_id"], a["score"]) for a in res.dataset["annotations"])
        # Image 1: 0.9, then the first of the two 0.5s (category 1). Image 2 is under the cap.
        assert kept == [(1, 1, 0.5), (1, 2, 0.9), (2, 1, 0.1)]
        direct = gt.load_res(dets).cap_detections_per_image(2)
        assert len(direct.dataset["annotations"]) == 3

    def test_negative_max_dets_keeps_everything(self):
        gt, dets = self._gt_and_dets()
        assert len(LVISResults(gt, dets, max_dets=-1).dataset["annotations"]) == 5
        assert len(gt.load_res(dets).cap_detections_per_image(None).dataset["annotations"]) == 5

    def test_none_and_integral_float_max_dets(self):
        """1.1 ignored ``max_dets``, so ``None`` and ``300.0`` worked; the cap
        made both raise. ``None`` keeps everything, like ``-1``; an integral
        float is that integer; a fractional one is an error."""
        import numpy as np

        gt, dets = self._gt_and_dets()

        def kept(max_dets):
            return len(LVISResults(gt, dets, max_dets=max_dets).dataset["annotations"])

        assert kept(None) == 5
        assert kept(2.0) == kept(np.float64(2.0)) == kept(np.int64(2)) == kept(2) == 3
        assert kept(-1.0) == 5
        with pytest.raises(ValueError, match="max_dets"):
            LVISResults(gt, dets, max_dets=2.5)


def test_zero_area_annotations_match_lvis_api():
    """lvis-api's ``LVISEval._prepare()`` fetches annotations through
    ``LVIS.get_ann_ids()``, whose default ``area_rng = [0, inf]`` uses strict
    inequalities (``0 < area < inf``) and silently drops zero-area GTs and DTs.

    Exercises all three consequences:
      1. Zero-area DTs on positive and negative categories do not count as FP.
      2. A zero-area GT alongside a positive-area GT is dropped.
      3. An image whose only GT for category ``c`` has zero area drops ``c``
         from ``img_pl``, so a positive-area DT for ``c`` (not in
         ``neg_category_ids``) is dropped too.
    """
    images = [
        {
            "id": 1,
            "file_name": "img1.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [2],
            "not_exhaustive_category_ids": [],
        },
        {
            "id": 2,
            "file_name": "img2.jpg",
            "width": 100,
            "height": 100,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
        },
    ]
    categories = [{"id": 1, "name": "cat1", "frequency": "f"}, {"id": 2, "name": "cat2", "frequency": "c"}]
    annotations = [
        # img 1: one valid GT + one zero-area GT for cat 1.
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 40, 40), "area": 1600.0, "ignore": 0},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": bbox(60, 60, 0, 20), "area": 0.0, "ignore": 0},
        # img 2: sole GT for cat 2 has zero area, so cat 2 drops out of img_pl.
        {"id": 3, "image_id": 2, "category_id": 2, "bbox": bbox(20, 20, 20, 0), "area": 0.0, "ignore": 0},
        # img 2: also has a valid GT for cat 1 so cat 1 stays active.
        {"id": 4, "image_id": 2, "category_id": 1, "bbox": bbox(5, 5, 30, 30), "area": 900.0, "ignore": 0},
    ]
    dts = [
        # High-scoring zero-area DT on cat 1 (positive) — must be dropped, not FP.
        {"image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 0, 20), "score": 0.99},
        # High-scoring zero-area DT on cat 2 (neg_category_id) — must be dropped, not FP.
        {"image_id": 1, "category_id": 2, "bbox": bbox(20, 20, 20, 0), "score": 0.98},
        # Valid TPs for cat 1 on both images.
        {"image_id": 1, "category_id": 1, "bbox": bbox(10, 10, 40, 40), "score": 0.90},
        {"image_id": 2, "category_id": 1, "bbox": bbox(5, 5, 30, 30), "score": 0.85},
        # Positive-area DT on img 2 cat 2 (sole GT was zero-area, not in neg_category_ids).
        {"image_id": 2, "category_id": 2, "bbox": bbox(20, 20, 20, 20), "score": 0.95},
    ]
    with written_json(make_lvis_gt(images, annotations, categories)) as (gt_path,):
        ref = run_lvis_ref(gt_path, [dict(d) for d in dts])
        got = run_hotcoco(gt_path, [dict(d) for d in dts])
    assert_matches_lvis_api("zero_area", ref, got)
