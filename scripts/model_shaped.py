"""Detections shaped like a model's, built once from val2017 and cached in `data/`.

`bench.py`'s synthetic detections are random boxes, one per ground truth, and every
mask is a rectangle. That hides the cost of what a model really emits: ragged masks,
100 detections an image, most of them low-scoring near-duplicates. These files are
jittered copies of the ground truth, real mask shapes included, plus false positives.

`ensure()` returns the cached files and builds them the first time (about 90 s).
Deterministic: seed 0.
"""

import json

import numpy as np
import pycocotools.mask as mu
from helpers import DATA_DIR, VAL2017

CACHE = DATA_DIR / "bench_model"

# Row name -> (iou type, ground truth, detections). The `lvis-` rows are val2017 with its
# categories split to 1,203 and federated lists: LVIS's shape, not the real LVIS v1.
# `segm-44k` is the parity results with every mask as an RLE.
ROWS = {
    "bbox": ("bbox", VAL2017["bbox"]["gt"], CACHE / "bbox_model.json"),
    "segm": ("segm", VAL2017["segm"]["gt"], CACHE / "segm_model.json"),
    "keypoints": ("keypoints", VAL2017["keypoints"]["gt"], CACHE / "kpt_model.json"),
    "segm-44k": ("segm", VAL2017["segm"]["gt"], CACHE / "segm_results.json"),
    "lvis-bbox": ("bbox", CACHE / "lvis_gt.json", CACHE / "lvis_bbox.json"),
    "lvis-segm": ("segm", CACHE / "lvis_gt.json", CACHE / "lvis_segm.json"),
}


def ensure():
    """`ROWS`, with every file it names on disk."""
    if not all(p.exists() for _, gt, dt in ROWS.values() for p in (gt, dt)):
        print(f"Building model-shaped detections in {CACHE} (once, about 90 s)...", flush=True)
        generate(CACHE)
    return ROWS


def generate(d):
    """Write every file into the directory `d`."""
    d.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(0)

    def dump(o, p):
        # Renamed into place, so an interrupted run leaves no half-written file.
        tmp = d / f"{p}.tmp"
        tmp.write_text(json.dumps(o))
        tmp.replace(d / p)

    inst = json.loads(VAL2017["bbox"]["gt"].read_text())
    size = {i["id"]: (i["height"], i["width"]) for i in inst["images"]}

    def rle(m):
        r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
        return {"size": [int(x) for x in r["size"]], "counts": r["counts"].decode()}

    # The repo's parity results, masks as RLE the way models emit them.
    seg = json.loads(VAL2017["segm"]["dt"].read_text())
    for a in seg:
        h, w = size[a["image_id"]]
        if isinstance(a["segmentation"], list):
            r = mu.merge(mu.frPyObjects(a["segmentation"], h, w))
            a["segmentation"] = {"size": [h, w], "counts": r["counts"].decode()}
    dump(seg, "segm_results.json")

    cats = [c["id"] for c in inst["categories"]]
    by = {}
    for a in inst["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    boxes, segs = [], []
    for im in inst["images"]:
        h, w = im["height"], im["width"]
        anns = by.get(im["id"], [])
        masks = []
        for a in anns:
            s = a["segmentation"]
            r = mu.merge(mu.frPyObjects(s, h, w)) if isinstance(s, list) else mu.frPyObjects(s, h, w)
            masks.append(mu.decode(r))
        for k in range(100):
            # The first pass over the GT is the confident one; later passes are duplicates and noise.
            if anns:
                j = k % len(anns)
                a, m, first = anns[j], masks[j], k < len(anns)
                spread = 0.06 if first else 0.5
                bw, bh = a["bbox"][2:]
                dx, dy = round(rng.normal(0, spread) * bw), round(rng.normal(0, spread) * bh)
                cat = a["category_id"] if rng.random() < (0.9 if first else 0.5) else int(rng.choice(cats))
                score = float(rng.beta(5, 2) if first else rng.beta(1, 12))
                m2 = np.zeros_like(m)
                if abs(dy) < h and abs(dx) < w:
                    m2[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)] = m[
                        max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)
                    ]
            else:
                cat, score = int(rng.choice(cats)), float(rng.beta(1, 12))
                m2 = np.zeros((h, w), np.uint8)
                x, y = int(rng.integers(0, w - 8)), int(rng.integers(0, h - 8))
                m2[y : y + int(rng.integers(8, h)), x : x + int(rng.integers(8, w))] = 1
            r = rle(m2)
            b = [float(v) for v in mu.toBbox(r)]
            b = [round(v + float(rng.normal(0, 0.3)), 2) if n < 2 else round(v, 2) for n, v in enumerate(b)]
            base = {"image_id": im["id"], "category_id": cat, "bbox": b, "score": round(score, 6)}
            boxes.append(base)
            segs.append({**base, "segmentation": r})
    dump(boxes, "bbox_model.json")
    dump(segs, "segm_model.json")

    kg = json.loads(VAL2017["keypoints"]["gt"].read_text())
    kby = {}
    for a in kg["annotations"]:
        if a["num_keypoints"]:
            kby.setdefault(a["image_id"], []).append(a)
    out = []
    for im in kg["images"]:
        anns = kby.get(im["id"], [])
        for k in range(20):
            if anns:
                a, first = anns[k % len(anns)], k < len(anns)
                p = np.array(a["keypoints"], float).reshape(17, 3)
                p[:, :2] += rng.normal(0, (0.04 if first else 0.25) * max(a["bbox"][2:]), (17, 2))
                p[:, 2] = rng.random(17)
                b, score = a["bbox"], rng.beta(5, 2) if first else rng.beta(1, 12)
            else:
                b, score = [10.0, 10.0, 100.0, 100.0], rng.beta(1, 12)
                p = np.column_stack([rng.uniform(10, 110, (17, 2)), rng.random(17)])
            out.append(
                {
                    "image_id": im["id"],
                    "category_id": 1,
                    "bbox": b,
                    "score": round(float(score), 6),
                    "keypoints": [round(float(v), 3) for v in p.ravel()],
                }
            )
    dump(out, "kpt_model.json")

    # LVIS shape: 1,203 categories and federated lists. Categories are val2017's split 15 ways,
    # so the numbers describe cost on that shape, not the real LVIS v1 val set.
    n_cats = 1203
    sub = {c: i for i, c in enumerate(cats)}

    def lvis_cat(cat, image):
        return (sub[cat] * 15 + image % 15) % n_cats + 1

    g = json.loads(VAL2017["bbox"]["gt"].read_text())
    g["categories"] = [
        {
            "id": i + 1,
            "name": str(i + 1),
            "synset": str(i),
            "frequency": "rcf"[i % 3],
            "image_count": 1,
            "instance_count": 1,
        }
        for i in range(n_cats)
    ]
    pos = {}
    for a in g["annotations"]:
        a["category_id"] = lvis_cat(a["category_id"], a["image_id"])
        a["iscrowd"] = 0
        pos.setdefault(a["image_id"], set()).add(a["category_id"])
        if isinstance(a["segmentation"], dict):
            x, y, bw, bh = a["bbox"]
            a["segmentation"] = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
    for im in g["images"]:
        ps = pos.get(im["id"], set())
        im["neg_category_ids"] = [int(c) for c in rng.choice(n_cats, 8, replace=False) + 1 if int(c) not in ps]
        im["not_exhaustive_category_ids"] = sorted(ps)[:1] if im["id"] % 4 == 0 else []
    dump(g, "lvis_gt.json")
    for src, name in ((boxes, "lvis_bbox.json"), (segs, "lvis_segm.json")):
        dump([{**a, "category_id": lvis_cat(a["category_id"], a["image_id"])} for a in src], name)


if __name__ == "__main__":
    ensure()
