"""Prove a speed change left every result alone, bit for bit.

Parity scripts compare 12 rounded metrics with a reference. This compares hotcoco
with itself, before and after a change, on everything an evaluation produces: the
precision, recall, and score arrays, the summary, and the native API's report. It
runs on the model-shaped rows (`model_shaped.py`), both APIs, at 1 thread and at 8.

    uv run python scripts/same_results.py dump before.npz     # on the old build
    uv run python scripts/same_results.py dump after.npz      # on the new one
    uv run python scripts/same_results.py compare before.npz after.npz

`compare` exits 1 and names each array that differs, is missing, or is new.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from helpers import suppress_output

THREADS = ("1", "8")


def _arrays(row):
    """Every result array of one row, by name."""
    import hotcoco
    import model_shaped
    from hotcoco.detection import DetectionEval

    iou_type, gt_path, dt_path = model_shaped.ROWS[row]
    lvis = row.startswith("lvis-")
    out = {}
    if lvis:
        from hotcoco import LVIS, LVISEval, LVISResults

        gt = LVIS(str(gt_path))
        ev = LVISEval(gt, LVISResults(gt, str(dt_path), max_dets=300), iou_type)
        ev.run()
        out["summary"] = np.array(list(ev.get_results().values()), dtype=np.float64)
    else:
        from hotcoco import COCO, COCOeval

        gt = COCO(str(gt_path))
        ev = COCOeval(gt, gt.loadRes(str(dt_path)), iou_type)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        out["summary"] = np.array(ev.stats)
    for key in ("precision", "recall", "scores"):
        out[key] = np.asarray(ev.eval[key])

    native = DetectionEval(
        {"bbox": "box", "segm": "mask", "keypoints": "keypoints"}[iou_type], protocol="lvis" if lvis else "coco"
    )
    native.update(hotcoco.Dataset.load(str(gt_path)), hotcoco.Predictions.load(str(dt_path)))
    report = native.compute().to_dict()
    # The one field meant to change between builds.
    report.pop("hotcoco_version", None)
    # JSON writes each float's shortest exact form, so equal bytes are equal values.
    out["report"] = np.frombuffer(json.dumps(report, sort_keys=True, default=np.ndarray.tolist).encode(), np.uint8)
    return out


def dump(path):
    """Write one `.npz` of every row's arrays, each row in its own process."""
    import model_shaped

    merged = {}
    with tempfile.TemporaryDirectory() as tmp:
        for row in model_shaped.ensure():
            for threads in THREADS:
                part = os.path.join(tmp, "part.npz")
                env = {**os.environ, "RAYON_NUM_THREADS": threads}
                subprocess.run([sys.executable, __file__, "_row", row, part], env=env, check=True)
                with np.load(part) as z:
                    merged |= {f"{row}/{threads}/{k}": z[k] for k in z.files}
                print(f"  {row}, {threads} thread(s)", flush=True)
    np.savez_compressed(path, **merged)
    print(f"{len(merged)} arrays written to {path}")


def compare(a, b):
    """The names of the arrays that are not the same bytes in both dumps."""
    with np.load(a) as x, np.load(b) as y:
        bad = sorted(set(x.files) ^ set(y.files))
        for name in sorted(set(x.files) & set(y.files)):
            p, q = x[name], y[name]
            if p.dtype != q.dtype or p.shape != q.shape or p.tobytes() != q.tobytes():
                bad.append(name)
        total = len(x.files)
    if total == 0:
        raise SystemExit("the first dump holds no arrays")
    for name in bad:
        print(f"DIFFERS  {name}")
    print(json.dumps({"arrays": total, "different": len(bad)}))
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dump").add_argument("path")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    r = sub.add_parser("_row")
    r.add_argument("row")
    r.add_argument("path")
    args = p.parse_args()
    if args.cmd == "dump":
        dump(args.path)
    elif args.cmd == "_row":
        with suppress_output(stderr=False):
            arrays = _arrays(args.row)
        np.savez(args.path, **arrays)
    else:
        sys.exit(1 if compare(args.a, args.b) else 0)


if __name__ == "__main__":
    main()
