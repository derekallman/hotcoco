# Benchmarks

## Feature comparison

Five libraries evaluate COCO-format detections from Python; three of them are
Rust engines. Versions: pycocotools 2.0.11, faster-coco-eval 1.8.0,
ultrafast-pycocotools 0.1.14, vernier 0.6.0, hotcoco `main` (1.5 development). The
arm64 segm entries were measured again on 2026-12-20, with ultrafast-pycocotools 0.1.20
and vernier 0.6.2.

| Feature | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|---------|-------------|------------------|-----------------------|---------|---------|
| **Installation** | Prebuilt wheels | Prebuilt wheels | Prebuilt wheels | Prebuilt wheels | Prebuilt wheels — `pip install` just works |
| **Metric parity** | Reference | Exact | `precision`/`recall`/`scores` bit-identical on x86-64; segm precision bit-identical on arm64 in 0.1.20 (see [Segmentation](#segmentation)) | Bit-identical in `parity_mode="strict"` on x86-64; segm differs on arm64 | `precision`/`recall`/`scores` bit-identical on x86-64 and arm64; summary metrics bit-identical (measured on arm64) |
| **LVIS evaluation** | No | Yes — via `lvis_style=True` flag | Yes — via `lvis_style=True` flag | Yes — federated AP | Yes — 13 metrics, `LVISeval` class, `init_as_lvis()` |
| **Open Images, oriented boxes** | No | No | No | No | Yes — Challenge protocol with group-of; OBB IoU |
| **Panoptic, semantic** | No | No | No | Yes — PQ, mIoU | PQ/SQ/RQ matching panopticapi ([parity](#panoptic)), from PNG files or from masks with no PNG files; mIoU/fwIoU/mAcc/aAcc matching mmsegmentation ([parity](#semantic)), from arrays or PNG label maps |
| **Tracking** | No | No | No | No | HOTA, CLEAR, Identity, and TrackMAP on MOTChallenge boxes, MOTS pixel masks, and TAO/BURST federated video tracking, matching TrackEval ([parity](#tracking)) |
| **TIDE error analysis** | No | No | No | Yes | Yes — 6 error types, ΔAP per type |
| **Confusion matrix** | No | No | Yes | Yes | Yes — cross-category, configurable threshold |
| **Calibration** | No | No | No | Yes — ECE/MCE | Yes — ECE/MCE, reliability curve |
| **F-scores** | No | No | No | No | Yes — F-beta at any β |
| **Per-class AP** | Manual only | Yes — via `extended_metrics` | Yes — `per_category_stats()` | Yes — `per_class` table | Built-in via `get_results(per_class=True)` |
| **Model comparison** | No | No | No | No | Yes — bootstrap CIs per metric |
| **Dataset operations** | No | No | No | No | Yes — filter, merge, split, sample, stats |
| **Format conversion** | No | No | No | No | Yes — COCO ↔ YOLO, VOC, CVAT, DOTA, Open Images CSV |
| **Dataset browser** | No | No | No | No | Yes — `coco explore` |
| **PyTorch integration** | Via torchvision | Yes — TorchVision compatible | `init_as_pycocotools()` shim | DLPack tensors; `patch_pycocotools()` | Yes — `CocoDetection`, `CocoEvaluator` |
| **Rust API** | No | No | No | Yes — crate on crates.io | Yes — native crate on crates.io |
| **CLI** | No | No | No | Yes — `vernier` binary | Yes — `coco` (Python) + `coco-eval` (Rust) |
| **Results export** | No | No | `stats_as_dict` | JSON via CLI | Yes — JSON with params + metrics + per-class |
| **Memory at scale** | Exceeds physical RAM on O365 | Exceeds physical RAM on O365 | Completes (their measurement) | Completes (their measurement) | Completes within physical RAM ([details](#objects365-scale-benchmark)) |
| **Python versions** | 3.9+ | 3.10+ | 3.8+ | 3.10+ | 3.10+ |
| **License** | BSD | Apache 2.0 | BSD-2 | MIT or Apache 2.0 | MIT |

## Speed benchmarks

**Hardware:** Apple M1 MacBook Air — 8 cores (4 performance + 4 efficiency), 8 GB RAM
**Dataset:** COCO val2017 — 5,000 images
**Detections:** 36,781 synthetic — see [Methodology](#methodology)
**Timing:** Wall clock time — per-cell median of 3 runs, each in a fresh process, at
both 1× and 10×, captured back to back in one session (2026-12-20). Absolute times
drift between captures on this machine, so compare them only within a table; the
speedup ratios are not affected. Peak memory is each process's own resident set.
**Versions:** pycocotools 2.0.11, faster-coco-eval 1.8.0, ultrafast-pycocotools 0.1.20,
vernier 0.6.2, hotcoco `main` (after 1.6.2). Every library that takes a thread
count gets all eight cores, except where a table says one thread.

### Results (1x detections)

<figure markdown>
![Grouped bar chart of evaluation wall clock for bbox, segm and keypoints across the five libraries](assets/benchmark-speed.png#only-light)
![Grouped bar chart of evaluation wall clock for bbox, segm and keypoints across the five libraries](assets/benchmark-speed-dark.png#only-dark)
<figcaption>The axis is linear, not logarithmic — hotcoco's bar really is that small next
to pycocotools'. Chart drawn with <code>hotcoco.plot</code>.</figcaption>
</figure>

| Eval Type | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|-----------|-------------|------------------|-----------------------|---------|---------|
| bbox      | 4.85s | 0.89s (5.5×) | **0.03s (173.4×)** | 0.03s (159.5×) | 0.03s (160.2×) |
| segm      | 5.66s | 2.48s (2.3×) | 0.04s (133.5×) | 0.06s (95.1×) | **0.04s (154.2×)** |
| keypoints | 2.26s | 0.92s (2.5×) | **0.03s (69.4×)** | 0.03s (66.3×) | 0.03s (65.3×) |

Speedups in parentheses are vs pycocotools.

Peak resident memory, same runs (MB):

| Eval Type | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|-----------|-------------|------------------|-----------------------|---------|---------|
| bbox      | 751 | 633 | 102 | 152 | 122 |
| segm      | 764 | 717 | 122 | 182 | 131 |
| keypoints | 325 | 318 | 111 | 155 | 102 |

The three Rust engines are 65–173× ahead of pycocotools and close to each other.
hotcoco is fastest on segm, and ultrafast-pycocotools on bbox and keypoints. On memory,
hotcoco sits below vernier on every row, and within about 1.2× of
ultrafast-pycocotools, which parses detections straight into columnar arrays while
hotcoco materializes one annotation record per detection.

### Results (10x detections)

Scaling detections by 10x (~368,000) to test behavior under higher load:

| Eval Type | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|-----------|-------------|------------------|-----------------------|---------|---------|
| bbox      | 21.58s | 3.21s (6.7×) | **0.06s (374.4×)** | 0.09s (236.3×) | 0.10s (216.4×) |
| segm      | 23.31s | 7.07s (3.3×) | **0.12s (192.6×)** | 0.21s (110.1×) | 0.15s (157.1×) |
| keypoints | 9.25s | 5.91s (1.6×) | **0.12s (79.3×)** | 0.22s (42.2×) | 0.23s (40.5×) |

Peak resident memory, same runs (MB):

| Eval Type | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|-----------|-------------|------------------|-----------------------|---------|---------|
| bbox      | 1790 | 1131 | 196 | 290 | 247 |
| segm      | 1735 | 1517 | 377 | 554 | 356 |
| keypoints | 1637 | 1655 | 469 | 660 | 346 |

ultrafast-pycocotools is fastest on every row at this scale, by 1.2× over hotcoco on
segm, 1.7× on bbox, and 2× on keypoints.

The results file is read a few megabytes at a time, so the peak is set by the
evaluation, not the load: hotcoco holds a record of about 210 bytes per detection,
plus a row of the numbers the matcher reads (48 bytes on bbox, 16 on segm and
keypoints, which read no box), and the evaluator shares the datasets rather than
copying them. The peak is below vernier's on every row, below ultrafast-pycocotools'
on segm and keypoints, and 1.3× ultrafast-pycocotools' on bbox.

### Results (detections shaped like a model's)

The preceding detections are random boxes, about one per ground truth, and every
mask is a rectangle. A model emits something else: around 100 detections an image,
most of them low-scoring near-duplicates, with ragged masks. These rows are jittered
copies of the val2017 ground truth with their real mask shapes, plus false positives:
500,000 boxes, 500,000 masks, and 100,000 keypoint sets. The last row is the 44k
segm parity results. Milliseconds, then peak MB:

| Row, 1 thread | ultrafast-pycocotools | vernier | hotcoco |
|---------------|-----------------------|---------|---------|
| bbox          | **191 ms**, 190 MB | 334 ms, 243 MB | 316 ms, 272 MB |
| segm          | **716 ms**, 451 MB | 1307 ms, 643 MB | 882 ms, 453 MB |
| keypoints     | **127 ms**, 147 MB | 191 ms, 203 MB | 155 ms, 147 MB |
| segm, 44k     | 299 ms, 157 MB | **293 ms**, 171 MB | 328 ms, 133 MB |

| Row, 8 threads | ultrafast-pycocotools | vernier | hotcoco |
|----------------|-----------------------|---------|---------|
| bbox           | **68 ms**, 209 MB | 102 ms, 289 MB | 108 ms, 287 MB |
| segm           | **206 ms**, 480 MB | 334 ms, 698 MB | 237 ms, 468 MB |
| keypoints      | **51 ms**, 150 MB | 58 ms, 218 MB | 55 ms, 150 MB |
| segm, 44k      | 86 ms, 161 MB | **74 ms**, 189 MB | 84 ms, 142 MB |

ultrafast-pycocotools leads six of the eight timings and vernier the other two.
hotcoco is behind most on bbox, at about 1.6× ultrafast-pycocotools' time, and uses
the least memory on the 44k row. The hotcoco column is the pycocotools-compatible
API; `hotcoco.Dataset` and `hotcoco.Predictions` take the same time on bbox and
keypoints and up to 1.3× as long on segm, with 4–22% more memory. Reproduce with `just bench-model`.

### Results (boxes passed as arrays)

The preceding tables read JSON files. A training loop holds its predictions in
memory instead, and hands them over as arrays. This table times that: the
shape RF-DETR's `OnePassCocoMeanAveragePrecision` gives its backend at
`compute()`, with val2017's boxes as ground truth, 300 detections per image
(1.5M), `maxDets` of 1, 10, and 500, and TorchMetrics' float32 threshold
grids. hotcoco and vernier are called the way RF-DETR 1.12's adapter calls
them, and pycocotools the way TorchMetrics does. Load is turning the arrays
into the library's dataset; no file is read.

| Phase | pycocotools | vernier | hotcoco |
|-------|-------------|---------|---------|
| load  | 3.78s | 0.02s (238.8×) | 0.06s (65.9×) |
| eval  | 45.24s | 0.12s (376.8×) | 0.07s (688.7×) |
| total | 49.02s | 0.14s (360.7×) | 0.12s (398.2×) |
| peak memory (MB) | 2050 | 431 | 377 |

hotcoco and vernier are level here: the 13 ms between their totals is within
what repeated runs vary by. vernier defers part of its conversion to the
evaluation, so compare the totals, not one phase. Reproduce with
`uv run python scripts/bench.py --workload arrays`.

`StreamingEval` holds less still. On Objects365 val with 1M synthetic detections,
matching each batch as it arrives and keeping only the lean per-pair records
peaks at 270 MB above the loaded ground truth, against 739 MB for collecting
every prediction and evaluating at the end. The numbers are identical either
way, whatever the batch size.

### Where the time goes

The preceding end-to-end numbers blend two very different phases: **load** (JSON
parsing and index building — `COCO()` + `loadRes`) and **eval** (`evaluate` +
`accumulate` + `summarize`). Splitting them shows where each library spends its
time (same protocol, same synthetic detections as the 1× table):

| Eval type | Phase | pycocotools | faster-coco-eval | ultrafast-pycocotools | vernier | hotcoco |
|-----------|-------|-------------|------------------|-----------------------|---------|---------|
| bbox      | load  | 0.30s | 0.30s (1.0×) | 0.01s (20.3×) | **0.00s (94.2×)** | 0.02s (14.4×) |
|           | eval  | 4.56s | 0.58s (7.9×) | 0.01s (354.9×) | 0.03s (164.3×) | **0.01s (523.0×)** |
| segm      | load  | 0.33s | 0.33s (1.0×) | 0.02s (19.0×) | **0.00s (70.0×)** | 0.02s (13.4×) |
|           | eval  | 5.35s | 2.16s (2.5×) | 0.03s (213.1×) | 0.05s (99.1×) | **0.01s (469.4×)** |
| keypoints | load  | 0.50s | 0.48s (1.0×) | 0.02s (30.7×) | **0.01s (97.7×)** | 0.03s (17.3×) |
|           | eval  | 1.78s | 0.44s (4.0×) | 0.02s (102.7×) | 0.03s (62.3×) | **0.01s (242.6×)** |
| bbox, bbox-only GT | load | 0.16s | 0.15s (1.0×) | 0.01s (14.1×) | **0.00s (104.4×)** | 0.01s (11.6×) |
|           | eval  | 4.37s | 0.51s (8.5×) | 0.01s (353.4×) | 0.02s (273.7×) | **0.01s (509.4×)** |

This table is a single run per cell. vernier takes the files as bytes and parses
them during the evaluation, so its load column is only the file read: compare its
two phases together. hotcoco's evaluation phase is 243–523× faster than
pycocotools'; the end-to-end headline is lower because loading, where hotcoco is
12–17× faster, is a large share of its total. ultrafast-pycocotools loads faster
than hotcoco on every row.

The *bbox-only GT* row strips the polygon segmentation the official instances
files carry on every annotation — about two-thirds of the file bytes, which bbox
evaluation never reads. It represents datasets that never had masks (custom bbox
datasets, YOLO conversions, Objects365), where the load column is the one you'll
actually see.

### Objects365 scale benchmark

**Hardware:** Windows 11, AMD Ryzen 5 5600X — 6 cores / 12 threads, 16 GB RAM + swap
**Dataset:** Objects365 val — 80,000 images, 1.2M annotations, 365 categories
**Detections:** ~1.2M synthetic bbox (capped at 100/image, seed=42)
**Timing:** Wall clock time, single run
**Versions:** pycocotools 2.0.11, faster-coco-eval 1.7.2, hotcoco 0.3.0 — this run
predates the 1.0 loading work, so the hotcoco figure is conservative

| Library | Time | Peak RAM | Committed | Speedup |
|---------|------|----------|-----------|---------|
| pycocotools | 721.18s | 14.34 GB | 23.71 GB | baseline |
| faster-coco-eval | 250.90s | 14.57 GB | 29.96 GB | 2.9x |
| **hotcoco** | **18.32s** | **7.47 GB** | **8.11 GB** | **39.4x** |

Peak RAM is the peak working set (physical memory). Committed includes swap — both pycocotools and faster-coco-eval exceeded physical RAM and relied heavily on the pagefile, which significantly inflated their wall clock times. hotcoco completed within physical memory with minimal swap.

## Metric parity

**Reference:** pycocotools 2.0.11, numpy 2.4.3.
**Ground truth:** COCO val2017 — 5,000 images.
**Detections:** the published `instances_val2017_fake*_results.json` files from
[ppwwyyxx/cocoapi](https://github.com/ppwwyyxx/cocoapi), the same inputs pycocotools uses in its own
tests.

**The `precision`, `recall`, and `scores` arrays are bit-identical to pycocotools'**
on all three evaluation types — every cell, checked with an integer compare of the
raw `f64` bits. The summary metrics below are bit-identical too: they are means over
those identical arrays, and hotcoco sums them in the order numpy's `mean` does —
pairwise, over the same flattened elements. The diffs in the following tables are
raw measured differences, not rounded.

### Bounding box

| Metric | pycocotools | hotcoco | Diff |
|--------|-------------|---------|------|
| AP     | 0.57793065 | 0.57793065 | 0.00e+00 |
| AP50   | 0.86052720 | 0.86052720 | 0.00e+00 |
| AP75   | 0.60003745 | 0.60003745 | 0.00e+00 |
| APs    | 0.32723763 | 0.32723763 | 0.00e+00 |
| APm    | 0.70684507 | 0.70684507 | 0.00e+00 |
| APl    | 0.91751661 | 0.91751661 | 0.00e+00 |
| AR1    | 0.42708926 | 0.42708926 | 0.00e+00 |
| AR10   | 0.68690535 | 0.68690535 | 0.00e+00 |
| AR100  | 0.70127765 | 0.70127765 | 0.00e+00 |
| ARs    | 0.43712612 | 0.43712612 | 0.00e+00 |
| ARm    | 0.80637778 | 0.80637778 | 0.00e+00 |
| ARl    | 0.95956720 | 0.95956720 | 0.00e+00 |

The threshold grids are constructed to match `numpy.linspace` bit-for-bit, which
removed the last systematic source of divergence here.

### Segmentation

| Metric | pycocotools | hotcoco | Diff |
|--------|-------------|---------|------|
| AP     | 0.65763117 | 0.65763117 | 0.00e+00 |
| AP50   | 0.92315461 | 0.92315461 | 0.00e+00 |
| AP75   | 0.70141134 | 0.70141134 | 0.00e+00 |
| APs    | 0.46056290 | 0.46056290 | 0.00e+00 |
| APm    | 0.77182113 | 0.77182113 | 0.00e+00 |
| APl    | 0.93431919 | 0.93431919 | 0.00e+00 |
| AR1    | 0.45457448 | 0.45457448 | 0.00e+00 |
| AR10   | 0.74556101 | 0.74556101 | 0.00e+00 |
| AR100  | 0.76167772 | 0.76167772 | 0.00e+00 |
| ARs    | 0.54570783 | 0.54570783 | 0.00e+00 |
| ARm    | 0.85891625 | 0.85891625 | 0.00e+00 |
| ARl    | 0.98103170 | 0.98103170 | 0.00e+00 |

Exact. The residual segmentation once carried (AP ~1e-5) came from polygon
rasterization, where the reference's C compiler contracts `s*t+ys` into a single
fused multiply-add on arm64 but not on x86-64, whose PyPI wheels target a baseline
without the instruction. hotcoco mirrors that choice per architecture, so the
comparison is exact on either kind of machine. Masks can differ by a boundary pixel
between the two architectures — as pycocotools' own do. On Apple Silicon,
ultrafast-pycocotools 0.1.20 also matches the arm64 pycocotools wheel in every cell of
the segm precision tensor on these detections, where 0.1.11 differed in 283. vernier
0.6.2 still differs there, by 1e-5 in AP (both measured 2026-12-20). On x86-64, all
three agreed when last compared (2026-09-25).

### Keypoints

| Metric | pycocotools | hotcoco | Diff |
|--------|-------------|---------|------|
| AP     | 0.41255451 | 0.41255451 | 0.00e+00 |
| AP50   | 0.60631206 | 0.60631206 | 0.00e+00 |
| AP75   | 0.42916428 | 0.42916428 | 0.00e+00 |
| APm    | 0.40337197 | 0.40337197 | 0.00e+00 |
| APl    | 0.88304294 | 0.88304294 | 0.00e+00 |
| AR     | 0.76642003 | 0.76642003 | 0.00e+00 |
| AR50   | 0.97481108 | 0.97481108 | 0.00e+00 |
| AR75   | 0.80636020 | 0.80636020 | 0.00e+00 |
| ARm    | 0.62190658 | 0.62190658 | 0.00e+00 |
| ARl    | 0.96335935 | 0.96335935 | 0.00e+00 |

Keypoint metrics are exact. Keypoint evaluation reports 10 metrics — see
[Keypoint evaluation](guide/evaluation.md#keypoint-evaluation).

### TIDE

**Reference:** [tidecv](https://github.com/dbolya/tide), on COCO val2017 at `pos_thr=0.5`.
On the 4,589 images without a crowd region, every ΔAP agrees within ±0.005 and
every error count matches. On all 5,000 images, `Loc` reads about 0.01 lower here
and `Miss` about 0.007 higher; the other types still agree within ±0.005:

| Error | hotcoco ΔAP | tidecv ΔAP | hotcoco count | tidecv count | hotcoco ΔAP, crowd-free | tidecv ΔAP, crowd-free |
|---|---|---|---|---|---|---|
| Cls | 0.0000 | 0.0000 | 13 | 13 | 0.0000 | 0.0000 |
| Loc | 0.1036 | 0.1135 | 3,121 | 3,738 | 0.0972 | 0.0974 |
| Both | 0.0007 | 0.0001 | 726 | 766 | 0.0006 | 0.0001 |
| Dupe | 0.0001 | 0.0000 | 27 | 37 | 0.0001 | 0.0000 |
| Bkg | 0.0109 | 0.0105 | 6,039 | 6,414 | 0.0109 | 0.0104 |
| Miss | 0.0148 | 0.0075 | 1,102 | 529 | 0.0065 | 0.0059 |

The ranking — which error type is costing you the most AP — is the same, and that is
what the metric is for. The difference comes from crowd handling: hotcoco builds TIDE
on the same COCO-convention matching as its AP (so `tide_errors()` and `ev.stats`
always agree about which detections exist), while tidecv removes crowd regions from
matching entirely — its false-positive counts run higher and its `Miss` runs lower as
a result. `scripts/parity_tide.py` runs both comparisons.

### Open Images

**Reference:** the [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection) —
the implementation the official protocol page points to.

Open Images evaluation is compared over 72 cases covering group-of absorption, IoA
containment at and around the 0.5 boundary, undetected group-of boxes, overlapping
group-of boxes, ground truth expanded up a class tree, and randomized multi-class scenes. Both mAP and per-class AP are
compared, and **every case agrees to within one ulp** (worst difference 1.11e-16). It
runs in CI on every commit.

The classes a box expands to are compared with the API's own expansion script,
`oid_hierarchical_labels_expansion.py`, over 12 randomized class trees.

One thing the comparison does **not** cover, and why `provenance` still reports
`"extension"` for Open Images runs: **non-exhaustive image-level labels.** The
challenge ignores detections of a class not verified on an image, and counts
detections of a negatively-labeled class as false positives. hotcoco does not
implement this — it needs per-image label data that COCO-format JSON cannot carry. A
real challenge submission would score differently.

### Panoptic

**Reference:** [panopticapi](https://github.com/cocodataset/panopticapi) at commit
`7bb4655`, numpy 2.4.3.
**Ground truth:** COCO panoptic val2017 — 5,000 images, 133 categories.
**Predictions:** the ground truth perturbed deterministically by
`scripts/download_panoptic.py` — segments dropped, relabeled, eroded, shifted, and
merged, plus spurious segments — so that every matching rule fires and PQ sits
well inside (0, 1).

Below the averages, every per-category TP, FP, and FN count is identical and the
summed IoUs agree to 9.1e-12. The averages:

| Metric | panopticapi | hotcoco | Diff |
|---|---|---|---|
| PQ | 0.624866 | 0.624866 | 2.2e-16 |
| SQ | 0.934635 | 0.934635 | 2.2e-16 |
| RQ | 0.668410 | 0.668410 | 0.0 |
| PQ_th | 0.604005 | 0.604005 | 1.1e-16 |
| SQ_th | 0.931952 | 0.931952 | 1.1e-16 |
| RQ_th | 0.648102 | 0.648102 | 0.0 |
| PQ_st | 0.656354 | 0.656354 | 1.1e-16 |
| SQ_st | 0.938683 | 0.938683 | 4.4e-16 |
| RQ_st | 0.699063 | 0.699063 | 0.0 |

The differences that are not zero are summation order: panopticapi splits the
images across worker processes and adds the per-worker sums, so its own last bits
depend on the core count. The gate is 1e-9.

On the same files, same machine as the tables above, panopticapi's `pq_compute`
takes 16.1 s across its 8 worker processes and hotcoco 6.0 s (medians of 3 fresh
processes, one session); PNG decoding is most of hotcoco's time. The synthetic
version of this comparison — 50 random cases and 5 hand-built ones, counts exact,
plus the PNG-free mask path against the PNG path — runs in CI on every commit.

### Semantic

**References:** [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) `IoUMetric`
at v1.2.2 (`c685fe6`), [torchmetrics](https://github.com/Lightning-AI/torchmetrics)
1.9.0 `multiclass_jaccard_index`, [detectron2](https://github.com/facebookresearch/detectron2)
`SemSegEvaluator` at `1e3e13b`, and the Boundary IoU authors'
[`boundary-iou-api`](https://github.com/bowenc0221/boundary-iou-api) `mask_to_boundary`
at `37d2558`, each run from its pinned source by `scripts/gen_semantic_fixtures.py`
and frozen to `tests/fixtures/semantic_expected.json`.
**Inputs:** 67 synthetic cases — 60 random ones of 2 to 9 classes, 1 to 4 label maps
each, ignored pixels in half of them, `reduce_zero_label` in a fifth, classes present
on one side only; four hand-built corners (a perfect prediction, an all-ignored split,
a class never predicted, a class never in the ground truth); and three maps of 60 × 80
to 90 × 120 built from rectangles, so the boundary band is two or three pixels wide
and most pixels are interior.

Against mmseg, the reference hotcoco follows: every per-class IoU, Acc, and Dice,
`mIoU`, `mAcc`, `aAcc`, and `mDice` within 1e-9 on all 67 cases (the differences are
0 or one `float64` ulp). Against torchmetrics, per-class IoU and `mIoU` within 1e-6 —
it reduces in `float32`, and sits about 1e-8 from mmseg. Against detectron2, `fwIoU`,
`mAcc`, and `aAcc` within 1e-9, and `mIoU` identical on the cases with no
predicted-but-absent class and different on all 30 that have one, which is the
[documented convention choice](guide/semantic.md#verification) being observed.
Against the authors' kernel, every per-class boundary IoU and `mBIoU` within 1e-9;
against detectron2's label-map erosion, `mBIoU` differs on 58 of the 67 cases, which
is the [second documented choice](guide/semantic.md#verification) being observed. The
confusion-matrix metrics are pure functions of the matrix and the band a pure
function of the maps, so this synthetic comparison covers them; there is no
real-dataset run for the family. Both suites run on every commit.

### Tracking

**Reference:** [TrackEval](https://github.com/JonathonLuiten/TrackEval) at commit
`12c8791`, its `MotChallenge2DBox` dataset with the `HOTA`, `CLEAR`, `Identity`, and
`Count` metrics, under numpy 1.23.5 and scipy 1.15.3 — TrackEval does not run on
numpy 1.24 or later. `scripts/gen_tracking_fixtures.py` runs TrackEval's own
`Evaluator` and freezes its output to `tests/fixtures/trackeval_expected.json`;
`just gen-tracking-fixtures` regenerates it, in an environment of its own.
**Inputs:** 32 synthetic cases, 51 sequences in all — distractors under each
benchmark, a distractor that only an optimal assignment removes, IoUs one ulp either
side of a threshold, rows marked "do not evaluate", empty frames, sequences with no
ground truth or no predictions, identity switches across gaps, tied similarities,
zero-area and negative-size boxes, ids up to 2,000,000, and random sequences under
MOT17, MOT20, and no benchmark — plus 16 inputs TrackEval refuses.

Every field TrackEval reports — per localization threshold, per sequence, and
combined — is identical: the 6,110 integers exactly and the 15,770 floats to the bit.
Each of the 16 refused inputs raises `ValueError` here too, except the two hotcoco
accepts by design (a prediction class above 1 without a benchmark, and 6-column
predictions; see [the tracking guide](guide/tracking.md#what-each-benchmark-setting-cleans-up)).
The Rust suite checks the core and the Python suite the same numbers through the
bindings, from arrays and from the folder layout; both run on every commit. There is
no run on real MOTChallenge data yet, so no MOT17 figure is claimed here.

For MOTS pixel masks, `scripts/gen_mots_fixtures.py` runs TrackEval's
`MOTSChallenge` dataset with the same pinned commit and freezes its output to
`tests/fixtures/mots_expected.json` (`just gen-mots-fixtures` regenerates it):
8 synthetic cases covering compressed RLE masks, class-10 ignore regions,
`car`/`pedestrian` filtering, and edge cases, plus 8 inputs TrackEval refuses.
`tests/test_parity_mots.py` checks every field against the frozen fixture.

For TAO and BURST federated video tracking, `scripts/gen_tao_fixtures.py`
freezes 8 synthetic cases (7 TAO box cases plus 1 BURST mask case) and 6 error
cases to `tests/fixtures/tao_expected.json` (`just gen-tao-fixtures`
regenerates it): federated `neg_category_ids` and
`not_exhaustive_category_ids`, frequency buckets (`TrackAPr`/`TrackAPc`/`TrackAPf`),
the per-frame `MAX_DETECTIONS = 300` cap, multi-video merging, and 3D mask IoU.
Because TrackEval's `BURST` dataset class has upstream import and runtime bugs
at the pinned commit, the BURST mask oracle runs TrackEval's metric classes
directly over `pycocotools.mask` IoUs. `tests/test_parity_tao.py` checks both
`update_dataset` and `update_sequence` + `merge()` against the frozen fixture.

For YouTube-VIS video instance segmentation, `scripts/gen_ytvis_fixtures.py`
freezes 5 synthetic cases (3 `segm` mask cases and 2 `bbox` box cases) to
`tests/fixtures/ytvis_expected.json` (`just gen-ytvis-fixtures` regenerates
it): multi-video/multi-class tracking, COCO area ranges (`TrackAPs`/`m`/`l`),
`iscrowd` ignore matching, `TrackAR1`/`TrackAR10`, empty classes and videos,
and score tie-breaking. `tests/test_parity_ytvis.py` checks `update_dataset`
(with and without `gt`) and `update_sequence` + `merge()` against the frozen
fixture.

### Verify it yourself

You do not have to take these numbers on faith, and you should not have to clone
the repo to check them. Install both libraries and run your own ground truth and
detections through each:

```python
import contextlib, io
import numpy as np
from pycocotools.coco import COCO as PyCOCO
from pycocotools.cocoeval import COCOeval as PyCOCOeval
import hotcoco

GT, DT, IOU_TYPE = "instances_val2017.json", "my_detections.json", "bbox"

def run(coco_cls, eval_cls):
    with contextlib.redirect_stdout(io.StringIO()):   # both print a lot
        gt = coco_cls(GT)
        dt = gt.loadRes(DT)
        e = eval_cls(gt, dt, IOU_TYPE)
        e.evaluate(); e.accumulate(); e.summarize()
    return np.asarray(e.stats)

ref = run(PyCOCO, PyCOCOeval)
got = run(hotcoco.COCO, hotcoco.COCOeval)

for i, (a, b) in enumerate(zip(ref, got)):
    print(f"[{i:2}] pycocotools={a:.8f}  hotcoco={b:.8f}  diff={abs(a - b):.2e}")
print("max diff:", np.abs(ref - got).max())
```

On val2017 the project's own parity gate requires exact equality, so any
difference at all is a bug. On your own data, anything above ~1e-12 is worth
[opening an issue](https://github.com/derekallman/hotcoco/issues).

The same shape works for `hotcoco.mask` against `pycocotools.mask`, operation by
operation.

Beyond val2017, a hypothesis-based fuzzer checks ~10,000 generated datasets —
including degenerate zero-area boxes and other edge cases hand-written tests miss —
against pycocotools at a 1e-10 tolerance.

## Methodology

- **Wall clock time** includes file I/O, evaluation, and accumulation. Excludes Python import time.
- **Core count affects the ratio.** hotcoco evaluates in parallel; pycocotools is
  single-threaded. Speedups therefore scale with the cores available, and the numbers
  here come from an 8-core machine — a 4-core laptop sees less, a 32-core server
  more. Run the suite on your own hardware for a figure that describes it.
- **Detections are synthetic** — generated from GT annotations with a fixed seed (`seed=42`), so AP scores are meaningless. The boxes are random and the masks are rectangles; [Detections shaped like a model's](#results-detections-shaped-like-a-models) covers output closer to a real model. Fixed seed means results are identical across runs.
- **Only detections are scaled** for the 10x benchmark — ground truth annotations are unchanged.

## Reproducing the benchmarks

These run from a repo checkout — see [CONTRIBUTING](https://github.com/derekallman/hotcoco/blob/main/CONTRIBUTING.md)
for the build. One command fetches the annotations and generates the synthetic
detection files:

```bash
just download-coco   # ~240 MB — val2017 annotations + parity result files
```

That produces:

```
data/
├── annotations/
│   ├── instances_val2017.json
│   └── person_keypoints_val2017.json
├── bbox_val2017_results.json
├── segm_val2017_results.json
└── kpt_val2017_results.json
```

With that in place:

```bash
just bench                                  # speed benchmark (1x)
uv run python scripts/bench.py --phases     # load/eval phase breakdown
uv run python scripts/bench.py --scale 10   # 10x stress test
just bench-model                            # detections shaped like a model's
just parity                                 # metric parity vs pycocotools
just parity-tide                            # TIDE vs tidecv
just parity-frameworks                      # Detectron2 and MMDetection evaluators, hotcoco vs pycocotools and lvis-api
just download-panoptic                      # 35 MB — panoptic val2017 + perturbed predictions
just parity-panoptic                        # PQ/SQ/RQ vs panopticapi
uv run pytest tests/test_mask_parity.py     # hotcoco.mask vs pycocotools.mask, bit for bit
uv run pytest tests/test_parity_oid.py      # Open Images vs the TF Object Detection API
uv run pytest tests/test_parity_semantic.py # mIoU, mDice vs mmseg, torchmetrics, detectron2; boundary IoU vs its authors' kernel (frozen)
uv run pytest tests/test_parity_tracking.py # HOTA, CLEAR, Identity vs TrackEval (frozen; just gen-tracking-fixtures regenerates)
uv run pytest tests/test_parity_mots.py     # MOTS pixel masks vs TrackEval MOTSChallenge (frozen; just gen-mots-fixtures regenerates)
uv run pytest tests/test_parity_tao.py      # TAO and BURST vs TrackEval TAO and TrackMAP (frozen; just gen-tao-fixtures regenerates)
uv run pytest tests/test_parity_ytvis.py    # YouTube-VIS vs TrackEval YouTubeVIS and TrackMAP (frozen; just gen-ytvis-fixtures regenerates)
just fuzz                                   # hypothesis fuzzer, ~10,000 generated datasets
```

The Objects365 benchmark needs a separate download:

```bash
uv pip install polars
just download-o365                              # ~220 MB — O365 val annotations
uv run python scripts/bench_objects365.py
```
