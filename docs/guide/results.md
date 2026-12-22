# Working with results

Beyond the 12 summary metrics, hotcoco gives you access to per-image evaluation results and the full precision/recall arrays.

## Loading results

`loadRes` returns a new `COCO` object containing your detections, with images
and categories copied from the ground truth. It accepts three input formats:

=== "JSON file"

    ```python
    coco_gt = COCO("instances_val2017.json")
    coco_dt = coco_gt.loadRes("detections.json")
    ```

=== "List of dicts"

    ```python
    detections = [
        {"image_id": 42, "category_id": 1, "bbox": [10, 20, 100, 80], "score": 0.95},
        {"image_id": 42, "category_id": 3, "bbox": [200, 150, 60, 40], "score": 0.72},
    ]
    coco_dt = coco_gt.loadRes(detections)
    ```

=== "NumPy array"

    ```python
    import numpy as np

    # Shape (N, 7): [image_id, x, y, w, h, score, category_id]
    arr = np.array([
        [42, 10, 20, 100, 80, 0.95, 1],
        [42, 200, 150, 60, 40, 0.72, 3],
    ], dtype=np.float64)
    coco_dt = coco_gt.loadRes(arr)

    # Shape (N, 6): category_id defaults to 1
    coco_dt = coco_gt.loadRes(arr[:, :6])
    ```

=== "Rust"

    ```rust
    // From a file
    let coco_dt = coco_gt.load_res(Path::new("detections.json"))?;

    // From in-memory annotations
    let coco_dt = coco_gt.load_res_anns(my_annotations)?;
    ```

`loadRes` fills in fields the detection format leaves out, such as `area` — the per-format list is in the [`loadRes` API reference](../api/coco.md#loadres).

## Per-image evaluation results

After calling `evaluate()`, the `evalImgs` field contains per-image, per-category, per-area-range results:

=== "Python"

    ```python
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()

    # One slot per image, category, and area range, None where nothing is in it
    for e in ev.evalImgs:
        if e is None:
            continue
        print(f"Image {e['image_id']}, Cat {e['category_id']}")
        print(f"  DT matches: {e['dtMatches']}")
        print(f"  GT matches: {e['gtMatches']}")
        print(f"  DT scores:  {e['dtScores']}")
    ```

=== "Rust"

    ```rust
    let mut ev = COCOeval::new(coco_gt, coco_dt, IouType::Bbox);
    ev.evaluate()?;

    for e in ev.eval_imgs().iter().flatten() {
        println!("Image {}, Cat {}", e.image_id, e.category_id);
        println!("  DT matches: {:?}", e.dt_matches);
        println!("  GT matches: {:?}", e.gt_matches);
        println!("  DT scores:  {:?}", e.dt_scores);
    }
    ```

The list is pycocotools' `evalImgs`, `K * A * I` slots long, so code that reshapes it works. The keys of a record are in the [`evalImgs` API reference](../api/cocoeval.md#eval_imgs).

`evaluate()` does not build these records up front. It keeps only what
`accumulate()` reads, about 20 bytes per detection, and materializes the full
records the first time something asks for them. That first access repeats the matching
pass, roughly the cost of `evaluate()` itself, and is cached afterwards. The
records describe the `evaluate()` run, whatever `params` has been changed to since.

## Precision and recall arrays

After calling `accumulate()`, the full precision/recall curves are available:

=== "Python"

    ```python
    ev.accumulate()

    # Access the accumulated evaluation
    acc = ev.eval

    # Precision array: shape [T x R x K x A x M]
    # T = IoU thresholds, R = recall thresholds (101),
    # K = categories, A = area ranges, M = max detections
    precision = acc["precision"]
    recall = acc["recall"]
    scores = acc["scores"]

    print(f"Precision shape: {len(precision)}")
    ```

=== "Rust"

    ```rust
    ev.accumulate();

    if let Some(acc) = ev.accumulated() {
        // Index into the 5D precision array [T x R x K x A x M]
        let idx = acc.precision_idx(
            0,  // IoU threshold index
            0,  // recall threshold index
            0,  // category index
            0,  // area range index
            2,  // max detections index
        );
        println!("Precision: {}", acc.precision[idx]);

        // Recall array [T x K x A x M]
        let idx = acc.recall_idx(0, 0, 0, 2);
        println!("Recall: {}", acc.recall[idx]);
    }
    ```

The five dimensions and their default sizes are in the [`eval` API reference](../api/cocoeval.md#eval).

## The evaluation report

`compute()` returns everything about an evaluation in one [`Report`](../api/report.md)
— metrics, per-class and per-group breakdowns, plottable curves, and the parameters that
produced them. For detection it is on `DetectionEval`,
[the native evaluator](evaluation.md#the-native-api):

```python
from hotcoco import Dataset, Predictions
from hotcoco.detection import DetectionEval

ev = DetectionEval("box")
ev.update(Dataset.load("instances_val2017.json"), Predictions.load("detections.json"))

report = ev.compute()
report.metrics["AP"]              # 0.377
report.per_class["person"]["AP"]  # 0.521
```

Every hotcoco metric family reports in this shape, so a function that renders one
renders them all.

### Check provenance before you publish a number

`provenance` says whether a result is comparable to a published leaderboard:

```python
report.provenance   # 'parity_verified'
```

`"parity_verified"` means the numbers were checked against the reference
implementation — bbox, segm, and keypoints match pycocotools **at reference
parameters**, panoptic quality matches panopticapi, semantic mIoU matches
mmsegmentation, and tracking's HOTA, CLEAR, and Identity match TrackEval. `"extension"` means a real metric or configuration with no reference implementation checked against
it. That covers more than geometry:

- oriented bounding boxes — no reference protocol exists to check against
- Open Images — the group-of protocol is checked, but the challenge's image-level-label
  rule is not implemented; see [Verification](lvis-open-images.md#verification)
- panoptic evaluation of categories without `isthing` — panopticapi requires it, so
  the things and stuff splits of such a run have no reference; see
  [Panoptic segmentation](panoptic.md#evaluate-without-png-files)
- tracking with no `benchmark` that keeps a ground-truth row of confidence 0,
  which TrackEval drops even with its clean-up off; see
  [What each benchmark setting cleans up](tracking.md#what-each-benchmark-setting-cleans-up)
- any run with non-default IoU or recall thresholds, detection caps, area-range labels
  or bounds, categories pooled, or custom `kpt_oks_sigmas` — the metric is real,
  but nobody checked *that* configuration against a reference. The default
  grids rounded through `float32`, as torchmetrics builds them, count as the
  defaults; see [`iouThrs`](../api/params.md#iouthrs)

Extension numbers are fine for comparing your own models against each other; they
are not leaderboard numbers.

The distinction goes missing the moment results reach a chart, so it travels with the
data and survives saving and reloading:

```python
if report.provenance != "parity_verified":
    print(f"note: {report.provenance} — not benchmark-standard: {report.deviations}")
```

It also travels into everything hotcoco draws. The PDF report carries a provenance
line, the browse dashboard carries a banner, and `coco eval --json` carries both the
marker and the reasons — so a chart handed to someone who never ran the evaluation
still says what it is.

#### Why a run is an extension

`deviations` has one sentence per reason and is empty exactly when the run is
parity-verified:

```python
ev = DetectionEval("box", iou_thrs=[0.5])
ev.update(gt, pred)

report = ev.compute()
report.provenance   # 'extension'
report.deviations   # ['iou_thrs differ from default (0.50:0.05:0.95). ...']
```

It is the same predicate behind the warnings `compute()` and `COCOeval.summarize()`
emit, so a report cannot claim parity while the warnings disagree; to silence them for
a deliberate configuration, see [Filtering the warnings](#filtering-the-warnings).

Read these rather than inferring comparability from the geometry or the protocol:
parity is a property of the whole configuration, so the preceding run is an extension
even though it is ordinary COCO box evaluation. It depends on nothing but the
configuration, so a run over two images tells you ahead of a long one.

### Plotting precision-recall curves

`curves` holds one aggregate PR curve per IoU threshold, all sharing the
`"rec_thrs"` x-axis:

```python
import matplotlib.pyplot as plt

curves = report.curves
for iou in ("pr@0.50", "pr@0.75", "pr@0.95"):
    plt.plot(curves["rec_thrs"], curves[iou], label=iou)

plt.xlabel("recall")
plt.ylabel("precision")
plt.legend()
```

These are averaged over categories at `area="all"` and the largest detection cap — the
slice a chart draws. For per-category curves, read the `eval["precision"]` array of a
`COCOeval`, as [Extracting per-category AP](#extracting-per-category-ap) shows; on COCO
that array is roughly a million floats, which is why the report carries only the
aggregate.

## Extracting per-category AP

The simplest way is the report's `per_class`, which has the AP and AR of every category
with something to score:

```python
for name, values in report.per_class.items():
    print(f"{name}: {values['AP']:.3f}")
```

For direct access to the raw precision arrays, for example to compute AP at a non-standard IoU or area range:

=== "Python"

    ```python
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()

    acc = ev.eval
    precision = acc["precision"]  # shape [T x R x K x A x M]

    # Get category IDs and names
    cat_ids = ev.params.catIds
    cats = coco_gt.loadCats(cat_ids)

    # AP per category (IoU=0.50:0.95, area=all, maxDets=100)
    # A=0 (all areas), M=2 (maxDets=100)
    import numpy as np
    for i, cat in enumerate(cats):
        prec = precision[:, :, i, 0, 2]   # shape [T x R]
        prec = prec[prec >= 0]             # exclude -1 (no data)
        ap = float(np.mean(prec)) if prec.size else -1.0
        print(f"{cat['name']}: AP = {ap:.3f}")
    ```

=== "Rust"

    ```rust
    ev.evaluate()?;
    ev.accumulate();

    if let Some(acc) = ev.accumulated() {
        for (k, &cat_id) in ev.params.cat_ids.iter().enumerate() {
            if let Some(cat) = ev.coco_gt().get_cat(cat_id) {
                // Mean precision across IoU thresholds and recall points
                // for category k, area=all (0), maxDets=100 (2)
                let mut sum = 0.0;
                let mut count = 0;
                for t in 0..acc.t {
                    for r in 0..acc.r {
                        let val = acc.precision[acc.precision_idx(t, r, k, 0, 2)];
                        if val >= 0.0 {
                            sum += val;
                            count += 1;
                        }
                    }
                }
                let ap = if count > 0 { sum / count as f64 } else { -1.0 };
                println!("{}: AP = {:.3}", cat.name, ap);
            }
        }
    }
    ```

## Saving results to JSON

A `Report` writes itself to a JSON file and reads itself back, with everything in it — metrics, per-category values, curves, and the parameters:

```python
from hotcoco import Report

report.save("results.json")
Report.load("results.json").metrics["AP"]      # 0.377

report.to_dict()                               # the same content as a dict
```

`provenance` and `deviations` travel with the file, so a saved report explains its
own [provenance](#check-provenance-before-you-publish-a-number).

The `--output` flag of the [`coco-eval` Rust CLI](../cli.md#coco-eval-rust-cli) writes
[a smaller JSON](../api/cocoeval.md#results), with the metrics and parameters and no curves.

## Logging metrics

`report.metrics` is a flat dict, so an experiment tracker takes it once each name has a prefix. A metric that was not computed is `None`; leave it out:

```python
metrics = {f"val/box/{k}": v for k, v in report.metrics.items() if v is not None}
# {"val/box/AP": 0.578, "val/box/AP50": 0.861, ...}

metrics |= {f"val/box/AP/{name}": v["AP"] for name, v in report.per_class.items()}
# {..., "val/box/AP/person": 0.82, "val/box/AP/car": 0.71, ...}
```

### Weights & Biases

```python
import wandb
wandb.log(metrics, step=epoch)
```

### MLflow

```python
import mlflow
mlflow.log_metrics(metrics, step=epoch)
```

### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()
for k, v in metrics.items():
    writer.add_scalar(k, v, global_step=epoch)
```

## Filtering the warnings

Every warning hotcoco emits through Python's `warnings` module belongs to one of these
categories, each a subclass of `HotcocoWarning`:

| Category | Emitted when |
|---|---|
| `ReferenceDeviationWarning` | `summarize()` or `compute()` finds a configuration that departs from the reference, once per entry of the report's `deviations`. Semantic evaluation lists none today |
| `CallOrderWarning` | A method is called before the step it needs, such as `accumulate()` before `evaluate()`. It goes ahead with nothing to work on: what it returns or prints is empty, and a metric computed from it later reads `-1.000`. Also `accumulate()` asked for `params` that `evaluate()` did not run |
| `ConversionWarning` | A format converter imports part of its input, such as `Dataset.from_cvat()` skipping shapes COCO cannot express |
| `DatasetWarning` | A dataset loads with a problem the loader tolerated: duplicate annotation ids, a category without a name, a non-finite number in a file |
| `DropInWarning` | `init_as_pycocotools()` or `init_as_lvis()` runs after the real library was imported. A module that imported it already keeps the real one; see [Framework integrations](frameworks.md) |
| `HotcocoDeprecationWarning` | The call uses a [name that goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). The message says what to use instead |

When the configuration is deliberate, such as a training loop that evaluates with
a cap of 500 detections every epoch, silence that category and keep the rest:

```python
import warnings

import hotcoco

warnings.filterwarnings("ignore", category=hotcoco.ReferenceDeviationWarning)
```

To fail a test run on a deviation instead, make the category an error in pytest's
configuration:

```toml
[tool.pytest.ini_options]
filterwarnings = ["error::hotcoco.ReferenceDeviationWarning"]
```

`HotcocoDeprecationWarning` is also a `DeprecationWarning`, so Python shows it for code in
a script, a notebook, or a pytest run, and hides it for code in an imported module. To
see every one, run `python -W default::DeprecationWarning script.py`.

A filter on `HotcocoWarning` reaches them all. It subclasses `UserWarning`, so a filter
written for `UserWarning` still catches them too. Every message starts with
`hotcoco: `.
