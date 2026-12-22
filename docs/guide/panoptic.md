# Panoptic segmentation

Panoptic segmentation labels every pixel with a category and, for countable
"things", an instance — one map per image that covers people and cars as
instances and sky and road as regions. Its metric is **panoptic quality (PQ)**
([Kirillov et al., CVPR 2019](https://arxiv.org/abs/1801.00868)), and the
reference implementation is
[panopticapi](https://github.com/cocodataset/panopticapi). hotcoco computes PQ
with the same rules and the same numbers, from the same files, from
annotations that carry masks, or from a model's output in a validation loop, and
reports it in the same
[`EvalReport`](results.md#the-evaluation-report) shape as detection.

## What PQ measures

Ground-truth and predicted segments of the same category are matched when
their IoU is above 0.5. The threshold makes the match unique in both
directions, so no assignment solver is involved. From the matched pairs
(TP), the unmatched ground truth (FN), and the unmatched predictions (FP):

```
PQ = Σ IoU / (TP + ½ FP + ½ FN)      segmentation and recognition together
SQ = Σ IoU / TP                      mean IoU of the matched pairs
RQ = TP / (TP + ½ FP + ½ FN)         an F1 over segments
```

so `PQ = SQ × RQ`. Each is computed per category, then averaged over the
categories that have at least one segment on either side — over all of them,
over things, and over stuff. Two rules keep the protocol fair to the model:

- a prediction more than half covered by **void** (unlabeled pixels) or by a
  **crowd** region of its own category is ignored rather than counted as a
  false positive, and void pixels are left out of the IoU denominator;
- a crowd segment is never matched and never a miss.

## Evaluate the COCO panoptic format

The COCO panoptic release is a JSON file plus a folder of PNG files, one per image,
where each pixel's color encodes its segment id. Predictions take the same
shape. Point `PanopticEval` at the two JSON files; the PNG folders default to
each path without its `.json`, which is where the COCO release and panopticapi
put them:

```python
from hotcoco import panoptic

ev = panoptic.PanopticEval("panoptic_val2017.json", "predictions.json")
report = ev.compute()
print(report)
```

```
          |    PQ     SQ     RQ     N
--------------------------------------
All       |  62.5   93.5   66.8   133
Things    |  60.4   93.2   64.8    80
Stuff     |  65.6   93.9   69.9    53
```

Pass `gt_folder=` and `pred_folder=` when the PNG files live elsewhere. The
predictions' `categories` are ignored; the ground truth's are scored, as in
panopticapi. `compute()` evaluates and returns the numbers;
`print(report)` is the table.

### Drop-in for `pq_compute`

Code that calls panopticapi's one function changes one import:

```python
from hotcoco.panoptic import pq_compute   # was: from panopticapi.evaluation import pq_compute

res = pq_compute("panoptic_val2017.json", "predictions.json")
res["All"]["pq"], res["Things"]["pq"], res["Stuff"]["pq"]
```

Same arguments, same return shape, scores as fractions. The one difference is
in `per_class`: a category with no segment on either side reports `-1.0`,
hotcoco's "not computed" marker, where panopticapi prints `0.0` and then
leaves it out of the average. The `tp`, `fp`, `fn`, and `iou` counts beside
each class are additions.

## Evaluate without PNG files

The PNG round trip is a packaging choice, not part of the metric. In a validation loop,
[`update`](#evaluate-from-a-validation-loop) takes the maps as arrays. A
detection-style dataset whose annotations carry masks — RLE or polygon, one
annotation per segment, `iscrowd` where it applies — evaluates directly:

```python
from hotcoco import COCO, panoptic

gt = COCO("instances_panoptic.json")          # one annotation per segment, with masks
pred = gt.loadRes("segments.json")           # the same shape; scores are ignored

ev = panoptic.PanopticEval(gt, pred)
print(ev.compute())
```

Masks are rasterized onto the image's `height × width`, later annotations
over earlier ones where they overlap, and the pixels found are the segment —
a stale `area` field cannot move an IoU on this path. The two inputs can be
mixed: ground truth from PNG files, predictions as masks, or the reverse. On the
same pixels, both paths give identical numbers.

Categories need `isthing` (`1` or `true` for things, `0` or `false` for
stuff) for the things and stuff splits. Without it a category is scored in
`All` and in neither split, and `provenance` reports `"extension"` because
panopticapi would not have evaluated the file at all — see
[provenance](results.md#check-provenance-before-you-publish-a-number).

## Evaluate from a validation loop

`PanopticEval(classes=...)` takes the images a loop produces, one batch at a
time, and keeps only their counts:

```python
import json

from hotcoco import panoptic

categories = json.load(open("panoptic_val2017.json"))["categories"]
ev = panoptic.PanopticEval(classes=categories)

for images, targets in loader:
    ev.update(targets, model(images))

report = ev.compute()
report.metrics["PQ"]
```

`update` takes two lists with one item per image. An item is a map of segment
ids and a list that says what each id is:

```python
target = {
    "segmentation": segment_ids,          # (H, W) integers; 0 is void
    "segments_info": [
        {"id": 1, "category_id": 1},
        {"id": 2, "category_id": 119, "iscrowd": 0},
    ],
}
```

The outputs of two libraries go in as they are:

=== "Hugging Face"

    ```python
    preds = processor.post_process_panoptic_segmentation(outputs, target_sizes=sizes)
    ev.update(targets, preds)
    ```

=== "Detectron2"

    ```python
    ev.update(targets, model(inputs))      # each output holds a "panoptic_seg" pair
    ```

The categories must be the ones in `classes`: map a model's own label ids to the
dataset's first if they differ. A target read from a COCO panoptic PNG needs its
colors turned into ids, `R + 256 * G + 65536 * B`, which is panopticapi's
`rgb2id`. Resize the prediction to the target, or both to one size: the two maps
of an image must have the same shape.

On several processes, give each its share of the images and merge:

```python
shards = gather(ev)                        # evaluators pickle
for shard in shards[1:]:
    shards[0].merge(shard)
report = shards[0].compute()
```

Give each target an `image_id` when a sampler repeats images to fill the last
batch: a repeated image then counts once. [`update`](../api/panoptic.md#update)
has every rule.

On the same pixels the numbers are the ones the files give, with two rules of
its own. A segment's area is its pixels in the map, where the file run follows
panopticapi and reads the ground truth's from the JSON. And a map that holds an id
its `segments_info` does not list is refused on both sides, where the file run
lets a ground-truth one through.

## The report

`compute()` returns a [`Report`](../api/report.md), the result every family
returns, with the TP, FP, and FN counts left to
[`eval_imgs`](#per-image-matches):

```python
report = ev.compute()
report.metrics["PQ"], report.metrics["PQ_th"], report.metrics["PQ_st"]
report.per_class["person"]         # {"PQ": ..., "SQ": ..., "RQ": ...}
report.per_group["stuff"]["n"]     # categories averaged into the stuff split
report.provenance                  # "parity_verified"
```

The nine headline values are `PQ, SQ, RQ, PQ_th, SQ_th, RQ_th, PQ_st, SQ_st,
RQ_st`, fractions in `[0, 1]`, which is what detection frameworks log, usually
multiplied by 100. A split with no categories, such as stuff in a things-only
dataset, is `None`.

### Per-image matches

`ev.eval_imgs` keeps what the matcher decided in each image, by segment id —
the panoptic counterpart of detection's `evalImgs`. The images where the model
missed the most segments, once `compute()` has run:

```python
worst = sorted(ev.eval_imgs, key=lambda r: len(r["missed"]), reverse=True)
for r in worst[:5]:
    print(r["image_id"], len(r["missed"]), "missed,", len(r["false_positives"]), "false positives")
```

Each record is `image_id` plus the four lists
[`primitives.match_segments`](../api/primitives.md#match_segments) returns:
`matched` as `(gt_id, pred_id, iou)`, `missed`, `false_positives`, and
`ignored`. That function and
[`segment_overlaps`](../api/primitives.md#segment_overlaps) are the matcher
`PanopticEval` runs, callable on your own label maps, so a variant of PQ
written in Python starts from the same matches — see
[panoptic quality from the segment matcher](custom-metrics.md#panoptic-quality-from-the-segment-matcher).

### mIoU from the same pixels

Panoptic papers report mIoU beside PQ: the panoptic prediction scored as a
semantic one. The report carries it, with no second pass over the pixels:

```python
m = report.metrics
m["mIoU"], m["fwIoU"], m["mAcc"], m["aAcc"], m["mDice"]
report.per_class["person"]["IoU"]
```

The conversion is the one Mask2Former's and Panoptic-DeepLab's evaluation
scripts make. Every segment is painted with its category, crowd segments
included, and the two maps are compared pixel by pixel. Ground-truth void is
ignored, as is a PNG id with no `segments_info` entry. A *predicted* void is
not a class: a pixel the model left unlabeled counts as a miss for its
ground-truth class and a false positive for nothing. The formulas and their
conventions are the [semantic family](semantic.md#what-the-metrics-measure)'s,
so a model evaluated both ways gets one definition of mIoU. Boundary IoU is
not among them: it reads the maps, and this pass keeps only the matrix.

## From the CLI

```bash
coco panoptic eval --gt panoptic_val2017.json --pred predictions.json
coco panoptic eval --gt gt.json --pred pred.json --gt-folder gt_png/ --pred-folder pred_png/ --json
```

The Rust binary has the same subcommand: `coco-eval panoptic --gt ... --pred ...`.
Both are in the [CLI reference](../cli.md#coco-panoptic-eval).

## What panopticapi rejects, hotcoco rejects

A predicted segment listed in the JSON but absent from its PNG, a PNG id
missing from the JSON, a prediction with a category the ground truth does not
define, and a ground-truth image with no prediction are all errors, raised
from `compute()` with the image id. A ground-truth PNG id with no JSON entry
is accepted and treated as neither a segment nor void, as the reference does.

Where panopticapi would divide by zero — a things or stuff split with no
evaluable category — hotcoco reports `None` and leaves the split out of `per_group` instead of failing.

## Verification

PQ, SQ, and RQ match panopticapi on COCO panoptic val2017 to the last
printed digit, with every per-category count identical — the figures are in
[Panoptic parity](../benchmarks.md#panoptic). The same comparison runs in CI
on synthetic label maps that exercise every rule above, and holds the loop to the
file run on the same maps.
