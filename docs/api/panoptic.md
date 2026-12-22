# panoptic

Panoptic quality — PQ, SQ, RQ — against panopticapi's protocol.

=== "Python"

    ```python
    from hotcoco import panoptic
    ```

=== "Rust"

    ```rust
    use hotcoco::panoptic::{PanopticDataset, PanopticEval};
    ```

The [panoptic guide](../guide/panoptic.md) covers what the metric measures,
the three input forms, and how the numbers were checked. This page is the
signatures and return shapes.

---

## `PanopticEval`

=== "Python"

    ```python
    PanopticEval(
        gt: str | os.PathLike | COCO | dict | None = None,
        pred: str | os.PathLike | COCO | dict | None = None,
        *,
        classes: Classes | list[dict] | None = None,
        gt_folder: str | os.PathLike | None = None,
        pred_folder: str | os.PathLike | None = None,
    )
    ```

    `PanopticEval(gt, pred)` compares two whole datasets.
    `PanopticEval(classes=...)` is given its images by [`update`](#update).

    | Parameter | Description |
    |-----------|-------------|
    | `gt` | Ground truth: a COCO panoptic JSON path, a `COCO` dataset whose annotations carry masks (one per segment), or a dict of either shape |
    | `pred` | Predictions, in any of the same forms. Its `categories` are ignored |
    | `classes` | For a loop: the classes scored, as a [`Classes`](data.md#classes) or category records with `id`, `name`, and `isthing`. Given alone |
    | `gt_folder`, `pred_folder` | PNG folders for the JSON form. Default: the JSON path without `.json` |

=== "Rust"

    ```rust
    PanopticEval::new(gt: PanopticDataset, pred: PanopticDataset) -> PanopticEval
    PanopticEval::with_categories(categories: Vec<Category>) -> PanopticEval   // for a loop

    PanopticDataset::from_file(path: &Path) -> Result<PanopticDataset>   // folder = path minus .json
    PanopticDataset::from_dataset(dataset: &Dataset) -> PanopticDataset  // masks, no PNG files
    PanopticDataset::with_folder(self, folder) -> PanopticDataset
    ```

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `update(gt, pred)` | `None` | In a loop, score a batch of images, [below](#update) |
| `merge(other)` | `None` | In a loop, add another evaluator's images to this one's: the shards of a distributed run. Raises `ValueError` if it has different classes |
| `evaluate()` | `None` | Score every ground-truth image against its prediction, in parallel, or sum the images a loop has given. Raises `ValueError` on the inputs panopticapi rejects |
| `compute()` | `Report` | The run as a [`Report`](report.md), evaluating first if `evaluate()` has not run: the nine headline values in `metrics`, `None` for an empty things or stuff split; PQ, SQ, and RQ per category; the splits in `per_group`; panopticapi's table as `print(report)` |
| `summarize()` | `None` | Print the table — PQ, SQ, RQ, N for All, Things, Stuff — in percent |
| `summary_lines()` | `list[str]` | The same table as strings, without printing |
| `run()` | `None` | `evaluate()` then `summarize()` |
| `stats` | `list[float]` | The nine headline values, in `METRIC_NAMES` order |
| `eval_imgs` | `list[dict]` | Per-image match records, below |
| `results()` | `dict` | panopticapi's result shape, below |
| `report()` | `dict` | The [`EvalReport`](cocoeval.md#report) every family produces |
| `reference_deviations()` | `list[str]` | Why this run is not comparable to panopticapi; empty when it is |
| `provenance()` | `str` | `"parity_verified"` or `"extension"` |

!!! warning "One way to read a run in 2.0"
    `compute()` is the reader that stays. `evaluate()`, `run()`, `summarize()`,
    `summary_lines()`, `stats`, `results()`, `report()`, `reference_deviations()`, and
    `provenance()` [go away in
    2.0](../getting-started/stability.md#names-that-go-away-in-20), and each use gives a
    `HotcocoDeprecationWarning`.

`stats`, `eval_imgs`, `summarize()`, `summary_lines()`, `results()`, and
`report()` raise `RuntimeError` before `compute()` or `evaluate()` has run.

In Rust the same names return `Result` where Python raises on bad input;
before `run()`, `results()` and `report()` are `Error::InvalidState`, and
`eval_imgs()` and `summarize_lines()` are empty, as `result()` is `None`. `results()`
returns a `PanopticResults` with `to_json()` and `save()`, `result()` exposes
the raw `PanopticResult` counts behind it, and `summary_lines()` is spelled
`summarize_lines()`. `PanopticResult.pixels` is the category confusion matrix
the mIoU comes from, with the unlabeled-prediction column a predicted void
lands in, and `PanopticResult::semantic()` reads the `SemanticScores` off it.

### `update`

=== "Python"

    ```python
    update(gt, pred) -> None
    ```

=== "Rust"

    ```rust
    fn update_images(&mut self, images: &[ImageUpdate]) -> Result<()>

    ImageUpdate::new(gt: &LabelMap, gt_segments: &[SegmentInfo], pred: &LabelMap, pred_segments: &[SegmentInfo])
    ImageUpdate::image_id(self, id: u64)   // optional
    ```

!!! note "Preview"
    The loop, `PanopticEval(classes=...)` with `update` and `merge`, might change
    before 2.0; see [Stability and versions](../getting-started/stability.md).

Matches a batch of images and keeps their counts, not their maps. `gt` and
`pred` are two lists of the same length, one item per image, paired by
position. An item is a dict:

| Key | Value |
|-----|-------|
| `segmentation` | An `(H, W)` integer array of segment ids. `0` and `-1` are void: a pixel in no segment |
| `segments_info` | A list of dicts, one per segment, with `id` and `category_id`, and for ground truth optionally `iscrowd`. A category id is an `int` or a `str`, as in `classes` |
| `image_id` | Optional, on either side: an `int` or a `str` |

Any other key is ignored, `area` among them: a segment's area is its pixels in
the map, which may have been resized since the file was written. A map is a
numpy array or anything `numpy.asarray` reads, such as a CPU tensor.

Two libraries' outputs are read as they come:

- **Hugging Face**: what `post_process_panoptic_segmentation` returns, with
  `label_id` for `category_id`, a segment listed once per query it was fused
  from, and a map of `-1` for an image with nothing found.
- **Detectron2**: the `(panoptic_seg, segments_info)` pair, or the output dict
  that holds it as `panoptic_seg`.

Images need no ids: each is then a new image. When every item has an
`image_id`, an image seen again replaces its earlier counts. The numbers do not
depend on the order or the batches the images came in. An evaluator pickles,
so a distributed run gathers its shards and merges them.

`compute()` can be called at any time, and the evaluator takes further images
after. An update drops the result of an earlier `evaluate()`, so the readers
other than `compute()` raise `RuntimeError` until the next one.

| Raises | When |
|--------|------|
| `KeyError` | A segment on either side has a category that is not in `classes` |
| `ValueError` | The two maps of an image differ in size; a map holds an id its `segments_info` does not list; a predicted segment has no pixels; a segment has id `0`; one update holds an image twice, or ids on only some items |
| `TypeError` | An item is of the wrong kind, or a map does not hold integers |
| `RuntimeError` | The evaluator was made with `gt` and `pred`, or some updates give image ids and others do not |

The evaluator is then as it was before the call.

### `eval_imgs`

What the matcher decided in each image — the panoptic counterpart of
[`COCOeval.evalImgs`](cocoeval.md#eval_imgs), and the records the per-class
counts are summed from. This attribute is provisional, like the
[matchers](primitives.md#match_segments) whose output it holds.

=== "Python"

    ```python
    eval_imgs: list[dict]
    ```

=== "Rust"

    ```rust
    fn eval_imgs(&self) -> &[ImageMatches]   // { image_id, matches: MatchIds }
    ```

One record per ground-truth image, in the order `evaluate()` visits them, which
in a loop is by image id:

```python
{
    "image_id": 139,
    "matched": [(3226956, 1001, 0.8817), (6979964, 1002, 0.9512)],   # (gt_id, pred_id, iou)
    "missed": [8345037],
    "false_positives": [1003],
    "ignored": [1004],
}
```

The four lists are what [`primitives.match_segments`](primitives.md#match_segments)
returns for the image; that page owns which segments land in which list, double
matches included. What the evaluator adds: ids are the input's, the PNG colors
of the COCO panoptic format or the annotation ids of a `COCO` dataset, repeated
in the records where the annotations repeat them, as converters that write
`id: 0` everywhere do. `matched` is in the order its IoUs were summed: by id for
the COCO panoptic format, and by annotation order for a `COCO` dataset. The
other three lists follow `segments_info`, or annotation, order. A loop numbers
the images that come without ids from 1.

Each read of `eval_imgs` converts every record to Python, so bind it once
(`records = ev.eval_imgs`) rather than indexing the attribute in a loop, as with
`COCOeval.evalImgs`.

### `results()`

```python
{
    "All":    {"pq": 0.6249, "sq": 0.9346, "rq": 0.6684, "n": 133},
    "Things": {"pq": 0.6040, "sq": 0.9320, "rq": 0.6481, "n": 80},
    "Stuff":  {"pq": 0.6564, "sq": 0.9387, "rq": 0.6991, "n": 53},
    "per_class": {
        1: {"pq": 0.71, "sq": 0.86, "rq": 0.83, "tp": 2693, "fp": 509, "fn": 598, "iou": 2316.4},
        ...
    },
    "provenance": "parity_verified",
    "reference_deviations": [],
    "hotcoco_version": "1.3.0",
}
```

Scores are fractions; `n` is the number of categories averaged, which excludes
any with no segment on either side. `per_class` is keyed by category id and
covers every ground-truth category; one with no segment on either side reports `-1.0`
for the three scores and zeros for the counts. The last three keys and the
four counts are hotcoco's additions to panopticapi's dict.

### `report()`

| Key | Contents |
|-----|----------|
| `task` | `"panoptic"` |
| `provenance` | `"parity_verified"`, or `"extension"` when a category lacks `isthing` |
| `metrics` | `PQ`, `SQ`, `RQ`, `PQ_th`, `SQ_th`, `RQ_th`, `PQ_st`, `SQ_st`, `RQ_st` — `-1.0` for a split with nothing to average — plus `mIoU`, `fwIoU`, `mAcc`, `aAcc`, `mDice`, the same pixels scored as [semantic segmentation](../guide/panoptic.md#miou-from-the-same-pixels) |
| `per_class` | category name → `PQ`, `SQ`, `RQ` for evaluable categories, and `IoU`, `Acc`, `Dice` where computed |
| `per_group` | `all`, `things`, `stuff` → `{"PQ", "SQ", "RQ", "n"}`, splits with `n > 0` only |
| `curves` | empty; PQ has no curve |
| `params` | `n_images`, `n_categories`, `gt_folder`, `pred_folder` |

---

## `pq_compute`

=== "Python"

    ```python
    pq_compute(
        gt_json_file: str | os.PathLike,
        pred_json_file: str | os.PathLike,
        gt_folder: str | os.PathLike | None = None,
        pred_folder: str | os.PathLike | None = None,
    ) -> dict
    ```

panopticapi's function: evaluate two COCO panoptic JSON files, print the
table, return [`results()`](#results). Same positional arguments, same
defaults.

---

## `METRIC_NAMES`

```python
["PQ", "SQ", "RQ", "PQ_th", "SQ_th", "RQ_th", "PQ_st", "SQ_st", "RQ_st"]
```

The headline keys of `Report.metrics`, and the order of `stats`.

---

## The layers underneath

The driver composes the two shared layers, as detection does:

| | Python | Rust |
|---|---|---|
| Segment overlaps and matching | [`primitives.segment_overlaps`](primitives.md#segment_overlaps), [`primitives.match_segments`](primitives.md#match_segments) | `primitives::panoptic::{Overlaps, match_segments, pq_iou}` |
| Counts and formulas | [`metrics.panoptic_quality`](metrics.md#panoptic_quality) | `metrics::panoptic::{PqCounts, PqScores, pq_average}` |

`segment_overlaps` is the per-image histogram of `(gt id, pred id)` pixel
co-occurrences; `match_segments` applies the protocol's rules to it;
`panoptic_quality` turns counts into PQ, SQ, RQ. Summed per category and
averaged, the three reproduce `PanopticEval`'s numbers exactly — the
[`match_segments`](primitives.md#match_segments) section has the counting
rule. Add the IoUs in a running sum, image by image: Python's `sum()`
compensates for rounding since 3.12, and the last bit then differs.

## Data model

`Category` gained `isthing: bool | None`, read from `1`/`0` or `true`/`false`
and written back as a bool. In Rust, `PanopticDataset` holds the COCO
panoptic schema — `images`, `annotations` of `{image_id, file_name,
segments_info}`, `categories` — plus the PNG `folder`; `Segmentation::to_rle(h, w)`
rasterizes any segmentation onto a canvas.
