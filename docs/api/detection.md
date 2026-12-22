# detection

`DetectionEval` is the native detection evaluator: feed it ground truth and
predictions with `update`, and read one [`Report`](report.md) from `compute`.
It reads the types of the [data model](data.md).

=== "Python"

    ```python
    from hotcoco import Dataset, Predictions
    from hotcoco.detection import DetectionEval

    ev = DetectionEval("box")
    ev.update(Dataset.load("instances_val2017.json"), Predictions.load("detections.json"))
    report = ev.compute()
    ```

=== "Rust"

    ```rust
    use hotcoco::{DetectionEval, EvalMode};
    ```

!!! note "Preview"
    New in 1.6. Names, arguments, and return shapes might change before 2.0;
    see [Stability and versions](../getting-started/stability.md).
    [`COCOeval`](cocoeval.md) is unchanged and remains the stable detection
    evaluator.

The [evaluation guide](../guide/evaluation.md#the-native-api) has worked
examples. This page is the signatures and return shapes.

---

## `DetectionEval`

=== "Python"

    ```python
    DetectionEval(
        geometry: str,
        *,
        protocol: str = "coco",
        classes: Classes | list[dict] | None = None,
        iou_thrs: list[float] | None = None,
        rec_thrs: list[float] | None = None,
        max_dets: Iterable[int] | None = None,
        area_ranges: dict[str, tuple[float, float]] | None = None,
        use_cats: bool = True,
    )
    ```

    | Parameter | Description |
    |---|---|
    | `geometry` | What is matched: `"box"`, `"mask"`, `"keypoints"`, or `"obb"`. The pycocotools words `"bbox"` and `"segm"` raise `ValueError` naming the native one |
    | `protocol` | `"coco"` or `"lvis"`. Open Images is not supported yet and raises `ValueError`; [`COCOeval`](cocoeval.md) evaluates it |
    | `classes` | A dataset's [`classes`](data.md#classes), or a list of category records. `None` takes them from the data; see [Classes](#classes) |
    | `iou_thrs` | IoU thresholds. Default `0.50:0.05:0.95` |
    | `rec_thrs` | Recall thresholds AP averages precision over. Default 101 points, `0.00:0.01:1.00` |
    | `max_dets` | Detections kept per image. Default `[1, 10, 100]`, or `[300]` for LVIS |
    | `area_ranges` | Name to `(low, high)`. Default `all`, `small`, `medium`, and `large` |
    | `use_cats` | Match within each category; `False` pools them |

    No IoU threshold, recall threshold, cap, or area range, a threshold
    outside 0 to 1, a negative or fractional cap, an area range whose low
    bound is above its high one, or two classes with one id raises
    `ValueError`.

=== "Rust"

    ```rust
    DetectionEval::new(params: Params, eval_mode: EvalMode, categories: Option<Vec<Category>>) -> Result<DetectionEval>
    ```

| Attribute | Type | Description |
|---|---|---|
| `geometry` | `str` | `"box"`, `"mask"`, `"keypoints"`, or `"obb"` |
| `protocol` | `str` | `"coco"` or `"lvis"` |
| `classes` | [`Classes`](data.md#classes) `\| None` | The classes once known; `None` before then |

An evaluator pickles, with every update it holds.

### `update`

```python
update(gt, pred) -> None
```

Match ground truth against predictions and keep the matches. Call it once
with a whole dataset or once per batch. `update` takes one of two forms.

**A `Dataset` and a `Predictions`**, paired by image id.

- Every image of `gt` is evaluated, those without annotations included.
- A prediction on an image `gt` lacks is dropped with a
  [`DatasetWarning`](../guide/results.md#filtering-the-warnings).
- An image seen again replaces its earlier result.
- Predictions with rows need `image_ids`.
- A `Dataset` evaluated on masks more than once, every epoch say, keeps the
  ground-truth masks it draws from polygons from its second run on, as
  compressed RLEs, and later runs reuse them instead of drawing again. On
  COCO val2017 they take about 12 MB, less than the polygons they were
  drawn from. A `Dataset` evaluated once keeps none.

**Two lists of the same length**, paired by position, one item per image, as
a validation loop has them.

| Side | An item is |
|---|---|
| `gt` | An [`Annotations`](data.md#annotations), an [`Image`](data.md#image), or a dict |
| `pred` | A [`Predictions`](data.md#predictions) or a dict |

A dict holds arrays under torchvision's names. Any other key is ignored,
except another spelling of one in the table, such as `crowd` for `iscrowd` or
`bbox` for `boxes`, which raises `ValueError` naming the key to use. A
value is a numpy array or anything `numpy.asarray` reads, such as a list or a
CPU tensor.

| Key | Side | Contents |
|---|---|---|
| `labels` | both | The class of each object. Required |
| `boxes` | both | `(n, 4)` as `[x1, y1, x2, y2]` |
| `masks` | both | `(n, H, W)`, bool or uint8, or a [`Masks`](data.md#masks). Read on a mask run only |
| `keypoints` | both | `(n, K, 3)`. Read on a keypoints run only |
| `scores` | `pred` | The confidence of each object |
| `iscrowd`, `area` | `gt` | Optional, as a torchvision target has them |
| `image_id` | both | Optional: the image's id, as an int or a one-element array |
| `absent_labels`, `partial_labels` | `gt` | The two lists the LVIS protocol reads; see [Image ids](#image-ids-in-the-list-form) |

A dict has no key for oriented boxes: an `"obb"` run takes a `Dataset` and a
`Predictions`.

A side with rows needs the column the geometry reads: boxes for a box run,
masks for a mask run. A box is never read as a mask, where `COCO.load_res`
draws one from the other as pycocotools does.

On a mask run every mask has its image's size. A predicted mask of another
size raises `ValueError`, on either form of `update`. A ground-truth mask of
another size in a `Dataset` is warned about and can only be missed, as
`COCOeval` scores it.

#### Image ids in the list form

Items need no image ids. Each item is then a new image, numbered in the order
given, an item with nothing on it included. Tied scores rank by image number,
so AP can differ slightly from a run over the same data that has the real
ids, by more the more scores tie; a different loader order changes it too.

An item gives an id when it is an `Image`, when either side has an `image_ids`
column, or when a dict has `image_id`. Those are then the ids, as with a
`Dataset`: the order of the loop does not matter, an image seen again replaces
its earlier result, and the numbers are those of one update with the whole
data.

Every item of every update to one evaluator is in the same form: all with ids,
or all without.

Under `protocol="lvis"`, each ground-truth item must carry the two per-image
lists of labels: the classes known to be absent, and the classes not fully
labeled. An `Image` carries them. A dict gives them as `absent_labels` and
`partial_labels`, both keys, either list empty or not. An `Annotations` has
nowhere to carry them and raises `ValueError`.

#### Errors

A rejected update leaves the evaluator as it was.

| Exception | When |
|---|---|
| `KeyError` | A label outside the fixed classes |
| `ValueError` | Predictions without `scores`; a side without the column its geometry reads; a `Predictions` with rows and no `image_ids` beside a `Dataset`; lists of different lengths; a dict without `labels`; some items with image ids and some without; two items that are one image; under LVIS, an item without the two lists. The message names the item, such as `gt[3]` |
| `TypeError` | A `Dataset` beside a list, or an item of the wrong kind. Lists that look swapped say so: ground truth comes first |
| `RuntimeError` | Image ids in some updates to one evaluator and none in others |

### `merge`

```python
merge(other: DetectionEval) -> None
```

Fold another evaluator's updates into this one, as if they had been made
here: one rank of a distributed run merging the others.

When the images carry ids, an image in both keeps `other`'s result. When both
evaluators numbered their images by position, `other`'s are numbered after
this one's and every image is kept, so the ranks must have been fed different
images.

Raises `ValueError` when the two differ in configuration or classes, or are
the same evaluator, and `RuntimeError` when the images of one carry ids and
the other numbered its own. This evaluator is then as it was.

### `compute`

```python
compute() -> Report
```

Every update so far, as a [`Report`](report.md). The evaluator takes further
updates after. Raises `RuntimeError` before the first update.

| Attribute | Contents |
|---|---|
| `metrics` | `COCOeval`'s summary metrics under its names (`AP`, `AP50`, ..., `ARl`; the [LVIS set](../guide/lvis-open-images.md) for `protocol="lvis"`), `None` where nothing was computed |
| `per_class` | Class name to `{"AP": ..., "AR": ...}`, over every IoU threshold at the largest `max_dets`; a class with nothing to score is left out |
| `per_group` | LVIS's frequency groups; empty for COCO |
| `curves` | `pr@<iou>`, the precision at each recall threshold, one per IoU threshold, and `rec_thrs` |
| `params` | The configuration. In 1.6 its `iou_type` still reads `"bbox"` for a `"box"` run and `"segm"` for a `"mask"` run |
| `provenance`, `deviations` | `"parity_verified"`, or `"extension"` with the reasons, for a configuration off the protocol's; each reason is also a [`ReferenceDeviationWarning`](../guide/results.md#filtering-the-warnings) |

`print(report)` prints pycocotools' summary table.

The numbers do not depend on how the data was batched, and they are
`COCOeval`'s over the same data.

### Classes

The classes are fixed by the first of these that applies:

1. `classes=` at construction.
2. The first `Dataset` or `Image` passed to `update`, whose class list they
   are.
3. Neither: the classes are the labels seen, named `cat_<id>`, and a later
   batch's new label joins them.

Once fixed by 1 or 2, a label outside them raises `KeyError`: an off-by-one
class map would otherwise drop out of every metric without a sign. Pass
`classes=` in a loop over dicts or `Annotations`, so that the report names
its classes.
