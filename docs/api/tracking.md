# tracking

Multi-object tracking — HOTA, CLEAR (MOTA, MOTP), and Identity (IDF1) —
against TrackEval, on 2D boxes.

=== "Python"

    ```python
    from hotcoco.tracking import TrackingEval
    ```

=== "Rust"

    ```rust
    use hotcoco::tracking::{Benchmark, SequencePairs, TrackingEval};
    ```

The [tracking guide](../guide/tracking.md) covers what the metrics measure,
the ways to give an evaluator its videos, what each protocol cleans up, and what
is not covered yet. This page is the signatures and return shapes.

---

## `TrackingEval`

=== "Python"

    ```python
    TrackingEval(
        geometry: str = "box",
        *,
        protocol: str | None = None,
        clear_threshold: float = 0.5,
        identity_threshold: float = 0.5,
    )
    ```

    | Parameter | Description |
    |-----------|-------------|
    | `geometry` | What is compared: `"box"`, the only one so far. Another name raises `ValueError` |
    | `protocol` | `"mot15"`, `"mot16"`, `"mot17"`, or `"mot20"`, in any case: the MOTChallenge [clean-up](../guide/tracking.md#what-each-protocol-cleans-up) to apply. `None` evaluates every object. An unknown name raises `ValueError` |
    | `clear_threshold` | The IoU at which CLEAR counts a match, TrackEval's `THRESHOLD` option |
    | `identity_threshold` | The same for Identity. Either threshold outside 0 to 1 raises `ValueError` |

=== "Rust"

    ```rust
    TrackingEval::new(benchmark: Option<Benchmark>, clear_threshold: f64, identity_threshold: f64) -> Result<TrackingEval>
    "mot17".parse::<Benchmark>() -> Result<Benchmark>      // any case; Benchmark::Mot15, Mot16, Mot17, Mot20
    ```

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| [`update(gt, pred, *, sequence_id=None)`](#update) | `None` | Evaluate whole videos and keep their results |
| `merge(other)` | `None` | Add another evaluator's videos — the shards of a distributed run. `ValueError` if the two differ in protocol or thresholds, share a video, are the same evaluator, or numbered their videos for want of a `sequence_id` |
| `compute()` | `Report` | The run as a [`Report`](report.md); see [`compute()`](#compute) |
| `sequence_curves(name)` | `dict` | The per-threshold values of the video with that id; see [`sequence_curves()`](#sequence_curves). `KeyError` for a video not evaluated |
| `geometry`, `protocol`, `clear_threshold`, `identity_threshold` | | The configuration; `protocol` is the lower-case name or `None` |

`compute()` and `sequence_curves()` raise `RuntimeError` before any video is
added. An evaluator pickles; `pickle.loads(pickle.dumps(ev))` carries the
configuration and every video's result.

### `update`

=== "Python"

    ```python
    update(gt, pred, *, sequence_id=None) -> None
    ```

=== "Rust"

    ```rust
    fn update_sequences(&mut self, pairs: &SequencePairs) -> Result<usize>      // how many

    Dataset::sequence_pairs(&self, predictions: &Predictions) -> Result<SequencePairs>
    Dataset::sequence_pair(&self, position: usize, predictions: &Predictions) -> Result<SequencePairs>
    SequencePairs::from_frames(name: Option<String>, frames: &[(&Annotations, &Predictions)]) -> Result<SequencePairs>
    ```

!!! note "Preview"
    `update(gt, pred)` is new in 1.8 and might change before 2.0; see
    [Stability and versions](../getting-started/stability.md).

`gt` and `pred` are one of three things:

| `gt` | `pred` | Evaluates |
|---|---|---|
| A [`Dataset`](data.md#videos) with videos | A `Predictions` that names its images by `image_ids`, or by `sequence_ids` and `frame_ids` | Every video, in parallel. One without predictions counts: everything in it is missed |
| One [`Sequence`](data.md#sequence) of a dataset | A `Predictions` on that video alone, such as `pred.filter(sequence_ids=[seq.id])` | That video |
| A list with one item per frame, in order | A list of the same length | One video, whose id is `sequence_id` |

An item of a list is an `Annotations`, an `Image`, or a dict for the ground truth, and a
`Predictions` or a dict for the predictions. A dict holds arrays:

| Key | Value |
|-----|-------|
| `boxes` | Shape `(n, 4)`, `[x1, y1, x2, y2]` corners |
| `track_ids` | The track of each box, an `int` or a `str` |
| `labels` | Optional. MOTChallenge's class numbers, read under a protocol. Predictions without labels are pedestrians |
| `ignore` | Optional, ground truth only: whether a protocol leaves the object out |

Any other key is ignored. An array is a numpy array or anything `numpy.asarray`
reads, such as a CPU tensor. A frame without objects has empty arrays. `sequence_id` is
an `int` or a `str`. Without it the videos are numbered from 1 as they arrive, and one
evaluator takes either numbered videos or named ones: `RuntimeError` for a mix.

Arrays are read with the GIL held, and videos are evaluated without it. Nothing is kept
when `update` raises:

- `ValueError`, naming the video, for one already evaluated, a track twice in one frame,
  a box or a score that is not finite, a box whose far edge or area passes the largest
  float, an object without a box or a track, ground truth without labels under a
  protocol that reads them, and a label that breaks the protocol's rules.
- `ValueError` for a dataset without videos, a prediction on an image, a video, or a
  frame that `gt` does not have, and lists of different lengths.
- `TypeError` for a `Dataset` beside a list, and for an item of another kind.

### Earlier names

!!! warning "These go away in 2.0"
    The forms that take MOTChallenge rows and folders work through 1.x and give a
    `HotcocoDeprecationWarning`. [The list](../getting-started/stability.md#names-that-go-away-in-20)
    says what to use instead.

| Name | Returns | Description |
|--------|---------|-------------|
| `TrackingEval(benchmark="MOT17")`, `TrackingEval("MOT17")` | | The earlier name of `protocol`. `ev.benchmark` is the upper-case name or `None` |
| `update(name, gt, pred, *, num_frames)` | `None` | Evaluate one video of arrays. `gt` and `pred` are 2-D arrays of MOTChallenge rows, `frame, id, x, y, w, h, conf, class, visibility`, or lists of rows. Ground truth needs 8 columns with a protocol and 6 without; predictions need 6. Frames run from 1 to `num_frames`. `ValueError` for what `update` above refuses, and for too few columns, a frame outside `1..num_frames`, and a fractional or negative frame or id; `TypeError` for an array that is not 2-D |
| `update_folders(gt_folder, pred_folder, *, seqmap=None)` | `int` | Evaluate the videos of a benchmark in TrackEval's [layout](../guide/tracking.md#evaluate-a-motchallenge-folder); returns how many. They are those a TrackEval `seqmap` names after its header line, or every folder in `gt_folder` not starting with a dot. `FileNotFoundError` naming a missing folder or file |

### In Rust

`report()` returns the `EvalReport` that `compute()` wraps, and `Result` where
Python raises. `convert::{mot_to_dataset, mot_to_predictions}` read MOTChallenge
folders. `update(name, gt, gt_ncols, pred, pred_ncols, num_frames)` takes each side as
row-major `&[f64]` MOTChallenge rows; `update_folders` takes `&Path`s and an
`Option<&Path>` seqmap; `results()` returns
the combined `TrackingResult`, with `hota`, `clear`, `identity`, and `count`
fields (the `metrics::tracking` types `HotaResult`, `ClearResult`,
`IdentityResult`, and `CountResult`), which serializes flat under TrackEval's
names; `sequence_results()` returns a `&BTreeMap<String, TrackingResult>`;
`curves()` is the combined run's, and `TrackingResult::curves()` a video's;
and `summarize_lines()` is the printed tables.

### `compute()`

| Attribute | Contents |
|-----|----------|
| `metrics` | The combined run, TrackEval's `COMBINED_SEQ`: the 44 `METRIC_NAMES` values under TrackEval's field names, every one a float, counts included |
| `per_group` | A video's id, as text → its 44 values and `Frames`, its frame count |
| `per_class` | Empty: nothing is scored by class |
| `curves` | HOTA's per-threshold values for the combined run: `alphas`, then `HOTA`, `DetA`, `AssA`, `DetRe`, `DetPr`, `AssRe`, `AssPr`, `LocA`, `OWTA`, `HOTA_TP`, `HOTA_FN`, `HOTA_FP` |
| `params` | `protocol`, `clear_threshold`, `identity_threshold`, `n_sequences`, `num_alphas`, and `benchmark`, the protocol's earlier name |
| `provenance`, `deviations` | `"parity_verified"`, or `"extension"` with one entry when `protocol` is `None` and a ground-truth object is marked `ignore`, which TrackEval never evaluates |
| `print(report)` | TrackEval's HOTA, CLEAR, Identity, and Count tables: a row per video and a `COMBINED` row, scores in percent |

```python
report.metrics
# {"HOTA": 0.5257, "DetA": 0.8042, "AssA": 0.3463, ..., "MOTA": 0.5714, ...,
#  "IDSW": 2.0, ..., "IDF1": 0.6154, ..., "GT_IDs": 2.0}
```

Scores are fractions. `HOTA` through `OWTA` are the mean over the 19
localization thresholds, as TrackEval's summary takes them; `HOTA(0)`,
`LocA(0)`, and `HOTALocA(0)` are read at the first threshold, 0.05. `MOTP_sum`
is the summed IoU of CLEAR's matches, the numerator of `MOTP`. A float holds
every count exactly. `MOTA` and its kin can be negative, and stay numbers.

### `sequence_curves()`

```python
ev.sequence_curves("MOT17-02-FRCNN")
# {"alphas": [0.05, 0.1, 0.15000000000000002, ..., 0.9500000000000001],
#  "HOTA": [...], "DetA": [...], ..., "HOTA_TP": [...], "HOTA_FN": [...], "HOTA_FP": [...]}
```

19 values each, one per threshold, as lists. `alphas` are the thresholds exactly
as TrackEval builds them, a numpy range in steps of 0.05, so nine of them sit one
ulp above the decimal.

---

## `METRIC_NAMES`

```python
["HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA", "OWTA",
 "HOTA(0)", "LocA(0)", "HOTALocA(0)",
 "MOTA", "MOTP", "MODA", "CLR_Re", "CLR_Pr", "MTR", "PTR", "MLR", "sMOTA", "CLR_F1",
 "FP_per_frame", "MOTAL", "MOTP_sum",
 "CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "MT", "PT", "ML", "Frag", "CLR_Frames",
 "IDF1", "IDR", "IDP", "IDTP", "IDFN", "IDFP",
 "Dets", "GT_Dets", "IDs", "GT_IDs"]
```

TrackEval's field order, which its tables follow; `compute().metrics` holds the same keys.
In Rust, `tracking::METRIC_NAMES`.

---

## The layers underneath

The driver composes the shared layers, as the other families do.

| | Python | Rust |
|---|---|---|
| The assignment | [`primitives.lsap`](primitives.md#lsap) | `primitives::assign::lsap`, scipy's `linear_sum_assignment`, tie-breaking included |
| The numbers | — | `metrics::tracking::{HotaResult, ClearResult, IdentityResult, CountResult}`, each with `combine`; the counts `ClearCounts` and `IdentityCounts`; `association_scores`, `track_coverage`, `fragmentations`, `hota_alphas`, `mean_over_alphas` |

`HotaResult::from_counts` builds one sequence's HOTA from its per-threshold
counts, association scores, and summed similarity; `ClearCounts::scores` and
`IdentityCounts::scores` turn counts into CLEAR's and Identity's scores, and
`ClearResult::unmatched` is TrackEval's early-return row for a sequence with
no ground truth or no predictions.
