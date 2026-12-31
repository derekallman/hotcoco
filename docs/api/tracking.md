# tracking

Multi-object tracking — HOTA, CLEAR (MOTA, MOTP, `sMOTA`), Identity (IDF1),
and TrackMAP (`TrackAP`) — against TrackEval, on MOTChallenge 2D boxes, MOTS
pixel masks, TAO/BURST federated video tracking, and YouTube-VIS.

=== "Python"

    ```python
    from hotcoco.tracking import TrackingEval
    ```

=== "Rust"

    ```rust
    use hotcoco::tracking::{Benchmark, TrackingEval, TrackingGeometry};
    ```

The [tracking guide](../guide/tracking.md) covers what the metrics measure,
the input forms (arrays, folders, [`Sequence`](data.md#sequence),
[`Dataset`](data.md#dataset), and [`hotcoco.io`](io.md) loaders), what each
benchmark cleans up, and what is not covered yet. This page is the signatures
and return shapes.

---

## `TrackingEval`

=== "Python"

    ```python
    TrackingEval(
        benchmark: str | None = None,
        *,
        geometry: str | None = None,
        clear_threshold: float = 0.5,
        identity_threshold: float = 0.5,
    )
    ```

    | Parameter | Description |
    |-----------|-------------|
    | `benchmark` | `"MOT15"`, `"MOT16"`, `"MOT17"`, `"MOT20"`, `"MOTS"`, `"TAO"`, or `"YouTubeVIS"`, in any case: the TrackEval clean-up to apply. `None` evaluates every row or class as given. An unknown name raises `ValueError` |
    | `geometry` | Matching geometry: `"box"` (or `"bbox"`) or `"mask"` (or `"segm"`), in any case. `None` chooses `"mask"` for `"MOTS"` and `"YouTubeVIS"`, and `"box"` otherwise (including `"TAO"`, which accepts `"mask"` for BURST). An unknown name raises `ValueError` |
    | `clear_threshold` | The IoU at which CLEAR counts a match, TrackEval's `THRESHOLD` option |
    | `identity_threshold` | The same for Identity. Either threshold outside 0 to 1 raises `ValueError` |

=== "Rust"

    ```rust
    TrackingEval::new(benchmark: Option<Benchmark>, clear_threshold: f64, identity_threshold: f64) -> Result<TrackingEval>
    TrackingEval::with_geometry(benchmark: Option<Benchmark>, geometry: TrackingGeometry, clear_threshold: f64, identity_threshold: f64) -> Result<TrackingEval>
    "YouTubeVIS".parse::<Benchmark>() -> Result<Benchmark>           // any case; Mot15..Mot20, Mots, Tao, YouTubeVis
    "mask".parse::<TrackingGeometry>() -> Result<TrackingGeometry>   // any case; Box or Mask
    ```

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `update(name, gt, pred, *, num_frames)` | `None` | Evaluate one sequence and keep its result. `gt` and `pred` are 2-D arrays of MOTChallenge rows, `frame, id, x, y, w, h, conf, class, visibility`, as a numpy array of any integer or float dtype or a list of rows. Ground truth needs 8 columns with a benchmark and 6 without; predictions need 6. Frames run from 1 to `num_frames`. The rows are copied and evaluated without the GIL. `ValueError`, naming the sequence, when `geometry="mask"`, `benchmark="MOTS"`, `benchmark="TAO"`, or `benchmark="YouTubeVIS"`, on a name already evaluated, too few columns, a frame outside `1..num_frames`, a `num_frames` too large to index, a fractional or negative frame or id, a box or confidence that is not finite, a box whose far edge or area passes the largest float, a track id twice in one frame, or a benchmark's class rule; nothing is kept then. `TypeError` for an array that is not 2-D |
| `update_folders(gt_folder, pred_folder, *, seqmap=None)` | `int` | Evaluate every sequence of a benchmark in TrackEval's layout, in parallel; returns how many. Sequence `s` is `{gt_folder}/{s}/gt/gt.txt` with the `seqLength` of `{gt_folder}/{s}/seqinfo.ini`, against `{pred_folder}/{s}.txt`. For `"MOTS"`, reads space-delimited 6-column RLE mask files (`frame id class_id h w rle`); `geometry="mask"` requires `benchmark="MOTS"` (MOT15–20 folders hold boxes only), and `"MOTS"` with `geometry="box"` evaluates boxes derived via [`Masks.to_bboxes`](data.md#masks). `"TAO"` and `"YouTubeVIS"` raise `ValueError` (use [`io.load_tao`](io.md#load_tao) or [`io.load_ytvis`](io.md#load_ytvis) with `update_dataset` or `update_sequence`). The sequences are those `seqmap` names after its header line, or every folder in `gt_folder` not starting with a dot. `FileNotFoundError` naming a missing folder or file; `ValueError` for a line that is not numbers, invalid RLE counts, overlapping or mismatched-size masks in MOTS, a `seqinfo.ini` with no `seqLength`, a sequence already evaluated, or anything `update` refuses. Nothing is kept then |
| `update_sequence(gt, pred)` | `None` | Evaluate one [`Sequence`](data.md#sequence) against [`Predictions`](data.md#predictions), without the GIL. Predictions match `gt` by `frame_ids` (`1..=gt.num_frames`) or `image_ids` mapped via `gt.frames`; if `pred.sequence_names` is present, every entry must equal `gt.name`, and if `pred.sequence_ids` is present, it is validated unconditionally (unsigned integers, no missing entries) and every entry must equal `gt.id`, even alongside `sequence_names`. `TypeError` for wrong argument types; `ValueError` for an already-evaluated sequence, missing geometry or tracking columns, or frame, mask, or track validation failures. Nothing is kept then |
| `update_dataset(gt, pred)` | `None` | Evaluate every sequence in a sequence-backed [`Dataset`](data.md#dataset) in parallel, without the GIL. Atomic: either every sequence commits or none does. Predictions route by `(sequence_names, frame_ids)` (rows whose sequence name is absent from `gt` are ignored), by `image_ids`, or by `(sequence_ids, frame_ids)` (rows whose sequence id is absent from `gt` are ignored). Whenever `sequence_ids` is present alongside `sequence_names` or `image_ids`, every routed entry is cross-checked against the resolved sequence's `id`. `TypeError` for wrong argument types; `ValueError` when `gt.sequences` is empty, a sequence was already evaluated, routing columns are missing or inconsistent, or any sequence fails validation |
| `merge(other)` | `None` | Add another evaluator's sequences — the shards of a distributed run. The result is that of one evaluator over all of the sequences, multi-class runs included. `ValueError` if the two differ in benchmark, geometry, or thresholds, share a sequence, or are the same evaluator |
| `compute()` | `Report` | The run as a [`Report`](report.md); see [`compute()`](#compute) |
| `sequence_curves(name)` | `dict` | The per-threshold values of the sequence named (macro-averaged across classes on multi-class runs); see [`sequence_curves()`](#sequence_curves). `KeyError` for a sequence not evaluated |
| `benchmark`, `geometry`, `clear_threshold`, `identity_threshold` | | The configuration; `benchmark` is the upper-case name or `None`, and `geometry` is `"box"` or `"mask"` |

`compute()` and `sequence_curves()` raise `RuntimeError` before any sequence is
added. An evaluator pickles; `pickle.loads(pickle.dumps(ev))` carries the
configuration and every sequence's result.

In Rust, `report()` returns the `EvalReport` that `compute()` wraps, and
`Result` where Python raises. `update` takes each side as a row-major `&[f64]`
with its column count, `update(name, gt, gt_ncols, pred, pred_ncols, num_frames)`;
`update_folders` takes `&Path`s and an `Option<&Path>` seqmap; `update_sequence`
takes `&Sequence` and `&Predictions`; `update_dataset` takes `&Dataset` and
`&Predictions`; `has_sequence(name)` checks whether a sequence was evaluated;
`results()` returns the combined `TrackingResult` for single-class runs (with
`hota`, `clear`, `identity`, and `count` fields — the `metrics::tracking` types
`HotaResult`, `ClearResult`, `IdentityResult`, and `CountResult` — and returns
`Error::InvalidState` on multi-class runs); `per_class_results()` returns
`BTreeMap<u64, (String, TrackingResult)>` across single- and multi-class runs;
`sequence_results()` returns `&BTreeMap<String, TrackingResult>`; `curves()` is
the combined run's for single-class runs, and `TrackingResult::curves()` a
sequence's; and `summarize_lines()` is the printed tables.

### `compute()`

| Attribute | Contents |
|-----|----------|
| `metrics` | The combined run: for single-class runs, TrackEval's `COMBINED_SEQ` (the 44 `METRIC_NAMES` values, every one a float, counts included). For multi-class runs, rate and score metrics are macro-averaged across classes, object and ID counts are summed across classes, and `CLR_Frames` holds the combined frame count (summed across classes for `"TAO"` and `"YouTubeVIS"`). `"TAO"` adds `TrackAP`, `TrackAP50`, `TrackAP75`, and — when classes carry `"r"`, `"c"`, or `"f"` frequency buckets — `TrackAPr`, `TrackAPc`, and `TrackAPf`. `"YouTubeVIS"` adds `TrackAP`, `TrackAP50`, `TrackAP75`, `TrackAPs`, `TrackAPm`, `TrackAPl`, `TrackAR1`, and `TrackAR10` (`None` when uncomputed) |
| `per_group` | Sequence name → its 44 values and `Frames`, its frame count (macro-averaged rates and summed object/ID counts across all classes on multi-class runs) |
| `per_class` | Empty for array `update()` and MOT15–20 folder runs; class name → its combined 44 values for `"MOTS"` (`"pedestrian"`) and `update_sequence` / `update_dataset` runs (plus computed `TrackAP`, `TrackAP50`, and `TrackAP75` for `"TAO"`, and computed `TrackAPs`, `TrackAPm`, `TrackAPl`, `TrackAR1`, and `TrackAR10` for `"YouTubeVIS"`; uncomputed keys are omitted). Duplicate class display names are disambiguated as `"{name} (id={id})"` with a `DatasetWarning` |
| `curves` | HOTA's per-threshold values for the combined run: `alphas`, then `HOTA`, `DetA`, `AssA`, `DetRe`, `DetPr`, `AssRe`, `AssPr`, `LocA`, `OWTA`, `HOTA_TP`, `HOTA_FN`, `HOTA_FP` (macro-averaged rates and summed counts across classes on multi-class runs) |
| `params` | `benchmark`, `clear_threshold`, `identity_threshold`, `n_sequences`, `num_alphas`, plus `geometry` (when `"mask"`, `"MOTS"`, `"YouTubeVIS"`, or multi-class) and `n_classes` (on multi-class runs) |
| `provenance`, `deviations` | `"parity_verified"` (including `"TAO"` and `"YouTubeVIS"` with `geometry="box"` or `geometry="mask"`), or `"extension"` with one entry per deviation: `benchmark` is `None` with `conf == 0` ground-truth rows, `"MOTS"` run with `geometry="box"`, `"MOT15"`–`"MOT20"` run with `geometry="mask"`, or non-TAO/non-YouTubeVIS multi-class aggregation (where TrackEval evaluates each class independently) |
| `print(report)` | TrackEval's HOTA, CLEAR, Identity, and Count tables: a row per sequence and a `COMBINED` row, scores in percent. Multi-class runs emit one `[class_name]` block per class. `"TAO"` and `"YouTubeVIS"` append a `TrackMAP` block with the run's `TrackAP*`/`TrackAR*` values |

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
`"sMOTA"` is TrackEval's key for MOTS `sMOTSA` (`(MOTP_sum - CLR_FP - IDSW) / (CLR_TP + CLR_FN)`).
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
