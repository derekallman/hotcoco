# Multi-object tracking

Multi-object tracking (MOT) evaluation scores two things at once: whether each
object was found in each frame, and whether it kept one identity from frame to
frame. Three metric families divide that up — **HOTA**, **CLEAR** (MOTA,
MOTP), and **Identity** (IDF1) — plus **TrackMAP** (`TrackAP`) for federated
video tracking — and the reference implementation published numbers come from is
[TrackEval](https://github.com/JonathonLuiten/TrackEval).
hotcoco computes them from MOTChallenge rows, MOTS RLE mask files, TAO/BURST
JSON files, in-memory folders, or [`Sequence`](../api/data.md#sequence) and
[`Dataset`](../api/data.md#dataset) objects, under TrackEval's field names, and
reports them in the same [`EvalReport`](results.md#the-evaluation-report) shape
as the other families.

This release covers MOTChallenge 2D boxes (`MOT15`, `MOT16`, `MOT17`, `MOT20`),
MOTS pixel masks (`MOTS`), TAO/BURST federated video tracking (`TAO` with
`geometry="box"` or `geometry="mask"`), and custom single-class or multi-class
runs over boxes or masks. [What is not covered yet](#what-is-not-covered-yet)
lists the rest.

## What the metrics measure

Boxes or masks are matched frame by frame by IoU, with an optimal assignment.

- **HOTA** is `√(DetA × AssA)`, computed at 19 localization thresholds from
  0.05 to 0.95 and averaged. **DetA** is detection accuracy,
  `TP / (TP + FN + FP)`; **AssA** is how well matched detections keep to one
  track pair over the whole sequence, so a tracker that finds every person but
  swaps identities scores high DetA and low AssA. **LocA** is the mean IoU of
  the matches.
- **MOTA** is `1 − (FN + FP + IDSW) / ground-truth objects` at IoU 0.5, so it
  counts each identity switch once and is dominated by detection errors.
  **MOTP** is the mean IoU of its matches. **sMOTA** (TrackEval's key for MOTS
  `sMOTSA`) replaces `TP` with the summed match IoU:
  `(MOTP_sum − FP − IDSW) / (TP + FN)`.
- **IDF1** is the F1 score of detections matched under one track-to-track
  assignment fixed for the whole sequence: a tracker gets credit only for the
  frames where it follows the ground-truth track it was assigned to.

`IDSW` (identity switches), `Frag` (fragmentations), `MT`, `PT`, and `ML`
(mostly tracked, partly tracked, and mostly lost ground-truth tracks) are the
counts beside them. Every name is TrackEval's, so a number reads the same here
as in a TrackEval printout.

## Evaluate arrays

Each `update` takes one sequence: the ground truth and the predictions as 2-D
arrays of MOTChallenge rows, one box per row, and the sequence's frame count.
The columns are `frame, id, x, y, w, h, conf, class, visibility`, the layout of
`gt.txt` and of a tracker's output file. Frames count from 1.

```python
import numpy as np
from hotcoco.tracking import TrackingEval

# frame, id, x, y, w, h, conf, class, visibility
gt = np.array([
    [1, 1, 10, 10, 20, 40, 1, 1, 1.0],
    [1, 2, 60, 10, 20, 40, 1, 1, 1.0],
    [2, 1, 12, 10, 20, 40, 1, 1, 1.0],
    [2, 2, 62, 10, 20, 40, 1, 1, 1.0],
    [3, 1, 14, 10, 20, 40, 1, 1, 1.0],
    [3, 2, 64, 10, 20, 40, 1, 1, 1.0],
    [4, 1, 16, 10, 20, 40, 1, 1, 1.0],
])
# frame, id, x, y, w, h, conf: the tracker swaps its two ids at frame 3
# and loses the first pedestrian at frame 4
pred = np.array([
    [1, 7, 11, 10, 20, 40, 0.9],
    [1, 8, 61, 11, 20, 40, 0.8],
    [2, 7, 13, 10, 20, 40, 0.9],
    [2, 8, 63, 10, 20, 40, 0.8],
    [3, 8, 14, 11, 20, 40, 0.9],
    [3, 7, 65, 10, 20, 40, 0.8],
])

ev = TrackingEval()                       # no benchmark: every row is evaluated as given
ev.update("walk-01", gt, pred, num_frames=4)
report = ev.compute()
print(report)
```

```
HOTA             HOTA     DetA     AssA    DetRe    DetPr    AssRe    AssPr     LocA     OWTA  HOTA(0)  LocA(0) HOTALocA(0)
walk-01        52.574   80.420   34.626   81.203   94.737   46.827   53.918   90.834   52.916   55.635   90.548      50.376
COMBINED       52.574   80.420   34.626   81.203   94.737   46.827   53.918   90.834   52.916   55.635   90.548      50.376

CLEAR            MOTA     MOTP     MODA   CLR_Re   CLR_Pr      MTR      PTR      MLR    sMOTA   CLR_TP   CLR_FN   CLR_FP     IDSW       MT       PT       ML     Frag
walk-01        57.143   90.548   85.714   85.714  100.000   50.000   50.000    0.000   49.041        6        1        0        2        1        1        0        0
COMBINED       57.143   90.548   85.714   85.714  100.000   50.000   50.000    0.000   49.041        6        1        0        2        1        1        0        0

Identity         IDF1      IDR      IDP     IDTP     IDFN     IDFP
walk-01        61.538   57.143   66.667        4        3        2
COMBINED       61.538   57.143   66.667        4        3        2

Count            Dets  GT_Dets      IDs   GT_IDs
walk-01             6        7        2        2
COMBINED            6        7        2        2
```

The swap shows where each family puts it: DetA stays at 80% because every box
but one was found, AssA drops to 35%, MOTA loses two identity switches, and
IDF1 credits only the frames before the swap.

`num_frames` is required because the rows cannot say it: a frame with no boxes
still counts toward `CLR_Frames` and `FP_per_frame`, and a row in a frame past
`num_frames` is an error. A sequence name can be added once. An empty array is
a side with no boxes.

Ground truth needs the first 8 columns when a benchmark is set, since column 8
is the class, and 6 without one. Predictions need 6; a prediction row with no
class column is a pedestrian. Any integer or float dtype is read, and so is a
list of rows.

!!! warning "A one-row file loads as a 1-D array"
    `np.loadtxt("gt.txt", delimiter=",")` returns a 1-D array for a file with
    one line, which `update` refuses with `TypeError`. Pass `ndmin=2`:
    `np.loadtxt(path, delimiter=",", ndmin=2)`.

## Evaluate a MOTChallenge folder

`update_folders` reads a benchmark laid out as TrackEval reads it and
evaluates its sequences in parallel:

```
data/gt/mot_challenge/MOT17-train/
├── MOT17-02-FRCNN/
│   ├── gt/gt.txt
│   └── seqinfo.ini             # [Sequence] … seqLength=600
├── MOT17-04-FRCNN/
│   ├── gt/gt.txt
│   └── seqinfo.ini
└── …
data/trackers/mot_challenge/MOT17-train/MyTracker/data/
├── MOT17-02-FRCNN.txt
├── MOT17-04-FRCNN.txt
└── …
```

```python
ev = TrackingEval("MOT17")
ev.update_folders(
    "data/gt/mot_challenge/MOT17-train",
    "data/trackers/mot_challenge/MOT17-train/MyTracker/data",
)
print(ev.compute())
```

Each folder in the ground-truth directory is a sequence, and its frame count
is the `seqLength` in its `seqinfo.ini`. To evaluate a subset, pass a
TrackEval seqmap — a header line, then one sequence name per line — as
`seqmap="seqmaps/MOT17-train.txt"`. A file is comma-separated, or
whitespace-separated on a line with no comma. A missing folder or file raises
`FileNotFoundError` naming it.

## Evaluate MOTS masks

MOTS uses TrackEval's `MOTSChallenge` layout — `{gt_folder}/{seq}/gt/gt.txt`
beside `{gt_folder}/{seq}/seqinfo.ini`, and `{pred_folder}/{seq}.txt` — with
space-delimited 6-column rows: `frame id class_id img_height img_width rle`.
There is no `conf` or `visibility` column; `rle` is a COCO compressed LEB128
RLE string.

`TrackingEval("MOTS")` defaults to `geometry="mask"` and evaluates through
either `update_folders` or [`hotcoco.io`](../api/io.md):

```python
from hotcoco import io
from hotcoco.tracking import TrackingEval

# Option 1: load into Dataset and Predictions first
gt = io.load_mots("data/gt/mots/MOTS-train")
pred = io.load_mots_predictions("data/trackers/mots/MyTracker/data", gt=gt)

ev = TrackingEval("MOTS")
ev.update_dataset(gt, pred)
report = ev.compute()

# Option 2: evaluate folders directly
ev_folders = TrackingEval("MOTS")
ev_folders.update_folders(
    "data/gt/mots/MOTS-train",
    "data/trackers/mots/MyTracker/data",
)
```

Both paths run the same checks and produce identical numbers. Pass
`geometry="box"` to `TrackingEval("MOTS", geometry="box")` to derive tight
bounding boxes from the masks with [`Masks.to_bboxes`](../api/data.md#masks);
that run marks `provenance` as `"extension"` because TrackEval's MOTS
benchmark evaluates pixel masks.

## Evaluate TAO and BURST JSON

TAO (bounding boxes) and BURST (RLE masks) use federated COCO-video JSON files
with `videos`, `images`, `categories`, and `annotations`. Load them through
[`hotcoco.io`](../api/io.md#load_tao) and pass the sequence-backed `Dataset`
and `Predictions` to `TrackingEval("TAO")`:

```python
from hotcoco import io
from hotcoco.tracking import TrackingEval

gt = io.load_tao("tao_val.json")
pred = io.load_tao_predictions("tao_predictions.json", gt=gt)

# TAO bounding boxes (default geometry="box")
ev = TrackingEval("TAO")
ev.update_dataset(gt, pred)
report = ev.compute()
report.metrics["TrackAP"]

# BURST pixel masks
ev_mask = TrackingEval("TAO", geometry="mask")
ev_mask.update_dataset(gt, pred)
mask_report = ev_mask.compute()
```

`TrackingEval("TAO")` rejects array `update()` and folder `update_folders()`
with `ValueError`; feed sequences via `update_dataset` or `update_sequence`
(combined with `merge()`). For in-memory construction, pass
`neg_category_ids` and `not_exhaustive_category_ids` to
[`Sequence`](../api/data.md#sequence).

`report.metrics` adds `TrackAP`, `TrackAP50`, and `TrackAP75` — and when
classes carry `"r"`, `"c"`, or `"f"` frequency buckets, `TrackAPr`, `TrackAPc`,
and `TrackAPf` derived from TrackEval's per-class `AP_all`. `report.provenance`
is `"parity_verified"` for both box and mask geometry.

Key TrackEval TAO details matched by hotcoco:

- **Per-image detection cap.** Keeps the top `MAX_DETECTIONS = 300` detections
  per frame by score before building tracks.
- **Federated class handling.** Uses each video's `neg_category_ids` and
  `not_exhaustive_category_ids` during evaluation.
- **Empty ground-truth frames.** Frames with no ground-truth boxes or masks for
  a class are dropped from HOTA, CLEAR, and Identity, and kept for TrackMAP.
- **Frame count aggregation.** `CLR_Frames` is summed across classes, matching
  TrackEval's TAO combined output.
- **TrackMAP precision.** Matches TrackEval's `np.spacing(1)` precision epsilon.
- **Per-track validation.** Duplicate `track_id` values within one frame and
  missing prediction scores raise `ValueError`.

## Evaluate YouTube-VIS JSON

YouTube-VIS evaluates video-level instance segmentation masks (default
`geometry="mask"`) and bounding boxes (`geometry="box"`). Load the JSON files
through [`hotcoco.io`](../api/io.md#load_ytvis) and pass the sequence-backed
`Dataset` and `Predictions` to `TrackingEval("YouTubeVIS")`:

```python
from hotcoco import io
from hotcoco.tracking import TrackingEval

gt = io.load_ytvis("ytvis_train.json")
pred = io.load_ytvis_predictions("ytvis_predictions.json", gt=gt)

# YouTube-VIS masks (default geometry="mask")
ev = TrackingEval("YouTubeVIS")
ev.update_dataset(gt, pred)
report = ev.compute()
report.metrics["TrackAP"]

# Box geometry (when annotations and predictions carry bboxes)
ev_box = TrackingEval("YouTubeVIS", geometry="box")
ev_box.update_dataset(gt, pred)
box_report = ev_box.compute()
```

`TrackingEval("YouTubeVIS")` rejects array `update()` and folder
`update_folders()` with `ValueError`; feed sequences via `update_dataset` or
`update_sequence` (combined with `merge()`).

`report.metrics` adds `TrackAP`, `TrackAP50`, `TrackAP75`, `TrackAPs`,
`TrackAPm`, `TrackAPl`, `TrackAR1`, and `TrackAR10` (`None` when uncomputed;
omitted from `per_class`), and `report.provenance` is `"parity_verified"` for
both mask and box geometry. Key TrackEval YouTube-VIS rules matched by hotcoco:

- **All categories and frames evaluated.** Unlike TAO, every category in
  `categories` is evaluated (empty GT classes score `HOTA = 0.0` and omit
  `TrackMAP` entries in `per_class`) and frames with no ground truth are kept
  for HOTA, CLEAR, and Identity.
- **`TrackMAP` configuration.** Disables time ranges
  (`USE_TIME_RANGES = False`), uses COCO area ranges (`[0, 32²]`, `[32², 96²]`,
  `[96², 1e5²]`), caps `MAX_DETECTIONS` at `0` for AP, `1` for `TrackAR1`, and
  `10` for `TrackAR10`, and treats `iscrowd = 1` GT tracks as 1-to-1 ignore
  regions in `TrackMAP`.
- **1-based prediction track IDs (deliberate difference from TrackEval).**
  TrackEval initializes `global_tid_counter = 0`, which lets prediction track
  `0` double-match in `TrackMAP`. `hotcoco.io.load_ytvis_predictions` assigns
  1-based track IDs so that bug cannot occur.

## Evaluate `Sequence` and `Dataset` objects

For in-memory masks or boxes, build a [`Sequence`](../api/data.md#sequence)
from [`Annotations`](../api/data.md#annotations) carrying `track_ids` and
`frame_ids` (1-based `1..=num_frames`), and pass it to `update_sequence` or
combine sequences with `Dataset.from_sequences` for parallel evaluation with
`update_dataset`:

```python
import numpy as np
from hotcoco import Annotations, Dataset, Masks, Predictions, Sequence
from hotcoco.tracking import TrackingEval

gt_anns = Annotations(
    labels=[2, 2],
    masks=Masks.from_rle_strings(["...", "..."], [(480, 640), (480, 640)]),
    track_ids=[1, 1],
    frame_ids=[1, 2],
)
seq = Sequence(
    gt_anns,
    name="seq-01",
    num_frames=2,
    classes=[{"id": 2, "name": "pedestrian"}],
)
gt = Dataset.from_sequences([seq])

pred = Predictions(
    labels=[2, 2],
    masks=...,
    track_ids=[7, 7],
    frame_ids=[1, 2],
    image_ids=[img.id for img in seq.frames],
)

ev = TrackingEval(geometry="mask")
ev.update_dataset(gt, pred)
report = ev.compute()
report.per_class["pedestrian"]["HOTA"]
```

Predictions passed to `update_dataset` route to sequences by
`(sequence_names, frame_ids)` when both columns are present (rows for
sequences absent from `gt` are ignored, matching `update_folders`), or by
`image_ids` mapped through each sequence's frames. `update_dataset` is
atomic: if any sequence fails validation, nothing is kept.

When `benchmark=None` and ground truth has multiple non-crowd classes,
`TrackingEval` evaluates every class separately and fills `report.per_class`.
Because TrackEval evaluates each class independently
(`should_classes_combine=False`), multi-class runs macro-average rate and score
metrics across classes in `report.metrics`, `report.per_group`, and
`report.curves` (while summing object and ID counts) under `"extension"`
provenance.

The evaluated classes are the ones in the sequences' class lists. A sequence
without a list adds the classes it has ordinary (non-crowd) ground truth for. A
prediction of a class that is evaluated is a false positive in every sequence,
including one with no ground truth of that class. The order in which you add
sequences does not change the result.

- **A listed class with no rows counts in the average**, with scores of 0, as
  in TrackEval's class average over a whole run. `report.per_group` averages
  each sequence the same way. List only the classes you want averaged.
- **An ignore row (`crowd=True`) covers its own class** if the sequence's list
  has that class, or, with no list, if the sequence has ordinary ground truth of
  it. Otherwise it covers every class. To make a label such as MOTS class 10 an
  ignore region for every class, leave it out of `classes`.

## What each benchmark setting cleans up

MOTChallenge and MOTS evaluate pedestrians only, and their ground truth carries
rows that are not meant to be scored. A `benchmark` applies TrackEval's
clean-up for that benchmark before matching:

| `benchmark` | Ground truth evaluated | Predictions removed | Errors |
|---|---|---|---|
| `None` (the default) | every non-crowd row per class | none | none from the class column; mask runs require non-overlapping, same-size masks per frame |
| `"MOT15"` | rows whose `conf` is not 0 | none | a prediction class above 1 |
| `"MOT16"`, `"MOT17"` | rows whose `conf` is not 0 and whose class is 1, pedestrian | a prediction matched to a distractor: a person on a vehicle (2), a static person (7), a distractor (8), or a reflection (12) | a prediction class above 1; a ground-truth class outside 1 to 13 in a frame with predictions |
| `"MOT20"` | as MOT17 | as MOT17, and a prediction matched to a non-motorized vehicle (6) | as MOT17 |
| `"MOTS"` | class 2 (`pedestrian`); class 10 (`ignore`) masks merge per frame into an ignore region | unmatched predictions with `IoA > 0.5` against the merged ignore region | overlapping masks in any frame (same class, cross-class, or ground truth overlapping ignore), duplicate `track_id` across non-ignore classes in one frame, mismatched mask sizes in one frame, invalid RLE counts, or frames outside `1..num_frames` |
| `"TAO"` | federated per-video classes using `neg_category_ids` and `not_exhaustive_category_ids` (defaulting to `[]` when omitted); GT-empty frames dropped for HOTA/CLEAR/Identity and kept for TrackMAP | detections beyond top `300` per frame by score | missing prediction score, duplicate `track_id` in one frame, invalid masks, or array/folder `update()` / `update_folders()` calls |

`conf` is truncated toward zero first, as TrackEval reads it, so `0.5` also
means "do not evaluate". In a [`Sequence`](../api/data.md#sequence), `crowd=True`
says the same for `"MOT15"` to `"MOT20"`; the row still needs a `track_id`. A prediction on a "do not evaluate" pedestrian stays,
as a false positive. The match to a distractor is an optimal assignment at IoU
0.5 over every ground-truth row in the frame, whatever its class.

Use `None` for a dataset of your own. On MOTChallenge array inputs, it is
TrackEval with its clean-up off, with two differences on input TrackEval
refuses: ground truth may have 6 columns, and a prediction class above 1 is
not an error. TrackEval with its clean-up off still drops ground truth whose
`conf` is 0; `None` evaluates those rows, so drop them first to compare with
that setting. A run that kept one says so: the report's `deviations` has an
entry, `compute()` warns, and its provenance is `"extension"`.

Under `"MOTS"`, ignore-region merging, mask disjointness, and per-frame
unique-id checks run across **all raw rows before filtering to class `2`**. Two
overlapping ignore regions (`class_id == 10`, which can carry `-1` or shared ids)
are valid and merge into one mask, while two overlapping detections of
different classes or a detection overlapping the ignore region raise
`ValueError`. Unmatched predictions are suppressed only when `IoA > 0.5`
strictly: an unmatched prediction with `IoA == 0.5` stays as a false positive,
a matched prediction touching an ignore region stays, and a tracker id whose
only detections are suppressed no longer counts toward `IDs`.

Unlike TrackEval (which decodes single-mask RLEs lazily and raises an
`AssertionError` when masks in the same frame differ in size and overlap),
hotcoco validates compressed LEB128 RLE counts upfront and raises `ValueError`
for malformed RLEs or mismatched mask dimensions within a frame.

Under every setting, predictions may have 6 columns, where TrackEval needs 7,
and malformed rows raise `ValueError`, naming the sequence, where TrackEval
truncates them or crashes: a fractional or negative frame or id, NaN in a box
or a confidence, a box whose far edge or area passes the largest float, or an
unknown benchmark name. A box TrackEval would score is refused too: one that is
not finite, or reaches past the largest float, scores IoU 0 there against an
ordinary box, and TrackEval raises only on the NaN IoU two of them make. A frame outside
`1..num_frames` and the same track id twice in one frame are `ValueError`s
too, as they are errors in TrackEval.

## The report

```python
report = ev.compute()
report.metrics                      # the combined run: {"HOTA": 0.5257, "MOTA": 0.5714, "IDF1": 0.6154, "IDSW": 2.0, ...}
report.per_group["walk-01"]         # the same 44 fields for one sequence, plus "Frames"
report.per_class                    # per-class 44 fields for MOTS and Sequence/Dataset runs
report.curves                       # {"alphas": array([0.05, ..., 0.95]), "HOTA": array([...]), ...}
ev.sequence_curves("walk-01")       # one sequence's curves
report.provenance                   # "parity_verified"
```

`compute()` returns a [`Report`](../api/report.md), the result every family
returns. Its `metrics` are TrackEval's `COMBINED_SEQ` row under TrackEval's
field names: counts summed over sequences, and scores combined as TrackEval
combines them — recomputed from the summed counts, with `AssA`, `AssRe`,
`AssPr`, and `LocA` weighted by each sequence's true positives. The HOTA family
is the mean over the 19 thresholds, as TrackEval's summary prints it; `curves`
has the value at each threshold. Scores are fractions, and every value is a
float, counts included.

A sequence with no ground truth, or no predictions, left after clean-up gets
TrackEval's early-return row: every CLEAR score is 0, `MLR` is 1, `CLR_Frames`
is 0, and `LocA` is 1. The combined row recomputes from the counts, so it does
not inherit those values.

### Distributed runs

Each sequence is evaluated when it is added, and only its result is kept. An
evaluator pickles, and two evaluators over different sequences merge into the
result of one evaluator over all of them, multi-class runs included:

```python
a, b = TrackingEval("MOT17"), TrackingEval("MOT17")
a.update_folders(gt_root, pred_root, seqmap="half-a.txt")      # on one machine
b.update_folders(gt_root, pred_root, seqmap="half-b.txt")      # on another, pickled back
a.merge(b)                          # ValueError on a different benchmark, geometry, or threshold, or a shared sequence
a.compute()
```

## What is not covered yet

The tracking family covers MOTChallenge 2D boxes, MOTS pixel masks,
TAO/BURST federated video tracking, and YouTube-VIS (loader-only —
`Dataset.save()` and `Predictions.save()` warn and omit tracking metadata). Not
in it yet:

- **KITTI (`KittiMOTS` 0-based frames), BDD100K, and the other TrackEval
  datasets**, each of which has its own clean-up rules.
- **VACE, IDEucl, and J&F.**

The [roadmap](https://github.com/derekallman/hotcoco/blob/main/ROADMAP.md)
has what comes next.

## Verification

Every field TrackEval's HOTA, CLEAR, Identity, Count, and TrackMAP metrics
report — per threshold, per sequence, and combined — is compared with
TrackEval's own output on synthetic MOTChallenge box sequences, MOTS mask
sequences, TAO/BURST video sequences, and YouTube-VIS mask/box sequences built
to exercise each rule on this page, and every number matches to the bit. There
is no run on real MOT17, MOTSChallenge, TAO/BURST, or YouTube-VIS data yet.
[Tracking parity](../benchmarks.md#tracking) has what is compared and how.
