# Multi-object tracking

Multi-object tracking (MOT) evaluation scores two things at once: whether each
object was found in each frame, and whether it kept one identity from frame to
frame. Three metric families divide that up — **HOTA**, **CLEAR** (MOTA,
MOTP), and **Identity** (IDF1) — and the reference implementation published
numbers come from is [TrackEval](https://github.com/JonathonLuiten/TrackEval).
hotcoco computes all three under TrackEval's field names, from a video dataset,
from a loop over your own videos, or from MOTChallenge folders, and returns the
[`Report`](../api/report.md) every family returns.

This release covers 2D boxes. [What is not covered
yet](#what-is-not-covered-yet) lists the rest.

!!! note "Preview"
    `update(gt, pred)`, `Dataset.from_mot`, and the video parts of `Dataset` are new
    in 1.8. Names, arguments, and return shapes might change before 2.0; see
    [Stability and versions](../getting-started/stability.md).

## What the metrics measure

Boxes are matched frame by frame by IoU, with an optimal assignment.

- **HOTA** is `√(DetA × AssA)`, computed at 19 localization thresholds from
  0.05 to 0.95 and averaged. **DetA** is detection accuracy,
  `TP / (TP + FN + FP)`; **AssA** is how well matched boxes keep to one
  track pair over the whole sequence, so a tracker that finds every person but
  swaps identities scores high DetA and low AssA. **LocA** is the mean IoU of
  the matches.
- **MOTA** is `1 − (FN + FP + IDSW) / ground-truth boxes` at IoU 0.5, so it
  counts each identity switch once and is dominated by detection errors.
  **MOTP** is the mean IoU of its matches.
- **IDF1** is the F1 score of boxes matched under one track-to-track
  assignment fixed for the whole sequence: a tracker gets credit only for the
  frames where it follows the ground-truth track it was assigned to.

`IDSW` (identity switches), `Frag` (fragmentations), `MT`, `PT`, and `ML`
(mostly tracked, partly tracked, and mostly lost ground-truth tracks) are the
counts beside them. Every name is TrackEval's, so a number reads the same here
as in a TrackEval printout.

## Evaluate in a loop

Give `update` one video at a time: a list with the ground truth of each frame, a list
with the tracker's output for each frame, and the video's id. An item is a dict of
arrays, with `boxes` as `[x1, y1, x2, y2]` corners and a track id for each box.

```python
from hotcoco.tracking import TrackingEval

# Four frames of two pedestrians.
targets = [
    {"boxes": [[10, 10, 30, 50], [60, 10, 80, 50]], "track_ids": [1, 2]},
    {"boxes": [[12, 10, 32, 50], [62, 10, 82, 50]], "track_ids": [1, 2]},
    {"boxes": [[14, 10, 34, 50], [64, 10, 84, 50]], "track_ids": [1, 2]},
    {"boxes": [[16, 10, 36, 50]], "track_ids": [1]},
]
# The tracker swaps its two ids at the third frame and finds nothing in the fourth.
outputs = [
    {"boxes": [[11, 10, 31, 50], [61, 11, 81, 51]], "track_ids": [7, 8]},
    {"boxes": [[13, 10, 33, 50], [63, 10, 83, 50]], "track_ids": [7, 8]},
    {"boxes": [[14, 11, 34, 51], [65, 10, 85, 50]], "track_ids": [8, 7]},
    {"boxes": [], "track_ids": []},
]

ev = TrackingEval()
ev.update(targets, outputs, sequence_id="walk-01")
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

The two lists have one item for every frame, in order. A frame with no boxes is an
item too, because it still counts toward `CLR_Frames` and `FP_per_frame`. A track id is
a number or a string, and means something only within its video. An array can be a CPU
tensor, and any other key of a dict, such as a tracker's `scores`, does no harm.
[`update`](../api/tracking.md#update) lists the keys.

A video can be added once. Without a `sequence_id`, the videos are numbered from 1 as
they arrive.

## Evaluate a video dataset

A COCO file whose images are the frames of videos loads as a [`Dataset`](../api/data.md)
with [`sequences`](../api/data.md#sequence). It has a `videos` list, a `video_id` and a
`frame_index` on every image, and a `track_id` on every annotation, as TAO's files do.

```python
from hotcoco import Dataset, Predictions

gt = Dataset.load("video_annotations.json")
for seq in gt.sequences:
    print(seq.id, len(seq), seq.frame_rate)    # each video, and how many frames it has
```

Give the evaluator the whole dataset and the predictions on it. A prediction names its
frame by the video's id and the frame's number:

```python
pred = Predictions(
    xyxy=boxes,                  # shape (n, 4), over every frame of every video
    track_ids=track_ids,
    sequence_ids=video_ids,      # the video's id in the file
    frame_ids=frame_numbers,     # the frame_index of the image
)

ev = TrackingEval()
ev.update(gt, pred)              # the videos run in parallel
report = ev.compute()
```

Predictions can also name each image by `image_ids`, as in detection, and come from a
results file with a `track_id` on every record. A video without predictions stays in the
evaluation: everything in it is missed. A prediction on a video or a frame that the
ground truth does not have raises `ValueError`.

!!! warning "A file that numbers its frames under another key"
    hotcoco reads a frame's number from `frame_index` alone. A file without one, such as
    the MOT17 file that ByteTrack writes, which has `frame_id`, has its frames numbered
    from 0 in the order of the file. Name the frames by `image_ids` there.

To evaluate some of the videos, filter both sides:

```python
some = [seq.id for seq in gt.sequences[:10]]
ev = TrackingEval()
ev.update(gt.filter(sequence_ids=some), pred.filter(sequence_ids=some))
```

## Evaluate a MOTChallenge folder

`Dataset.from_mot` and `Predictions.from_mot` read a benchmark laid out as TrackEval
reads it:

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
gt = Dataset.from_mot("data/gt/mot_challenge/MOT17-train")
pred = Predictions.from_mot("data/trackers/mot_challenge/MOT17-train/MyTracker/data")

ev = TrackingEval(protocol="mot17")
ev.update(gt, pred)
print(ev.compute())
```

Each folder in the ground-truth directory is a video, and its id is the folder's name.
Its frame count is the `seqLength` in its `seqinfo.ini`. The ground truth is read once
for any number of trackers, and `gt.save()` writes it as a COCO file with videos.
[MOTChallenge](../api/data.md#motchallenge) has what is read from each column.

A results folder can have files for videos the ground truth does not have, such as the
test half of a benchmark. Leave them out first:

```python
pred = pred.filter(sequence_ids=[seq.id for seq in gt.sequences])
```

## What each protocol cleans up

MOTChallenge evaluates pedestrians only, and its ground truth has objects that are
not meant to be scored. A `protocol` applies TrackEval's clean-up for that benchmark
before matching. The labels are MOTChallenge's class numbers, 1 the pedestrian:

| `protocol` | Ground truth evaluated | Predictions removed | Errors |
|---|---|---|---|
| `None` (the default) | every object | none | none from the labels, which are not read |
| `"mot15"` | objects not marked `ignore` | none | a prediction label above 1 |
| `"mot16"`, `"mot17"` | pedestrians not marked `ignore` | a prediction matched to a distractor: a person on a vehicle (2), a static person (7), a distractor (8), or a reflection (12) | a prediction label above 1; a ground-truth label outside 1 to 13 in a frame with predictions |
| `"mot20"` | as MOT17 | as MOT17, and a prediction matched to a non-motorized vehicle (6) | as MOT17 |

`ignore` is the `conf` column of a `gt.txt`: 0 means "do not evaluate". A prediction on
a pedestrian marked `ignore` stays, as a false positive. The match to a distractor is an
optimal assignment at IoU 0.5 over every ground-truth object in the frame, whatever its
label. Predictions without labels are pedestrians.

Give no protocol for a dataset of your own. It is TrackEval with its clean-up off,
with two differences on input TrackEval refuses: ground truth may have no labels, and a
prediction label above 1 is not an error. TrackEval with its clean-up off still drops
ground truth marked "do not evaluate". hotcoco evaluates it, so drop it first to compare
with that setting: `gt.filter(lambda a: ~a.ignore)`. A run that kept such an object says
so: the report's `deviations` has an entry, `compute()` warns, and its provenance is
`"extension"`.

Under every setting, malformed input raises `ValueError`, naming the video, where
TrackEval truncates it or crashes: a fractional or negative frame or id, NaN in a box or
a confidence, or a box whose far edge or area passes the largest float. A box TrackEval
would score is refused too: one that is not finite, or reaches past the largest float,
scores IoU 0 there against an ordinary box, and TrackEval raises only on the NaN IoU two
of them make. A frame past the end of its video and the same track id twice in one frame
are `ValueError`s too, as they are errors in TrackEval.

## The report

For the run in [Evaluate in a loop](#evaluate-in-a-loop):

```python
report = ev.compute()
report.metrics                      # the combined run: {"HOTA": 0.5257, "MOTA": 0.5714, "IDF1": 0.6154, "IDSW": 2.0, ...}
report.per_group["walk-01"]         # the same 44 fields for one video, plus "Frames"
report.curves                       # {"alphas": array([0.05, ..., 0.95]), "HOTA": array([...]), ...}
ev.sequence_curves("walk-01")       # one video's curves
report.provenance                   # "parity_verified"
```

`metrics` holds TrackEval's `COMBINED_SEQ` row under TrackEval's field names:
counts summed over the videos, and scores combined as TrackEval combines them —
recomputed from the summed counts, with `AssA`, `AssRe`, `AssPr`, and `LocA`
weighted by each video's true positives. The HOTA family is the mean over the
19 thresholds, as TrackEval's summary prints it; `curves` has the value at each
threshold. Scores are fractions, and every value is a float, counts included.

A video with no ground truth, or no predictions, left after clean-up gets
TrackEval's early-return row: every CLEAR score is 0, `MLR` is 1, `CLR_Frames`
is 0, and `LocA` is 1. The combined row recomputes from the counts, so it does
not inherit those values.

### Distributed runs

Each video is evaluated when it is added, and only its result is kept. An
evaluator pickles, and two evaluators over different videos merge into the
result of one evaluator over all of them:

```python
ev = TrackingEval(protocol="mot17")
mine = [seq.id for seq in gt.sequences][rank::world_size]
ev.update(gt.filter(sequence_ids=mine), pred.filter(sequence_ids=mine))

for shard in shards:                # the other processes' evaluators, on rank 0
    ev.merge(shard)                 # ValueError on another protocol or threshold, or a shared video
ev.compute()
```

In a loop, give every video its `sequence_id`. Evaluators that numbered their videos
cannot merge, because each of them counted from 1.

## What is not covered yet

The family compares 2D boxes. Not in it:

- **MOTS** — mask tracking and its ignore regions.
- **Per-class evaluation** and class averaging. With a protocol, only
  pedestrians are scored; without one, a track is matched with any other,
  whatever their labels.
- **TAO, KITTI, BDD100K, and the other TrackEval datasets**, each of which has its
  own clean-up rules. A TAO file loads, and is scored without those rules.
- **Crowd regions.** `iscrowd` is not read, so a crowd region is scored as an object.
  Leave them out first: `gt.filter(lambda a: ~a.crowd)`.
- **YouTube-VIS files**, which hold a list of boxes per track in place of an image per
  frame.
- **TrackMAP, VACE, IDEucl, and J&F.**
- **A CLI subcommand.** `coco` and `coco-eval` have none for tracking.

The [roadmap](https://github.com/derekallman/hotcoco/blob/main/ROADMAP.md)
has what comes next.

## Verification

Every field TrackEval's HOTA, CLEAR, Identity, and Count metrics report — per
threshold, per sequence, and combined — is compared with TrackEval's own
output on synthetic MOTChallenge sequences built to exercise each rule on this
page, and every number matches to the bit. There is no run on real MOT17 data
yet. [Tracking parity](../benchmarks.md#tracking) has what is compared and
how.
