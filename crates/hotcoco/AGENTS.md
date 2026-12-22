# hotcoco core crate

## The layered architecture

`crates/hotcoco/src/` splits by **what a function produces**, not by which family calls it:

| Layer | Produces | Contents |
|---|---|---|
| `primitives` | matches and similarities | `sim`, `greedy`, `assign`, `panoptic` |
| `metrics` | numbers from matches | `counts`, `calibration`, `confusion`, `bootstrap`, `panoptic`, `semantic`, `tracking` |
| `report` | the cross-family output contract | `EvalReport`, `Provenance` |
| `detection` | the detection family driver | `COCOeval` + AP/AR, LVIS, Open Images, TIDE |
| `panoptic` | the panoptic family driver | `PanopticEval` + PQ/SQ/RQ, PNG and mask inputs, and a loop's label maps |
| `semantic` | the semantic family driver | `SemanticEval` + mIoU/fwIoU/mAcc/aAcc, array and PNG label-map inputs |
| `tracking` | the tracking family driver | `TrackingEval` + HOTA/CLEAR/Identity on 2D boxes, from the sequences of a dataset, a loop's frames, and MOTChallenge rows and folders |
| `quality` | dataset introspection | health checks, statistics |

`primitives` and `metrics` are **free functions over flat arrays** — callable with no
evaluator, the way `sklearn.metrics` and `torchmetrics.functional` are. `COCOeval`'s
analysis methods (`calibration`, `confusion_matrix`, `compare`, `f_scores`) are
*adapters*: they decide which detections count, marshal them into arrays, and call the
shared function. **Put metric math in `metrics`, never in a `COCOeval` method** — the
alternative is what 1.0 spent its whole cycle undoing.

Dependencies run one way: `detection` → `metrics` → `primitives`, and `panoptic`,
`semantic`, and `tracking` → `metrics` → `primitives` beside it —
`tests/integration/architecture.rs` holds `panoptic/`, `semantic/`, and `tracking/` to an
allowlist that excludes `detection` (it admits `crate::table`, the data layer
tracking's `TrackTable` and `SequencePairs` live in, and `crate::motchallenge`, the
reader of MOTChallenge's text files that `convert` shares). `metrics` may reach
`primitives::sim` for the one count-based IoU kernel (`iou_from_counts`, which
semantic IoU and HOTA's AssA both call); a second IoU formula anywhere else still fails the build, which is why
TrackEval's box IoU (`bbox_iou_corners`) and HOTA's soft-count IoU
(`iou_from_weights`) are kernels in `sim` too. It may also reach `primitives::greedy`
for the detection ranking, `score_order` and its sort key, which the matcher and the
accumulation share and which lives with the matcher. `primitives` may name
`crate::error`: a kernel that refuses its input returns an error with a kind, not
an `Option`. Concepts will be a further sibling, composing the same two layers,
with an allowlist entry of its own.

Detection keeps what is genuinely detection-shaped: TIDE's Cls/Loc/Both/Dupe/Bkg
taxonomy is about box localization vs classification, and `image_diagnostics` reports
per-image fields. Those would need redesigning, not moving, to serve another family.

## The matcher reads tables, not records

`src/table.rs` holds the compact columns a detection evaluation reads:
`DetectionTable` (score, area, boxes) and `GroundTruthTable` (area, the ignore
flags each protocol reads, boxes). A table is filled once, from annotation
records or straight from an array, and is never edited: a changed dataset gets
a new table.

Ground truth can reach the matcher from columns as well as from records,
mirroring the detections side. `GroundTruthColumns` in `coco.rs` holds a
ground truth that arrived as columns (a `data::Dataset`), and `GtHandle` in
`detection/dets.rs` is the evaluator's owned ground truth: either a `COCO`
with the table filled from it, or those columns, whose table and index are
built on first use. The records are built lazily too: `GtHandle::coco()`
builds the indexed `COCO` the first time something needs a record, and a run
that reads only the table never pays for it. Both are kept once built, so a
second evaluation of the same ground truth builds neither.

- The matcher and box IoU reach annotations only through `detection/dets.rs`
  (`Dets`, `Gts`). Do not add a `get_ann` call to `matching.rs`.
- A field the matcher needs goes in a table, filled in `table.rs`, where the
  rule for reading it off a record lives once (`GtFlags::of`).
- Masks, keypoints, and oriented boxes are read from records, and stay
  there: a mask cannot be copied into a column cheaply, and a keypoint row is
  about 400 bytes. The exceptions are a columns-backed ground truth's
  keypoints and masks, which already sit in the dataset's own columns: OKS
  borrows the keypoints (`Gts::pose`), and the mask IoU reads each mask
  through `Gts::mask`, an RLE the column holds lent as it is and polygons
  rasterized on the image's canvas, with no copy and no mask table. A row
  whose record would not hold the column's mask (none, unreadable, or kept as
  given) is read through `coco::mask_on_canvas`, the rule `ann_to_rle` uses,
  so the two cannot drift. TIDE, the confusion matrix, and diagnostics read records
  too; they need each detection's image and category, which a table leaves to
  the index.
- A table filled from records gets its box column at `evaluate()`, and only for
  a box run (`fill_boxes`): a mask or keypoint run never reads a box. Reading a
  box before that is a bug and panics; it does not read as "no box".
- A geometry column is its own type (`BoxColumn`), not a field of a row, so
  the next family's table can hold the same column.

## Ids that are text

Every id in the crate is a `u64`. One written as text gets a hash of the text with
the top bit set, the same in every process, and `id_names::IdNames` holds the texts.
Data whose ids are numbers has an empty one, which costs nothing.

- **The order of those numbers means nothing.** Where an order of ids decides
  something a caller sees, a tie or a list, sort with `IdNames::sort`, never
  `sort_unstable`. An analysis that breaks ties inside a `COCOeval` is given a
  `detection/ranks.rs` copy, whose ids are numbered in the order of the texts.
- **A message names the text.** The engine formats a `u64` and does not know better;
  the type that has the names passes the error or warning through `tell` once, on its
  way out.
- **A state holds the texts it needs** (`IdNames::only`), beside the ids.
- **`1` and `"1"` are two ids**, so a type that joins two sets of them calls
  `check_one_kind`. Without it, rows lose their image and the only sign is a low AP.
- `tests/test_text_ids.py` holds every form and analysis to the same run under
  numbers; a new analysis goes in its `analyses`.

## Architecture conformance is enforced

`crates/hotcoco/tests/integration/architecture.rs` fails the build on: a second IoU formula, a
second greedy matcher, a second `MIN_PARALLEL_WORK`, direct access to the
whole-dataset `ious` cache, layer violations, and a fan-out that skips the fork
check — a parallel iterator without `.fork_safe()`, or any other `rayon::` path
outside `primitives/sim.rs` (a child that `fork()` makes after the pool started has
the pool but none of its threads, and waits forever; `sim::pool_usable` spots it).

**Never weaken these to make a build pass.** The layering checks are *allowlists* on
purpose. Banning `crate::detection` was tried twice and was worthless both times: the
crate re-exports the same types ~25 times at its root, and `super::` written in a
`mod.rs` reaches those too. A banlist must enumerate every path to a thing and a
re-export silently adds one; an allowlist enumerates what a layer is *for*. Widening
one is a decision about what the layer means — make it deliberately, and prove the
check still fails on a real violation before trusting it.

## Conventions with exactly one owner

Each of these was duplicated across 3–5 sites before 1.0. Call the owner; don't
re-derive.

- **`-1.0` means "not computed for this configuration"** — never a low score. It shows
  up for an area range with no ground truth, or a category absent from the split.
  `metrics::mean_or_missing` is the only producer, beside its predicate
  `metrics::is_computed`; each family's `report()` filters on it before emitting a
  per-class metric and `metrics::counts::max_f_beta` skips it.
- **`Params::all_area_idx()`** is the only `"all"` area-range lookup.
- **`params::default_rec_thrs()`** (a free function, not a `Params` method) is the only
  101-point recall grid. A caller using the `metrics` functions directly needs the same
  grid `COCOeval` defaults to, or the two silently disagree about what AP means.
- **Provenance is a property of the whole configuration**, not of an `iou_type`.
  Anything that can make a run incomparable to a reference belongs in
  `COCOeval::deviations_for` — the single predicate behind `reference_deviations()`
  (live `params`, which `Provenance` reads) and `summary_deviations()` (the params
  `accumulate()` recorded, which the `summarize()` warnings read). Adding a condition
  at the `report()` call site instead produces a silent downgrade with no warning,
  which is the exact failure it was written to prevent.

## Reference protocols, family by family

Each family follows its reference implementation, quirks included. The root
`AGENTS.md` (Metric Parity) holds the parity rules every family shares; this section
records what each reference does and where hotcoco departs from it. Read the entry
for the family you are touching before changing its evaluation, parity test, or
fixture.

- **Panoptic follows panopticapi, quirks included.** Ground-truth area comes from the JSON, not the PNG; a prediction more than half on void plus the *last* crowd segment of its category is ignored; a PNG id missing from the GT JSON is neither a segment nor void. Where the reference raises, `run()` errors; where it would divide by zero (an empty things or stuff split), hotcoco reports `-1.0`. A loop (`update_images`) has no file to follow, and gives the file run's numbers or refuses: ids missing from either side's segments and a segment with id 0 are errors, and a stated area is not read, because a loop's map may have been resized (on val2017 every stated area is the pixel count). The formula home is `primitives/panoptic.rs` — a second entry in the architecture test's `FORMULA_HOMES`, because the void-discounted union is a different formula, not a copy.
- **Semantic follows mmsegmentation's `IoUMetric`**, which torchmetrics agrees with: ignored ground-truth pixels drop on both sides, a class on neither side has no IoU and is left out of the mean, and a class predicted but never in the ground truth scores IoU 0 and *counts* toward mIoU — detectron2 drops it, and the fixture asserts that difference on every case that has one, so the choice stays observed. `fwIoU` is detectron2's definition. `reduce_zero_label` is mmseg's `LoadAnnotations` relabel, applied to the ground truth only. There is no real-dataset parity run for this family; the metric is a pure function of the confusion matrix, so the synthetic fixture covers it.
- **Open Images follows the Challenge protocol**, not V2: a group-of box counts as one ground truth, its best-scoring enclosed detection is a TP, surplus detections are ignored, and an undetected group-of box is a miss. "Inside" is IoA (intersection ÷ *detection* area), the same measure as COCO `iscrowd`. Equivalent to TF `group_of_weight = 1.0`. A box expands as the API's `OIDHierarchicalLabelsExpansion` expands it: to every class above it, over all the parents of each, never to the hierarchy file's outermost node, and with its copies right after it. Both protocols are real — see `docs/guide/lvis-open-images.md` — so name which one before changing anything here.
- **Tracking follows TrackEval** (`12c8791`, `MotChallenge2DBox` with HOTA, CLEAR, Identity, Count), quirks included, and is bit-exact on its fixture: a sequence with no ground truth or no predictions after clean-up gets TrackEval's early-return row (CLEAR scores 0, `MLR` 1, `CLR_Frames` 0), `LocA` is 1 at a threshold with no TP, the 19 alphas are TrackEval's own doubles (nine sit one ulp above the decimal), and sums add in numpy 1.23's order. Rows keep file order within a frame, because scipy's choice among tied assignments follows it. Where TrackEval truncates or crashes — a fractional or negative frame or id, NaN, an unknown benchmark — hotcoco raises `ValueError`; no protocol and 6-column predictions are hotcoco's own, documented in `docs/guide/tracking.md`. The rows reach the driver in one shape, a `table::SequencePair`, whichever way they came; `data/tracks.rs` builds it from a `Dataset` and must keep a frame's rows in their own order, for the reason above. `plans/TRACKING-ORACLE-NOTES.md` has what TrackEval does, verified by running it.
