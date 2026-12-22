# Stability and versions

hotcoco has three kinds of API, and each makes a different promise. Version
numbers follow [Semantic Versioning](https://semver.org/), with one
deliberate allowance, described below, for results that were silently wrong.

## The three tiers

| Tier | What is in it | Promise |
|---|---|---|
| Native | Each family's evaluator — `update()`, `merge()`, `compute()` — and [`Report`](../api/report.md) | Names and shapes change only in a major release |
| Shims | The pycocotools and lvis-api surface — `COCO`, `COCOeval`, `Params`, `mask`, `LVIS`, `LVISeval`, `LVISResults`, `init_as_pycocotools()`, `init_as_lvis()` — and panopticapi's `pq_compute` | Permanent. A shim copies its reference's answers, defaults, and output; where the reference crashes or returns garbage, it raises hotcoco's error instead |
| Extras on the shims | hotcoco's own names on `COCO`, `COCOeval`, `Params`, and `mask`, and the earlier names on the family evaluators | Working through 1.x, a deprecation warning from 1.8, removed at 2.0. [The list](#names-that-go-away-in-20) says what to use instead |

The [data model](../api/data.md) — `Dataset`, `Annotations`, `Predictions`,
`Image`, `Sequence`, `Masks`, `Classes`, and `Class` —
[`detection.DetectionEval`](../api/detection.md),
[`PanopticEval(classes=...)`](../api/panoptic.md#update) with its `update` and
`merge`, and [`TrackingEval.update(gt, pred)`](../api/tracking.md#update) are a preview
of the native API that 2.0 is built on. Their names, arguments, and return shapes
might change in a minor release before 2.0, and the changelog says so when
they do. `COCO` and `COCOeval` are unchanged and remain the stable way to
evaluate detection.

[`hotcoco.primitives`](../api/primitives.md) and
[`hotcoco.metrics`](../api/metrics.md) are provisional: public so you can build
on them, and free to grow, but their signatures freeze only once the metric
families have exercised them.

The [dataset browser](../guide/browse.md) — `coco explore` and
`COCO.browse()` — is experimental: its options, its layout, and what it shows
might change in any release.

## Names that go away in 2.0

In 2.0, a shim has the names its reference has and no others: pycocotools' names on
`COCO`, `COCOeval`, `Params`, and `mask`, and lvis-api's on `LVIS` and what `LVISEval`
makes. What hotcoco added to them is on the native API.

From 1.8, each use of a name that goes away gives a
[`HotcocoDeprecationWarning`](../guide/results.md#filtering-the-warnings) that says what
to use. No name of pycocotools or lvis-api warns, so code that Detectron2 or MMDetection
runs stays quiet.

The snake_case copies of pycocotools' names, such as `get_ann_ids()` and
`params.iou_thrs`, are in [Method naming](migration.md#method-naming). The rest:

| On | Goes away | Use instead |
|---|---|---|
| `COCO` | `filter()`, `split()`, `sample()`, `save()`, `stats()`, `healthcheck()` | The same method on [`Dataset`](../api/data.md). `Dataset.filter()` keeps images left with no annotation, where `COCO.filter()` drops them, and `Dataset.healthcheck()` checks a dataset without predictions |
| `COCO` | `from_yolo()`, `from_voc()`, `from_cvat()`, `from_dota()`, `from_oid()`, `to_yolo()`, `to_voc()`, `to_cvat()`, `to_dota()`, `to_oid()` | The same method on `Dataset` |
| `COCO` | `merge()` | `Dataset.concat()` |
| `COCO` | `load_res_oid()` | `Predictions.from_oid()` |
| `COCO` | `cap_detections_per_image()` | `Predictions.top_k()` |
| `COCO` | `from_arrays()` | `DetectionEval.update()`, which takes the arrays of each image |
| `COCO` | `update_anns()`, and `loadRes(segmentation=)` | The `area` and `masks` arguments of `Annotations` and `Predictions` |
| `COCO` | `load_warnings` | `warnings.catch_warnings()` around the load, which gives each as a `DatasetWarning` |
| `COCOeval` | `calibration()`, `confusion_matrix()`, `f_scores()`, `image_diagnostics()`, `slice_by()`, `tide_errors()` | The same method on [`DetectionEval`](../api/detection.md) |
| `COCOeval` | `report()`, `results()`, `get_results()`, `save_results()`, `metric_keys()`, `metric_defs()`, `provenance()`, `is_benchmark_standard()`, `reference_deviations()`, `virtual_cat_names` | The [`Report`](../api/report.md) from `DetectionEval.compute()` |
| `COCOeval` | `summary_lines()` | `str(report)` |
| `COCOeval` | `run()` | `evaluate()`, `accumulate()`, and `summarize()` |
| `COCOeval` | `print_results()` | `summarize()` |
| `COCOeval` | `COCOeval(lvis_style=True)` | `LVISEval()` |
| `COCOeval` | `COCOeval(oid_style=, hierarchy=)` | `DetectionEval(protocol="openimages")` |
| `COCOeval` | `compare()` on two `COCOeval` | `compare()` on two `DetectionEval` |
| `Params` | `expand_dt` | `DetectionEval(expand_dt=)` |
| `mask` | `bbox_iou()` | `primitives.bbox_iou()` |
| `PanopticEval` | `evaluate()`, `run()`, `summarize()`, `summary_lines()`, `stats`, `results()`, `report()`, `provenance()`, `reference_deviations()` | The `Report` from [`PanopticEval.compute()`](../api/panoptic.md); `print(report)` prints the table |
| `SemanticEval` | `summarize()`, `summary_lines()`, `stats`, `results()`, `report()`, `provenance()`, `reference_deviations()` | The `Report` from [`SemanticEval.compute()`](../api/semantic.md); `print(report)` prints the table |
| `TrackingEval` | `update_folders()` | `Dataset.from_mot()` and `Predictions.from_mot()`, both given to [`update()`](../api/tracking.md#update) |
| `TrackingEval` | `TrackingEval.update(name, gt, pred, num_frames=)` | `update(gt, pred)`, with a `Dataset` and `Predictions` or a list of each frame's objects |
| `TrackingEval` | `benchmark`, and `TrackingEval(benchmark=)` | `protocol`, which is in lower case |

`run()`, `get_results()`, and `print_results()` are lvis-api's, so they stay on the
evaluator `LVISEval` makes.

## What a minor release may change

- **A silently wrong result may become an error or a warning.** A detection with
  no score ranked as 0 and produced a believable AP; since 1.5 it raises
  `ValueError`. These changes are marked **Breaking** in the
  [changelog](https://github.com/derekallman/hotcoco/blob/main/CHANGELOG.md), with
  what to do instead.
- **New warnings, new methods, new keys.** Additions do not change what existing
  code gets back.
- **The Rust crate's API.** A breaking change to a Rust signature can land in a
  minor release; it is marked **Breaking (Rust)** in the changelog.

A metric's value never changes in a minor release unless the old value was
wrong against the reference, and then the changelog says so under **Fixed**.
