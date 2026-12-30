# Stability and versions

hotcoco exposes distinct API surfaces, each with an explicit stability promise.
Version numbers follow [Semantic Versioning](https://semver.org/), with one
deliberate allowance, described in
[What a minor release may change](#what-a-minor-release-may-change), for results that
were silently wrong.

## API tiers

| Tier | What is in it | Promise |
|---|---|---|
| Native | Each family's evaluator — `update()`, `merge()`, `compute()` — and [`Report`](../api/report.md) | Names and shapes change only in a major release |
| Shims and existing extras | The pycocotools, lvis-api, and panopticapi surface — `COCO`, `COCOeval`, `Params`, `mask`, `LVIS`, `LVISeval`, `LVISEval`, `LVISResults`, `init_as_pycocotools()`, `init_as_lvis()`, `pq_compute`, `StreamingEval` — plus existing extras (`COCO.from_arrays`, `COCO.update_anns`, `tide_errors()`, `filter()`, `split()`, `sample()`, `stats()`, `healthcheck()`, `report()`, snake_case aliases, `browse()` as a method, and the `1.4` family-evaluator readers `results()`, `report()`, `summary_lines()`, `stats`) | Permanent on Python `1.x`. A shim matches its reference's answers, defaults, and output (raising hotcoco's error where the reference crashes or returns invalid output). Shims and existing extras do not grow new methods — each new capability lands on one surface only |
| Preview | The `1.6` [data model](../api/data.md) (`Dataset`, `Sequence`, `Annotations`, `Predictions`, `Image`, `Masks`, `Classes`, `Class`), [`hotcoco.io`](../api/io.md) tracking loaders, and [`detection.DetectionEval`](../api/detection.md) | Not promoted by default. Names, arguments, and return shapes might change or be replaced in a minor release until TAO tracking support or real user demand earns promotion |
| Provisional | [`hotcoco.primitives`](../api/primitives.md) and [`hotcoco.metrics`](../api/metrics.md) | Public so you can build on them, and free to grow; signatures freeze only once the metric families have exercised them |

`COCO` and `COCOeval` remain the stable way to evaluate detection while the `1.6`
preview stays in **Preview**. Any change to a preview type or signature is noted in
the [changelog](https://github.com/derekallman/hotcoco/blob/main/CHANGELOG.md).

## App and visualization tiers

- **CLIs ([`coco`](../cli.md), `coco-eval`)** — held to library engineering standards
  and evolve cleanly across minor releases. The [CLI page](../cli.md#json-output-mode)
  documents the machine-readable output `coco` writes with `--json`.
- **Static HTML reports and `hotcoco.plot`** — self-contained HTML reports handle
  model comparison and visual reporting, while [`hotcoco.plot`](../api/plot.md) owns
  standalone figures.
- **[`hotcoco.browse`](../guide/browse.md) and `coco explore`** — stay frozen and
  experimental in `1.x`, with no server rewrite planned. `COCO.browse()` keeps working,
  but its options, layout, and displayed panels might change in any release.

## What a minor release may change

- **A silently wrong result may become an error or a warning.** A detection with
  no score ranked as 0 and produced a believable AP; since 1.5 it raises
  `ValueError`. These changes are marked **Breaking** in the
  [changelog](https://github.com/derekallman/hotcoco/blob/main/CHANGELOG.md), with
  what to do instead.
- **New warnings, new methods, new keys.** Additions do not change what existing
  code gets back.
- **The Rust crate's API (`pub mod data` decoupling policy).** `pyproject.toml` and
  `crates/hotcoco/Cargo.toml` stay lockstepped on `1.x`. Seam 1 — the open typed
  column store (`ColumnStore`, `ColumnTable`, `ColumnData`), `GroupIndex`, and
  `Sequence` — landed additively on `1.x` (new Rust types use private fields,
  `#[non_exhaustive]`, and `#[doc(hidden)]` PyO3 bridges). If TAO or later tracking
  verticals reshape `pub mod data`, `Cargo.toml` decouples to Rust `2.0` while Python
  stays on `1.x`.

A metric's value never changes in a minor release unless the old value was
wrong against the reference, and then the changelog says so under **Fixed**.
