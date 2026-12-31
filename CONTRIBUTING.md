# Contributing to hotcoco

Thanks for your interest in contributing! This guide covers everything you need to build, test, and submit changes.

## Getting started

### Prerequisites

- [Rust](https://rustup.rs/) (stable, 1.70+)
- [uv](https://docs.astral.sh/uv/) — Python dependency management (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- [just](https://just.systems/) — task runner (`cargo install just`)
- Python 3.10+

### Build the Rust library

```bash
git clone https://github.com/derekallman/hotcoco.git
cd hotcoco
cargo build
cargo test
```

### Build the Python bindings

```bash
uv sync --all-extras  # creates .venv at repo root with all dev deps
just build            # builds and installs the extension into .venv
```

Verify the install:

```bash
uv run python -c "import hotcoco; print(hotcoco.__version__)"
```

## Architecture

All core logic lives in the Rust library. The Python package and Rust CLI are thin wrappers.

The core is split by **what a function produces**, not by which family calls it, because
detection is the first metric family rather than the only one. Panoptic and tracking are
siblings of `detection/`, composing the same `primitives/` and `metrics/` layers — so a
kernel or a formula that a second family would need belongs in a shared layer the day it
is written, not the day the second family arrives.

```
                       ┌──→ PyO3 ──→ hotcoco (Python library + CLI)
Rust Core (all logic) ─┤
                       └──→ hotcoco-cli (Rust CLI, eval only)
```

- **Rust core** (`crates/hotcoco/`) — types, masks, eval, dataset ops, format conversion. Layered by what a function produces: `primitives/` (matching kernels), `metrics/` (numbers from matches), `detection/` (the COCO/LVIS/Open Images driver), `quality/` (dataset introspection). `tests/integration/architecture.rs` enforces the layering and fails the build on duplicated kernels.
- **Python CLI** (primary) — all subcommands: `coco eval`, `coco stats`, `coco merge`, and the rest. Rich formatting and plots.
- **Rust CLI** (`crates/hotcoco-cli/`) — evaluation only, no Python. New features added on request.

| Registry | Package | Contents |
|----------|---------|----------|
| PyPI | `hotcoco` | Python library + Python CLI + compiled Rust core |
| crates.io | `hotcoco` | Rust library |
| crates.io | `hotcoco-cli` | Rust CLI binary (eval only, no Python) |

## Making changes

### Coding agents

`AGENTS.md` holds the rules a coding agent needs in this repo; Codex reads it
directly and Claude Code reads it through the one-line `CLAUDE.md`. A second
`AGENTS.md` under `crates/hotcoco/` covers the core crate's layering. Claude
Code users also get `/bench` from `.claude/skills/`, which refreshes the
benchmark tables. Everything else under `.claude/` is local and ignored.

### Pre-commit hook

A hook in `.github/hooks/pre-commit` runs formatting, lint, and tests automatically before every commit. Install it once:

```bash
git config core.hooksPath .github/hooks
```

(The relative path resolves in both the main repo and git worktrees; a symlink under `.git/hooks` does not.)

The hook runs:

1. `uv run pre-commit run` — file hygiene, Ruff, and `typos` on the staged files
2. `cargo fmt --all -- --check` — formatting
3. `cargo clippy --workspace --all-targets -- -D warnings` — lint (warnings are errors)
4. `cargo test` — all tests

`just setup` installs `pre-commit` with the dev extra; a `pre-commit` already on your `PATH` (pipx, brew, conda) is used first. Don't run `pre-commit install` — `core.hooksPath` points at `.github/hooks`, and pre-commit refuses to install over it. Step 1 checks what you staged, not your working copy: pre-commit sets unstaged changes aside while it runs. CI runs every hook over the whole tree; `just hooks` does the same locally.

Some of those hooks rewrite the file they fix (trailing whitespace, missing final newline, Ruff formatting). They exit nonzero when they do, so the commit is rejected rather than silently amended — review the change, re-stage the file, and commit again.

If formatting fails, run `cargo fmt --all` (Rust) or `just py-fmt` (Python), re-stage modified files, and re-commit. Fix all clippy warnings before committing — never suppress them with `#[allow(...)]`.

### After changing evaluation logic

Verify metric parity against pycocotools on COCO val2017:

```bash
just parity
```

Tolerance: 1e-12 for every iou_type — sized to floating-point noise and nothing else; the measured worst case is recorded in [Metric parity](docs/benchmarks.md#metric-parity).

TIDE has its own real-data gate, `just parity-tide`, and the framework shims have `just parity-frameworks`. Every other reference comparison needs no `data/` and runs as part of `just test`; the list is under [Tests](#tests).

### After changing Python bindings

Smoke test:

```bash
just build
uv run python -c "import hotcoco"
```

Then run `uv run pytest tests/test_stubs.py`. The nine hand-written `.pyi` files
don't update themselves, and the test compares them against the extension in **both**
directions — a member the stub omits is invisible to autocomplete, and one the stub
invents is worse, because an IDE offers it and the call fails at runtime.

**Add a camelCase alias only when pycocotools has a method of that exact name.** That
is the whole reason the convention exists: hotcoco is a drop-in replacement, so
`getAnnIds` and `loadRes` must resolve. LVIS is not a reason — its API is snake_case.
Anything hotcoco invented gets one snake_case spelling and no alias; converters,
diagnostics, and Open Images parameters all have no pycocotools counterpart to match.
Four converter aliases were shipped against this rule and later removed.

Every `#[pyfunction]` alias needs an explicit `#[pyo3(name = "...")]`. Without one PyO3
exports the Rust identifier, which is how `fr_py_objects_snake` became public API while
the documented `fr_py_objects` did not exist.

## Code style

- **Rust:** `cargo fmt --all`. No clippy warnings.
- **Python:** Ruff, run through pre-commit — `just py-fmt` formats and `just py-lint` lints. Both are enforced by the pre-commit hook and CI.
- **Ruff version:** pinned only in `.pre-commit-config.yaml`. Update that revision to change the version for local commands and CI; keep rule settings in `pyproject.toml`.
- Don't add comments where the logic is self-evident. Comments should explain *why*, not *what* — and "why" means a constraint or invariant the code can't show, not the history of how the code got here. Never narrate a change ("used to", "previously", "the old version...") or justify it against alternatives the reader can't see; that rationale belongs in the commit message.

## Documentation style

Published prose follows the [Google developer documentation style guide](https://developers.google.com/style).
The rules that come up most — sentence-case headings, no `e.g.`/`i.e.`/`etc.`, `might` for
possibility, no "see below" — plus hotcoco's deliberate deviations from Google are recorded
in [STYLE.md](STYLE.md). Read it before writing docs, doc comments, or error messages.

Run `just docs-links` after any page split, rename, or heading change.

## Tests

```bash
cargo test            # All Rust tests
cargo test -p hotcoco # Library tests only
just test             # Build + cargo test + the Python suite in tests/
```

Test fixtures live in `crates/hotcoco/tests/fixtures/`. The Rust integration
tests build as one binary from `crates/hotcoco/tests/integration/`: one module
per subject (`cocoeval.rs`, `coco.rs`, `convert.rs`, `tide.rs`, and so on),
`support.rs` for builders more than one module uses, and `architecture.rs` for
layering conformance — it fails the build on duplicated kernels or layer
violations. A new file there needs a `mod` line in `main.rs`, which
`every_test_file_is_a_module` checks.

Each fact is checked once, in the layer that owns it:

- **A comparison with a reference implementation** (pycocotools, lvis-api,
  panopticapi, mmsegmentation, TrackEval, the TF Object Detection API) lives in
  its Python parity file, because that test runs the core and the binding.
- **Which exception a bad input raises** lives in `tests/test_input_errors.py`,
  which feeds it through every path.
- **Behavior Python cannot reach precisely** — a panic, an accumulate path, a
  kernel, a Rust-only method — is a Rust integration test, in the module for its
  subject.

A bug fix is pinned in the file that owns its fact, not in a file named for when
it was found. The pre-commit hook runs only the Rust tests, so run `just test`
before committing a change to evaluation logic.

Python-side tests live in `tests/`: if pytest collects it, it is there; if you run
it with `python`, it is in `scripts/`. Bare `pytest` runs the whole directory, which
is what `just test` and CI do. The `fuzz_*.py` files beside the tests are not
collected by bare `pytest` and run only when named (`just fuzz`, `just fuzz-dropin`,
`just fuzz-obb`). `tests/fixtures/` holds the tracked oracles; the `scripts/gen_*.py`
scripts regenerate them. What each reference comparison checks:

| File | Compares hotcoco against |
|---|---|
| `test_parity.py`, `test_dropin_compat.py`, `test_live_dataset.py`, `test_integrations.py` | pycocotools, metric by metric, on synthetic datasets; `test_live_dataset.py` is its edit-the-dict idioms |
| `test_records.py` | Python's `json` module: each custom value in a record lands where `json.dumps` puts it and reads back as `json.loads` gives it |
| `test_adversarial.py` | pycocotools, per-(image, category) matching *decisions*, over 18 curated edge cases |
| `test_mask_parity.py` | `pycocotools.mask`, every operation, bit for bit |
| `test_parity_lvis.py` | lvis-api, all 13 metrics |
| `test_parity_oid.py` | frozen output of the TensorFlow Object Detection API (`just gen-oid-fixtures` regenerates it) |
| `test_parity_panoptic.py` | panopticapi, run live on synthetic label maps: per-category counts exactly, PQ/SQ/RQ to 1e-9, and the PNG-free mask path against the PNG path, numbers and `eval_imgs` records both |
| `test_parity_semantic.py` | frozen output of mmsegmentation `IoUMetric`, torchmetrics, and detectron2 `SemSegEvaluator` on synthetic label maps (`just gen-semantic-fixtures` regenerates it; needs torch): mmseg to 1e-9, torchmetrics to 1e-6, and detectron2 differing exactly where its convention does |
| `test_parity_tracking.py` | frozen output of TrackEval's HOTA, CLEAR, Identity, and Count on synthetic MOTChallenge sequences (`just gen-tracking-fixtures` regenerates it, in its own `.venv-trackeval`, since TrackEval needs numpy below 1.24): every field, per sequence and combined, integers exactly and floats to the bit, from arrays and from the folder layout, and every input TrackEval refuses is refused here too, except the two accepted by design |
| `test_parity_mots.py` | frozen output of TrackEval's `MOTSChallenge` dataset (`just gen-mots-fixtures` regenerates it, in `.venv-trackeval`): compressed RLE masks, class-10 ignore regions, `car`/`pedestrian` filtering, and 8 error cases |
| `test_parity_tao.py` | frozen output of TrackEval's `TAO` and `TrackMAP` (plus `pycocotools.mask` IoUs with TrackEval metrics for BURST masks; `just gen-tao-fixtures` regenerates it, in `.venv-trackeval`): 8 synthetic cases across `update_dataset` and `update_sequence` + `merge()`, and 4 of the 6 fixture error cases tested as refusals through `update_dataset` (excluding `invalid_class_to_eval` and `missing_neg_category_ids`, which defaults to `[]` by design) |
| `test_parity_ytvis.py` | frozen output of TrackEval's `YouTubeVIS` and `TrackMAP` (`just gen-ytvis-fixtures` regenerates it, in `.venv-trackeval`): 5 synthetic cases (`segm` and `bbox`) across `update_dataset` (with and without `gt`) and `update_sequence` + `merge()` |
| `test_image_dims.py` | Pillow's `Image.size`, for the image sizes `from_yolo`, `from_dota`, and `from_oid` read from `images_dir`: every format the converters look for, written by Pillow |
| `test_obb_eval.py` | IoU worked out by hand, for oriented-box evaluation at the 0.50 threshold |
| `test_composed_metrics.py` | the family drivers, with `==`: PQ written in Python from `primitives.segment_overlaps`, `match_segments`, and `metrics.panoptic_quality` against `PanopticEval` on `test_parity_panoptic.py`'s cases, and `primitives.greedy_match` against every match in `COCOeval`'s `evalImgs` and the counts `accumulate()` takes from them |
| `test_build_your_own_metric.py` | the family drivers, running the code on `docs/guide/custom-metrics.md` itself: every `python` block on the page runs in order, then its precision/recall counts against `COCOeval`'s `evalImgs`, its confusion table against `COCOeval.confusion_matrix()`, and its PQ against `PanopticEval`. Edit the page and this test runs the edit |
| `test_array_spellings.py` | itself: each entry point that reads a numpy argument, in every dtype it accepts and every memory layout numpy can produce (Fortran, strided, transposed, reversed, misaligned, the other byte order, a table column), against a fresh C-contiguous copy — label maps in the integer dtypes and bool, count matrices and id columns in the integer dtypes, float columns, detection tables, and similarity matrices in the float dtypes, box tables and MOTChallenge row tables in both, flags in the integer dtypes and bool, `matched` in bool — plus zero-size and length-one axes for the in-place label-map widths and the detection table. Add a row for each spelling a review finds, before fixing it |
| `fuzz_obb.py` | Shapely, for oriented-box IoU (not collected by default) |
| `scripts/fuzz_torchmetrics.py` | torchmetrics' `MeanAveragePrecision` on its pycocotools backend, with hotcoco swapped in the way RF-DETR runs it (`just fuzz-torchmetrics`) |

Oriented-box *evaluation* has no reference protocol, so `report()` marks it
`Provenance::Extension`. Four checks need the gitignored `data/`: `just parity`
(pycocotools on COCO val2017), `just parity-tide` (tidecv), `just parity-panoptic`
(panopticapi on COCO panoptic val2017; `just download-panoptic` fetches the 35 MB it needs),
and `just parity-frameworks` (Detectron2's and MMDetection's own evaluators on hotcoco
versus on pycocotools and lvis-api; the first run builds `.venv-frameworks`, about 350 MB).

## Submitting a pull request

1. Fork the repo and create a branch from `main`.
2. Make your changes and ensure all pre-commit checks pass.
3. If you changed evaluation logic, include parity output in the PR description.
4. Update `CHANGELOG.md` under `[Unreleased]`.
5. Open a PR — the template will guide you through the checklist.

## Reporting bugs

Use the [bug report template](https://github.com/derekallman/hotcoco/issues/new?template=bug_report.md). Include your OS, Python version, hotcoco version, and a minimal reproducer.

## Questions

Open a [GitHub Discussion](https://github.com/derekallman/hotcoco/discussions) for usage questions, feature ideas, or anything that isn't a clear bug.
