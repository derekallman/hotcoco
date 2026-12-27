# Roadmap

What is planned, in order. This page is forward-looking only — for what has already
shipped, see the [CHANGELOG](CHANGELOG.md).

hotcoco builds out its engine one permanent seam per new perception vertical, driven by
concrete protocols and reference oracles rather than speculative abstractions. Existing
`COCO` and `COCOeval` surfaces remain stable on Python `1.x`, `hotcoco.io` is the
single home for new format loaders and ecosystem bridges, and each planned family ships
as an additive minor release. See
[Stability and versions](https://derekallman.github.io/hotcoco/getting-started/stability/)
for surface guarantees.

## Next steps

### Step 2 — Bootstrap intervals and CLI exit codes

- **Weighted Efron resampling** — replace `HashSet` deduplication in `bootstrap_ci`
  and `detection/compare.rs` with weighted unit multiplicities (`&[(UnitId, u32)]`) so
  95% confidence intervals achieve nominal coverage instead of over-rejecting true
  nulls, verified by a 400-pair null regression gate. Promote to a shared
  `UnitEvaluator` trait only once at least two families share it.
- **`coco compare` exit codes** — separate exit codes cleanly (`0` pass, `1` gate
  failed, `2` input or load error) before adding gate flags.
- **Statistical power notes** — document bootstrap power limits on small-sequence
  tracking benchmarks such as MOT17 (7 sequences).

### Step 3 — Distribution and parity polish

- **Framework and packaging updates** — broaden the RF-DETR version range (`<2`),
  check with `torchmetrics` maintainers before rebasing a backend integration, and add
  an optional `conda-forge` recipe.
- **Faster PyTorch `CocoEvaluator`** — update `hotcoco.integrations.CocoEvaluator` to
  use columnar ingest and batch mask encoding instead of per-mask Fortran copies and
  Python dict loops.
- **Real-dataset parity** — close remaining parity gaps on real LVIS v1 val (zero-area
  detection handling against `lvis-api`) and real MOT17 sequences against TrackEval.

### Step 4 — Detection HTML diff and external validation gate

- **Self-contained Cyanotype HTML diff** — build a single-file report directly on
  existing detection `compare()` using inline SVG, minimal vanilla JavaScript, and
  system fonts with zero optional dependencies by default.
- **Optional failure crops** — keep `images_dir=None` by default so CI logs carry no
  image data; passing `images_dir=` embeds resized JPEG or WebP failure crops with SVG
  overlays using optional Pillow.
- **Reporting surface roles** — print-to-PDF CSS supersedes the matplotlib PDF report,
  `hotcoco.plot` stays for individual publication figures, and `hotcoco.browse` remains
  frozen and experimental in `1.x`.
- **External validation gate** — wait for external user adoption of the detection HTML
  diff before generalizing `UnitEvaluator` across all families, adding `coco compare`
  gating flags (`--fail-if`, `--require-standard`, `--gate`), or shipping a GitHub Action
  wrapper.

### Step 5 — MOTS, TAO, and YouTube-VIS

- **Seam 1 (open typed column store)** — separate an extensible column store
  (`ColumnData`, unit table, and child tables) from lossless COCO-JSON round-tripping,
  paired with a `Sequence` view and generic `GroupIndex` over 1–3 integer keys such as
  `(seq, frame)` and `(seq, frame, class)`.
- **Video tracking formats and CLI** — add `hotcoco.io` loaders (`io.load_mot`,
  `io.load_mots`, `io.load_tao`, `io.load_ytvis`, plus thin wrappers delegating to
  existing converters) along with `coco track` and `coco-eval track` CLI subcommands.
- **Preview decision gate** — use MOTS and TAO to decide whether the `1.6` native
  preview (`Dataset`, `Annotations`, `Predictions`, `Masks`, `Classes`, `DetectionEval`)
  is promoted, reshaped onto the open column store, or retired.
- **Tracking diagnostics (following minor)** — add TIDE-for-tracking failure
  attribution (missed detections, localization errors, crowd ID swaps, and track
  fragmentation) and sequence-level HTML diffs.

## Ecosystem bridges

Lower priority, following Steps 4 and 5:

- **`hotcoco.io` adapters** — `io.from_supervision` (`sv.Detections`),
  `io.from_arrow`, `io.from_dlpack` (zero-copy Python-side views handling
  `.detach().cpu()` and `bfloat16` to `float32`), and `io.from_torchvision`.
- **Training and experiment helpers** — thin Hugging Face `transformers` (`Trainer`
  `compute_metrics`) and `evaluate` helpers, plus W&B and MLflow HTML report logging.

## Later verticals

### Step 6 — VLM, open-vocabulary, and GUI-agent spatial evaluation

- **Seam 2 on the column store** — add dictionary-encoded string and phrase keys,
  `Point` geometry, score-less predictions, and a `Direct` matcher (module name chosen
  when work begins).
- **Protocols** — SAM 3 `cgF1` (image) and `pHOTA` (video, reusing `Sequence`),
  RefCOCO and gRefCOCO (`cIoU` and `gIoU`), ScreenSpot and OSWorld click-in-box and
  click-in-mask pointing, OV-LVIS, and score-less F1 verified against an independent
  oracle.
- **Diagnostics** — TIDE-for-VLMs failure taxonomy and strict leaderboard `Provenance`.

### Step 7 — 3D robotics perception

Pull-gated on adoption across Steps 2–6:

- **Seam 3 on the column store** — add a `LowerIsBetter` distance matcher, a `Box3D`
  column, and per-match error payloads.
- **Protocols and export** — nuScenes, KITTI, and Waymo 3D detection and tracking,
  with optional Rerun export (`to_rerun()` or an example integration).

## Not planned

- **Caption metrics** (CIDEr, SPICE) and **model-in-the-loop metrics** (CLIPScore,
  FID) — their values depend on a model checkpoint rather than a deterministic
  reference.
- **WordNet bundling** in the wheel.
- **Papers with Code long-tail benchmarks** — legacy VOC 11-point, Flickr30k, LaSOT,
  GOT-10k, optical flow, stereo, PSNR and SSIM, HOI, and scene graphs.
