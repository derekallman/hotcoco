# One-time environment setup (run this first, before anything else)
setup:
    uv sync --all-extras
    # rust-analyzer backs editor/LSP code intelligence. It is not in
    # rust-toolchain.toml on purpose (that would make CI download it too), and a
    # channel bump drops it, so re-run `just setup` after bumping. Note
    # ~/.cargo/bin/rust-analyzer is a rustup proxy: `which` finds it even when
    # the component is missing, so absence only shows up as a failed spawn.
    rustup component add rust-analyzer

# Build the Python extension (required before running any Python scripts)
# Run `just setup` first if maturin is missing.
build:
    uv run maturin develop --release

# Run all tests: cargo test + the whole Python suite (tests/, what CI runs)
test: build
    cargo test
    uv run pytest -x --tb=short

# Run hypothesis-based parity fuzzer (slow — for bug hunting, not CI)
fuzz: build
    uv run pytest tests/fuzz_parity.py -v -x --tb=short

# Fuzz in-memory spellings of one dataset against pycocotools (~1 min)
fuzz-dropin: build
    uv run pytest tests/fuzz_dropin.py -x -q -p no:cacheprovider

# Fuzz torchmetrics' MeanAveragePrecision with hotcoco swapped in, as RF-DETR
# runs it, against the pycocotools backend (~2 min)
fuzz-torchmetrics: build
    uv run --group torchmetrics python scripts/fuzz_torchmetrics.py

# Verify metric parity vs pycocotools on COCO val2017
parity: build
    uv run python scripts/parity.py

# Verify panoptic parity vs panopticapi on COCO panoptic val2017 (needs data/)
parity-panoptic: build
    uv run python scripts/parity_panoptic.py

# Generate evaluation report PDF — just report [type=bbox|segm|kpt]
report type="bbox": build
    uv run python scripts/report.py --type {{type}}

# Run performance benchmarks
bench: build
    uv run python scripts/bench.py

# Benchmark boxes passed as in-memory arrays (RF-DETR's compute() shape)
bench-arrays: build
    uv run python scripts/bench.py --workload arrays --impls vernier hotcoco

# Benchmark files of detections shaped like a model's: 100 per image, real mask shapes
bench-model: build
    uv run python scripts/bench.py --workload model --threads 1
    uv run python scripts/bench.py --workload model

# Dump every result array to FILE, or compare two dumps bit for bit
results-dump file:
    uv run python scripts/same_results.py dump {{file}}

results-compare a b:
    uv run python scripts/same_results.py compare {{a}} {{b}}

# Download COCO val2017 annotations + generate parity result files (~240 MB)
download-coco:
    uv run python scripts/download_coco.py

# Download Objects365 validation set from HuggingFace (~220 MB, requires polars)
download-o365:
    uv run python scripts/download_o365.py

# Download COCO panoptic val2017 (35 MB, fetched by byte range out of the
# 860 MB archive) + generate perturbed predictions for `just parity-panoptic`
download-panoptic:
    uv run python scripts/download_panoptic.py

# Download everything needed for all benchmarks
download-all: download-coco download-o365 download-panoptic

# Preview docs locally (installs zensical via uv tool if needed)
docs:
    uv tool install zensical --quiet
    zensical serve -o

# Check every internal docs link, heading anchor, and nav entry resolves
docs-links:
    uv run python scripts/check_docs_links.py

# Lint (warnings are errors, matches CI)
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Dependency audit (advisories/licenses/bans) — matches the CI cargo-deny gate.
# Requires cargo-deny: `cargo install cargo-deny`.
audit:
    cargo deny check

# Public Rust API check against the last published release.
# The 1.0 rewrite moves nearly every type between modules while promising the
# crate-root paths keep resolving; this is the mechanical proof of that, rather
# than re-reading lib.rs by hand.
#
# The baseline is deliberately NOT pinned. cargo-semver-checks compares the
# working tree against the newest version on crates.io and only reports a
# failure when the version bump is too small for the API change — so pinning an
# old baseline silently kills the check. Against a pinned 0.5.0, every release
# from 1.0.0 onward reads as a major bump, which permits any removal: the run
# reports "no semver update required" after executing *zero* checks.
#
# Pass a baseline explicitly only to answer a specific question, e.g.
#   just semver --baseline-version 0.5.0
# which is how the 1.0 Tier-2 audit was run while the tree was still 0.5.0.
#
# Requires cargo-semver-checks: `cargo install cargo-semver-checks --locked`.
semver *ARGS:
    cargo semver-checks check-release -p hotcoco {{ARGS}}

# Format all Rust code
fmt:
    cargo fmt --all

# Check formatting without modifying (matches CI)
fmt-check:
    cargo fmt --all -- --check

# Format Python code
py-fmt:
    uv run pre-commit run ruff-format --all-files

# Lint Python code
py-lint:
    uv run pre-commit run ruff-check --all-files

# Run every pre-commit hook (hygiene, Ruff, typos) over the whole tree, as CI does
hooks:
    uv run pre-commit run --all-files

# Regenerate the Open Images fixtures from the TF reference (needs network)
gen-oid-fixtures: build
    uv run python scripts/gen_oid_fixtures.py

# Regenerate the semantic segmentation fixtures from mmseg, torchmetrics, and
# detectron2 (needs network and the torch in the `torchmetrics` dependency group)
gen-semantic-fixtures: build
    PYTHONPATH=scripts uv run --with torchmetrics python scripts/gen_semantic_fixtures.py

# Verify TIDE error-type parity vs tidecv (needs data/)
parity-tide: build
    uv run python scripts/parity_tide.py

# Verify Detectron2's and MMDetection's own evaluators give the same numbers on
# hotcoco as on pycocotools and lvis-api (needs data/; first run builds the env)
parity-frameworks *cases: build
    #!/usr/bin/env bash
    set -euo pipefail
    [ -x .venv-frameworks/bin/python ] || just setup-frameworks
    .venv-frameworks/bin/python scripts/parity_frameworks.py {{cases}}

# Build .venv-frameworks for `just parity-frameworks`: Detectron2 and
# MMDetection in their own environment, so neither's pins reach the project's.
# It reads torch, numpy, pycocotools, lvis, and hotcoco from .venv through a
# .pth file instead of installing a second torch (about 2 GB). Detectron2 is
# pinned to the commit last compared; it compiles, which takes a minute.
setup-frameworks:
    #!/usr/bin/env bash
    set -euo pipefail
    rm -rf .venv-frameworks
    uv venv .venv-frameworks --python .venv/bin/python -q
    site=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf '%s\n%s\n' "$site" "$PWD/python" > "$(.venv-frameworks/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/project.pth"
    export VIRTUAL_ENV="$PWD/.venv-frameworks"
    uv pip install -q --no-deps mmengine mmcv-lite==2.1.0 mmdet==3.3.0
    uv pip install -q addict yapf termcolor rich pyyaml terminaltables shapely scipy six tqdm matplotlib \
        opencv-python-headless setuptools wheel fvcore iopath yacs omegaconf hydra-core tabulate cloudpickle
    uv pip install -q --no-deps --no-build-isolation \
        "git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363"
    .venv-frameworks/bin/python -c 'import torch, hotcoco, mmdet, detectron2; print("frameworks env ready: mmdet", mmdet.__version__, "detectron2", detectron2.__version__)'

# Regenerate the tracking fixtures (tests/fixtures/trackeval_expected.json) by
# running TrackEval's own Evaluator on synthetic MOTChallenge sequences (first
# run builds the env; needs network)
gen-tracking-fixtures:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -x .venv-trackeval/bin/python ] || just setup-trackeval
    .venv-trackeval/bin/python scripts/gen_tracking_fixtures.py

# Regenerate the MOTS fixtures (tests/fixtures/mots_expected.json) by running
# TrackEval's MOTSChallenge Evaluator on synthetic MOTS sequences (first run
# builds .venv-trackeval; needs network)
gen-mots-fixtures:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -x .venv-trackeval/bin/python ] || just setup-trackeval
    .venv-trackeval/bin/python scripts/gen_mots_fixtures.py

# Regenerate the TAO/BURST fixtures (tests/fixtures/tao_expected.json) by
# running TrackEval's TAO Evaluator (and BURST mask metrics) on synthetic
# sequences (first run builds .venv-trackeval; needs network)
gen-tao-fixtures:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -x .venv-trackeval/bin/python ] || just setup-trackeval
    .venv-trackeval/bin/python scripts/gen_tao_fixtures.py

# Regenerate the YouTube-VIS fixtures (tests/fixtures/ytvis_expected.json) by
# running TrackEval's YouTubeVIS Evaluator (and bbox TrackMAP) on synthetic
# sequences (first run builds .venv-trackeval; needs network)
gen-ytvis-fixtures:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -x .venv-trackeval/bin/python ] || just setup-trackeval
    .venv-trackeval/bin/python scripts/gen_ytvis_fixtures.py

# Build .venv-trackeval for `just gen-tracking-fixtures`: TrackEval pinned to
# the commit last compared, in its own environment because it calls `np.float`
# and `np.int`, which numpy 1.24 removed. Python 3.11 is the newest numpy 1.23
# has wheels for. scipy is pinned because its linear_sum_assignment picks among
# tied optima, and that choice reaches HOTA and CLEAR.
setup-trackeval:
    #!/usr/bin/env bash
    set -euo pipefail
    rm -rf .venv-trackeval
    uv venv .venv-trackeval --python 3.11 -q
    uv pip install -q --python .venv-trackeval/bin/python numpy==1.23.5 scipy==1.15.3 \
        "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"
    .venv-trackeval/bin/python -c 'import numpy, scipy, trackeval; print("trackeval env ready: numpy", numpy.__version__, "scipy", scipy.__version__)'

# Fuzz oriented-box IoU against shapely
fuzz-obb: build
    uv run pytest tests/fuzz_obb.py -v -x --tb=short

# Diff per-(image, category) matching decisions against pycocotools for one
# fixture, with a printed report. `tests/test_adversarial.py` runs the same two
# levels over the whole corpus as part of `just test`.
adversarial fixture: build
    uv run python scripts/adversarial_harness.py {{fixture}}

# Regenerate frozen test oracles (needs scipy/shapely/sklearn/netcal transiently)
gen-fixtures: build
    uv run --with scipy python scripts/gen_assign_fixtures.py
    uv run --with shapely python scripts/gen_obb_fixtures.py
    uv run --with scikit-learn --with netcal python scripts/gen_metrics_fixtures.py
    uv run python scripts/gen_val2017_baseline.py

# Report what target/ is costing, broken down by profile
disk:
    @du -sh target 2>/dev/null || echo "target/ does not exist"
    @du -sh target/* 2>/dev/null | sort -rh || true
    @echo "stray .o files in debug/deps: $(find target/debug/deps -maxdepth 1 -name '*.o' 2>/dev/null | wc -l | tr -d ' ')"

# Cargo has no eviction policy — stale artifacts are never removed, so a
# long-lived working copy only grows. Safe to run anytime: it costs a rebuild
# and nothing else. The compiled Python extension lives at
# python/hotcoco/hotcoco.abi3.so, outside target/, so `import hotcoco` keeps
# working across a clean.
# Reclaim target/ (costs one rebuild, nothing else)
clean:
    cargo clean
    @echo "target/ cleared. Next cargo/just command rebuilds."
