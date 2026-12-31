# io

Loaders for multi-object tracking benchmarks, returning sequence-backed
[`Dataset`](data.md#dataset) and [`Predictions`](data.md#predictions) objects
ready for [`TrackingEval`](tracking.md).

=== "Python"

    ```python
    from hotcoco import io
    from hotcoco.tracking import TrackingEval

    gt = io.load_mots("data/gt/mots/train")
    pred = io.load_mots_predictions("data/trackers/MyTracker/data", gt=gt)

    ev = TrackingEval("MOTS")
    ev.update_dataset(gt, pred)
    report = ev.compute()
    ```

=== "Rust"

    ```rust
    use std::path::Path;
    use hotcoco::io;
    use hotcoco::tracking::{Benchmark, TrackingEval};

    let gt = io::load_mots(Path::new("data/gt/mots/train"), None)?;
    let pred = io::load_mots_predictions(Path::new("data/trackers/MyTracker/data"), None, Some(&gt))?;

    let mut ev = TrackingEval::new(Some(Benchmark::Mots), 0.5, 0.5)?;
    ev.update_dataset(&gt, &pred)?;
    let report = ev.report()?;
    ```

Each loader returns a single static type (`Dataset` for ground truth,
`Predictions` for model outputs). The [tracking guide](../guide/tracking.md)
covers the folder and JSON layouts, columns, and benchmark clean-up rules.

---

## `load_mot`

=== "Python"

    ```python
    io.load_mot(
        gt_folder: str | os.PathLike[str],
        *,
        seqmap: str | os.PathLike[str] | None = None,
    ) -> Dataset
    ```

    | Parameter | Description |
    |---|---|
    | `gt_folder` | Root folder containing one subfolder per sequence (`{gt_folder}/{seq}/gt/gt.txt` and `{gt_folder}/{seq}/seqinfo.ini`) |
    | `seqmap` | Optional TrackEval seqmap file — one header line, then one sequence name per line. `None` loads every non-hidden subfolder in `gt_folder` |

=== "Rust"

    ```rust
    io::load_mot(gt_folder: &Path, seqmap: Option<&Path>) -> Result<Dataset>
    ```

Reads comma- or whitespace-separated MOTChallenge rows (at least 6 numeric
columns: `frame, id, x, y, w, h`, plus optional `conf`, `class`, and
`visibility`). Populates [`Dataset.sequences`](data.md#dataset) with each
sequence's `Annotations` carrying boxes, `track_ids`, `frame_ids`, and
benchmark clean-up columns (`raw_class_id`, `zero_marked`, `conf`,
`visibility`), with class `1` named `"pedestrian"`.

Raises `FileNotFoundError` for a missing folder, `gt.txt`, `seqinfo.ini`, or
`seqmap`, and `ValueError` for malformed lines, non-numeric or fractional frame
and track ids, a `seqinfo.ini` missing `seqLength`, or frames outside
`1..=seqLength`.

---

## `load_mot_predictions`

=== "Python"

    ```python
    io.load_mot_predictions(
        pred_folder: str | os.PathLike[str],
        *,
        seqmap: str | os.PathLike[str] | None = None,
        gt: Dataset | None = None,
    ) -> Predictions
    ```

    | Parameter | Description |
    |---|---|
    | `pred_folder` | Folder containing `{seq}.txt` prediction files |
    | `seqmap` | Optional TrackEval seqmap file — one header line, then one sequence name per line. When `None` and `gt` is given, reads `gt`'s sequences; when both are `None`, reads every `*.txt` file in `pred_folder` |
    | `gt` | Optional ground-truth `Dataset`. When given, reads only the selected sequences (all of `gt`'s sequences unless `seqmap` narrows them), validates frame indices against each sequence's `num_frames`, and populates `image_ids` aligned to `gt`'s frames |

=== "Rust"

    ```rust
    io::load_mot_predictions(pred_folder: &Path, seqmap: Option<&Path>, gt: Option<&Dataset>) -> Result<Predictions>
    ```

Reads comma- or whitespace-separated MOTChallenge rows (at least 6 columns)
and populates `xywh`, `scores` (column 7, or `1.0` when absent), `track_ids`,
`frame_ids`, and `sequence_names`.

Raises `FileNotFoundError` when `pred_folder` or a required `{seq}.txt` file
is missing, and `ValueError` for malformed rows, too few columns, an invalid
`seqmap`, or out-of-range frames.

---

## `load_mots`

=== "Python"

    ```python
    io.load_mots(
        gt_folder: str | os.PathLike[str],
        *,
        seqmap: str | os.PathLike[str] | None = None,
    ) -> Dataset
    ```

    | Parameter | Description |
    |---|---|
    | `gt_folder` | Root folder containing `{gt_folder}/{seq}/gt/gt.txt` and `{gt_folder}/{seq}/seqinfo.ini` |
    | `seqmap` | Optional TrackEval seqmap file. `None` loads every non-hidden subfolder in `gt_folder` |

=== "Rust"

    ```rust
    io::load_mots(gt_folder: &Path, seqmap: Option<&Path>) -> Result<Dataset>
    ```

Reads space-delimited 6-column MOTS files (`frame id class_id h w rle`) and
validates UTF-8, `frame` in `1..=seqLength`, positive dimensions `(h, w)`, and
every compressed LEB128 RLE mask upfront via
[`Masks.from_rle_strings`](data.md#masks).

Rows with `class_id == 10` become `crowd=True` ignore regions (negative or
shared ignore ids are accepted). Foreground rows become `crowd=False` with their
`track_id` and `class_id`. When present, class `1` is named `"car"`, class `2`
is named `"pedestrian"`, and any other foreground class `k` is named
`"class_{k}"`. Bounding boxes are not computed eagerly on load.

Raises `FileNotFoundError` for missing files or folders and `ValueError` for
invalid `seqinfo.ini`, wrong column counts, malformed RLE strings, or
out-of-range frames.

---

## `load_mots_predictions`

=== "Python"

    ```python
    io.load_mots_predictions(
        pred_folder: str | os.PathLike[str],
        *,
        seqmap: str | os.PathLike[str] | None = None,
        gt: Dataset | None = None,
    ) -> Predictions
    ```

    | Parameter | Description |
    |---|---|
    | `pred_folder` | Folder containing `{seq}.txt` MOTS prediction files |
    | `seqmap` | Optional TrackEval seqmap file — one header line, then one sequence name per line. When `None` and `gt` is given, reads `gt`'s sequences; when both are `None`, reads every `*.txt` file in `pred_folder` |
    | `gt` | Optional ground-truth `Dataset`. When given, reads only the selected sequences (all of `gt`'s sequences unless `seqmap` narrows them), validates frame indices against `num_frames`, and populates `image_ids` aligned to `gt`'s frames |

=== "Rust"

    ```rust
    io::load_mots_predictions(pred_folder: &Path, seqmap: Option<&Path>, gt: Option<&Dataset>) -> Result<Predictions>
    ```

Reads space-delimited 6-column MOTS files and validates every compressed RLE
mask upfront. Sets `scores` to `1.0` and populates `masks`, `labels`,
`track_ids`, `frame_ids`, and `sequence_names`.

Raises `FileNotFoundError` for missing files or folders and `ValueError` for
wrong column counts, malformed RLE strings, an invalid `seqmap`, or
out-of-range frames.

---

## `load_tao`

=== "Python"

    ```python
    io.load_tao(gt_json: str | os.PathLike[str]) -> Dataset
    ```

    | Parameter | Description |
    |---|---|
    | `gt_json` | Path to a TAO or BURST COCO-video ground-truth JSON file |

=== "Rust"

    ```rust
    io::load_tao(gt_json: &Path) -> Result<Dataset>
    ```

Reads a TAO or BURST ground-truth JSON file into a sequence-backed
[`Dataset`](data.md#dataset). Preserves real video ids (`Sequence.id`), real
image ids (`Image.id`), federated `neg_category_ids` and
`not_exhaustive_category_ids` on sequences and frames, and category `frequency`
buckets (`"r"`, `"c"`, `"f"`). Supports `bbox` and `segmentation` (compressed
RLE, uncompressed RLE, and polygons).

Raises `FileNotFoundError` for a missing file and `ValueError` for malformed
JSON, missing required keys, duplicate ids, unknown references, non-finite
values, or invalid masks.

---

## `load_tao_predictions`

=== "Python"

    ```python
    io.load_tao_predictions(
        pred_json: str | os.PathLike[str],
        *,
        gt: Dataset | None = None,
    ) -> Predictions
    ```

    | Parameter | Description |
    |---|---|
    | `pred_json` | Path to a TAO or BURST prediction JSON array |
    | `gt` | Optional ground-truth `Dataset`. When provided, resolves each `image_id` across `gt`'s sequences, checks that `video_id` matches the owning sequence id when present, and populates `sequence_names` and 1-based `frame_ids` |

=== "Rust"

    ```rust
    io::load_tao_predictions(pred_json: &Path, gt: Option<&Dataset>) -> Result<Predictions>
    ```

Reads a JSON array of `{image_id, category_id, track_id, score, bbox?,
segmentation?, video_id?}` records into [`Predictions`](data.md#predictions).

Raises `FileNotFoundError` for a missing file and `ValueError` for malformed
JSON, non-finite scores or boxes, missing score or geometry, invalid masks,
unknown `image_id`, or mismatched `video_id`.

---

## `load_ytvis`

=== "Python"

    ```python
    io.load_ytvis(gt_json: str | os.PathLike[str]) -> Dataset
    ```

    | Parameter | Description |
    |---|---|
    | `gt_json` | Path to a YouTube-VIS ground-truth JSON file (`videos`, `categories`, `annotations`) |

=== "Rust"

    ```rust
    io::load_ytvis(gt_json: &Path) -> Result<Dataset>
    ```

Loads YouTube-VIS video instance segmentation annotations into a
sequence-backed [`Dataset`](data.md#dataset). Each video becomes a
[`Sequence`](data.md#sequence) (`Sequence.id == video["id"]`, name taken from
`video["name"]`, falling back to a unique `file_names[0]` folder prefix or
`str(video["id"])`) with sequential 1-based frame `Image` ids and per-frame
`Annotations` rows (`track_id = ann["id"]`, 1-based `frame_id`, `category_id`,
`crowd`, masks from polygons or compressed/uncompressed RLE, `xywh`, and
`areas`).

Raises `FileNotFoundError` for a missing file, `TypeError` for a non-path
argument, and `ValueError` for malformed JSON, missing required keys,
missing/duplicate ids, unknown video or category references, zero-length videos,
mismatched list lengths, empty tracks, duplicate `(track_id, frame_id)`,
non-finite numbers, or invalid RLEs.

---

## `load_ytvis_predictions`

=== "Python"

    ```python
    io.load_ytvis_predictions(
        pred_json: str | os.PathLike[str],
        *,
        gt: Dataset | None = None,
    ) -> Predictions
    ```

    | Parameter | Description |
    |---|---|
    | `pred_json` | Path to a YouTube-VIS predictions JSON array |
    | `gt` | Optional ground-truth `Dataset`. When provided, resolves `video_id` by `Sequence.id`, validates track length against `seq.num_frames`, fills missing canvas sizes for polygons/uncompressed RLE, and populates `sequence_names` and `image_ids` |

=== "Rust"

    ```rust
    io::load_ytvis_predictions(pred_json: &Path, gt: Option<&Dataset>) -> Result<Predictions>
    ```

Reads a JSON array of `{video_id, category_id, score, segmentations?, bboxes?}`
track entries into [`Predictions`](data.md#predictions), synthesizing 1-based
`track_id`s (`1, 2, ...`) per track entry and expanding non-null frames into
rows. When `gt` is `None`, populates `sequence_ids` and `frame_ids`.

Raises `FileNotFoundError` for a missing file, `TypeError` for an invalid path
or non-`Dataset` `gt`, and `ValueError` for malformed JSON, missing or
non-finite `score`, missing both `segmentations` and `bboxes`, tracks with zero
non-null frames, length mismatches, unknown `video_id` (when `gt` is passed),
non-finite boxes, or invalid masks.
