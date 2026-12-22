# Dataset operations

hotcoco can do more than evaluate — it can reshape your datasets before evaluation starts.

This page uses `Dataset`, a ground truth that reads as a list of images, with its
annotations as numpy columns instead of a dict per object, and `Predictions`, which
holds a model's outputs the same way. Both are immutable: every operation returns a new
object and leaves the original unchanged, so you can chain filter → split → sample in a
single expression.

!!! note "Preview"
    Names, arguments, and return shapes might change before 2.0; see
    [Stability and versions](../getting-started/stability.md). The same operations on
    `COCO` still work and
    [go away in 2.0](../getting-started/stability.md#names-that-go-away-in-20).
    `COCO` itself stays, as the pycocotools class.

---

## Load and read

```python
from hotcoco import Dataset, Predictions

gt = Dataset.load("instances_val2017.json")
pred = Predictions.load("detections.json")

len(gt)                          # 5000 images
image = gt[0]                    # by position; gt.get(image_id=139) by id
image.file_name, image.width, image.height
image.annotations.xyxy           # that image's boxes, shape (n, 4)

gt.annotations.labels            # every object's class, shape (36781,)
gt.annotations.area
gt.classes[1].name               # "person"
```

Brackets take a position or a slice. Everything else is a [`filter`](#filter).

Image ids and labels can be strings instead of numbers, such as a file name and
`"/m/01g317"`, and come back as you passed them; see
[Ids](../api/data.md#ids).

Files that are not quite valid JSON — bare `NaN`/`Infinity` from Python's `json`
module — still load; see
[Loading quirks worth knowing](../getting-started/coco-format.md#loading-quirks-worth-knowing).

!!! tip
    Run `gt.stats()` first to understand your dataset before reshaping it. It returns the
    counts and size summaries listed under [`stats`](../api/coco.md#stats).

[Data model](../api/data.md) has every type and signature, and
[the native API](evaluation.md#the-native-api) evaluates these types.

---

## filter

Subset a dataset to a set of classes, images, or annotations that meet a condition.

```python
gt.filter(labels=1)                      # people only; still 5000 images
gt.filter(labels=[1, 2])                 # people and bicycles; still 5000 images
gt.filter(image_ids=[139, 285])          # those 2 images
gt.filter(lambda a: a.area > 1024)       # no small objects; still 5000 images
```

A class list filters too, and what it leaves goes wherever labels go. Narrow the
ground truth and the predictions alike:

```python
person = gt.classes.filter(name="person")
animals = gt.classes.filter(supercategory="animal")

gt.filter(labels=animals)
pred.filter(labels=animals)
pred.filter(lambda p: p.scores > 0.5).top_k(100)
```

Filtering on `image_ids` selects images. Every other filter drops objects and
keeps every image and the whole class list. An image left empty still belongs in an
evaluation: a prediction on it is a false positive. To drop the emptied images as well,
such as for training, keep the ones that still have an annotation:

```python
people = gt.filter(labels=person)
people = people.filter(image_ids=people.annotations.image_ids)
len(people)                              # 2693 images
```

In a [dataset of videos](../api/data.md#videos), `sequence_ids` selects whole videos, and
`track_ids` keeps one object's annotations over the frames of its video:

```python
video = gt.filter(sequence_ids="MOT17-02-FRCNN")
video.filter(track_ids=3)                # still every frame of the video
```

Conditions given together must all hold:

```python
# Medium people only (32² – 96² px²)
gt.filter(lambda a: (a.area >= 1024) & (a.area <= 9216), labels=person)
```

---

## split

Split a dataset into train/val (or train/val/test) subsets. Images are shuffled
deterministically and partitioned by fraction. Annotations follow their images;
all splits share the full class list.

```python
# 80/20 train/val split
train, val = gt.split(val_frac=0.2, seed=42)

len(train)  # 4000
len(val)    # 1000
```

Add a test set with a second fraction:

```python
train, val, test = gt.split(val_frac=0.15, test_frac=0.15, seed=42)
# train ~70%, val ~15%, test ~15%
```

A dataset of videos is split by video, so no two parts share one, and `val_frac` is a
fraction of the videos. [`sample`](#sample) picks whole videos too.

The same `seed` always produces the same split — important for reproducibility
across experiments. The guarantee holds per installed hotcoco version (not across
`rand` upgrades or 32-bit targets), so pin a split for a paper by saving the split
files or image IDs, not just the seed.

---

## sample

Draw a random subset of images (with their annotations). Useful for quick
iteration during development without running full-dataset evaluation.

```python
subset = gt.sample(n=500, seed=0)        # 500 images
subset = gt.sample(frac=0.1, seed=0)     # or by fraction
```

Like `split`, the sample is deterministic for the same seed.

---

## concat

Combine multiple annotation files into one. Common when annotations arrive in
separate batches or from separate labeling jobs.

```python
batch1 = Dataset.load("batch1.json")
batch2 = Dataset.load("batch2.json")

combined = Dataset.concat([batch1, batch2])
len(combined)                            # len(batch1) + len(batch2)
```

Every dataset needs the same classes, by name and supercategory; `ValueError` names
the first difference. Every image keeps its id, so predictions still find their images,
and two datasets that share an image id raise `ValueError`.

---

## map_labels

Renumber or merge classes. `None` drops one. Apply the same mapping to the
predictions:

```python
mapping = {2: 1, 3: None}                # bicycles become people; cars are dropped
gt2 = gt.map_labels(mapping)
pred2 = pred.map_labels(mapping)
```

---

## save

Write a `Dataset` back to a JSON file. The output format is
standard COCO JSON, readable by any tool that accepts COCO annotations.

```python
gt.filter(labels=person).sample(n=1000, seed=0).save("person_sample.json")
```

---

## convert

Convert between COCO and other annotation formats:

| Format | Direction | Method |
|--------|-----------|--------|
| YOLO | COCO ↔ YOLO | `to_yolo()` / `from_yolo()` |
| Pascal VOC | COCO ↔ VOC | `to_voc()` / `from_voc()` |
| CVAT | COCO ↔ CVAT | `to_cvat()` / `from_cvat()` |
| DOTA | COCO ↔ DOTA | `to_dota()` / `from_dota()` |
| Open Images | COCO ↔ CSV | `to_oid()` / `from_oid()` |

Each `to_*` method returns a stats dict recording what was written and what was
skipped, by reason (`skipped_crowd`, `skipped_no_bbox`, …) — records the target
format cannot express are counted, never silently dropped, while malformed
*input* raises an error naming the file and position. The signatures are under
[Other formats](../api/data.md#formats). Full field mappings,
category-ordering rules, and return shapes are in
the [`convert` API reference](../api/coco.md#convert).

### YOLO

```python
from hotcoco import Dataset

gt = Dataset.load("instances_val2017.json")
gt.to_yolo("labels/val2017/")     # one .txt per image + data.yaml

# Round-trip — images_dir restores real image dimensions, read from the image files
gt2 = Dataset.from_yolo("labels/val2017/", images_dir="images/val2017/")
gt2.save("reconstructed.json")
```

Bbox values round-trip to the six decimals YOLO labels are written with: within
0.001 px at typical image sizes. YOLO coordinates are normalized to the image size, so both
directions need real dimensions — `images_dir` is how the import gets them. What
[`from_yolo`](../api/coco.md#from_yolo) accepts in `data.yaml` and how it names
images is in the API reference.

### Pascal VOC

```python
gt.to_voc("voc_output/")          # Annotations/<stem>.xml + labels.txt
gt2 = Dataset.from_voc("voc_output/")
```

VOC is bbox-only and writes integer pixel coordinates in the devkit's 1-based
inclusive convention, which hotcoco applies in both directions, so a
COCO→VOC→COCO round-trip is bounded only by the integer rounding on export. The
coordinate formula and the `iscrowd`/`<difficult>` mapping are in
[`to_voc`](../api/coco.md#to_voc) and [`from_voc`](../api/coco.md#from_voc).

### CVAT

```python
gt.to_cvat("annotations.xml")     # CVAT for Images 1.1, single XML file
gt2 = Dataset.from_cvat("annotations.xml")
```

Bounding boxes and polygon segmentations convert in both directions; shapes
COCO cannot express are skipped and counted — [`from_cvat`](../api/coco.md#from_cvat)
lists which.

### DOTA {#dota}

DOTA is the aerial-detection benchmark's label format: one text file per image,
each line holding the 8 corner coordinates of a rotated box, then the category
name and a difficulty flag. It is the usual source of data for
[OBB evaluation](evaluation.md).

```python
gt.to_dota("labelTxt/")           # one .txt per image
gt2 = Dataset.from_dota("labelTxt/", images_dir="images/")
```

Corner coordinates are written to one decimal place, which bounds a
COCO→DOTA→COCO round-trip at ≤0.1 px per coordinate. An imported dataset
evaluates as `"obb"` or as `"box"`, because [`from_dota`](../api/coco.md#from_dota)
fills in the axis-aligned envelope as well.

Categories are numbered in the order the label files first use them, reading
the files in name order. Pass
`classes=[...]` to fix the numbering instead — two splits of one dataset
otherwise disagree on IDs whenever a class is missing from one of them.

### Open Images {#open-images}

Open Images ships CSV rather than JSON, with coordinates normalized to `[0, 1]`:

```python
from hotcoco import Dataset, Predictions
from hotcoco.detection import DetectionEval

gt = Dataset.from_oid(
    "challenge-2019-validation-detection-bbox.csv",
    class_descriptions="class-descriptions-boxable.csv",
)
ev = DetectionEval("box", protocol="openimages")
ev.update(gt, Predictions.from_oid("predictions.csv"))
```

The file's own ids are the ids, so the ground truth and the predictions each load by
themselves. `class_descriptions` is optional and gives the classes their names.

`IsGroupOf` boxes become the `group_of` column, which
[Open Images evaluation](lvis-open-images.md) matches by IoA rather than IoU.

!!! note "Image dimensions are optional, with one consequence"

    Open Images CSVs don't record pixel sizes. Without `images_dir`, boxes stay
    in `[0, 1]` against a 1×1 image. IoU and IoA are ratios of areas scaled
    identically on both axes, so Open Images AP is unaffected — but absolute
    areas, and therefore the small/medium/large ranges, are meaningless in that
    mode. Pass `images_dir` to both if you need them.

---

## healthcheck

Validate a dataset for common issues before training or evaluation. The healthcheck
runs layers of checks, each catching progressively subtler problems:

1. **Structural** — duplicate IDs, orphaned annotation references (errors)
2. **Quality** — degenerate bboxes, zero-area annotations, out-of-bounds, extreme aspect ratios, near-duplicates (warnings)
3. **Distribution** — category imbalance, low/zero-instance categories (warnings)
4. **Compatibility** — GT/DT image/category mismatches (the CLI, with `--dt`)

```python
from hotcoco import Dataset

report = Dataset.load("annotations.json").healthcheck()

for f in report["errors"]:
    print(f"ERROR [{f['code']}] {f['message']}")
for f in report["warnings"]:
    print(f"WARN  [{f['code']}] {f['message']}")

print(f"Images: {report['summary']['num_images']}")
print(f"Imbalance: {report['summary']['imbalance_ratio']:.1f}x")
```

To check detections against the ground truth as well, run
`coco healthcheck annotations.json --dt detections.json`.

---

## CLI

All operations are available as `coco` subcommands — no Python required
beyond the initial install. See the [CLI reference](../cli.md) for full flag
documentation.

```bash
coco filter  instances_val2017.json --cat-ids 1 -o person.json
coco split   person.json --val-frac 0.2 -o splits/person
coco sample  person.json --n 500 --seed 0 -o person_sample.json
coco merge   batch1.json batch2.json -o combined.json
coco convert --from coco --to yolo --input instances_val2017.json --output labels/
coco convert --from yolo --to coco --input labels/ --output reconstructed.json
coco healthcheck annotations.json --dt detections.json
coco eval --gt annotations.json --dt detections.json --healthcheck   # pre-flight check
```

`coco healthcheck` has an exit status a CI step can gate on — see
[`coco healthcheck`](../cli.md#coco-healthcheck).
