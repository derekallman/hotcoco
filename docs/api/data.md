# Data model

The types the native API reads: a `Dataset` of ground truth, a model's
`Predictions`, and the pieces they are made of.

```python
from hotcoco import Annotations, Class, Classes, Dataset, Image, Masks, Predictions, Sequence
```

!!! note "Preview"
    New in 1.6. Names, arguments, and return shapes might change before 2.0;
    see [Stability and versions](../getting-started/stability.md). [`COCO`](coco.md)
    stays, with pycocotools' names.

| Type | What it is |
|---|---|
| [`Dataset`](#dataset) | A ground truth: a list of images, the class list, and every annotation |
| [`Image`](#image) | One image of a dataset and its annotations |
| [`Sequence`](#sequence) | One video of a dataset: its frames in order |
| [`Annotations`](#annotations) | Labeled objects as equal-length columns |
| [`Predictions`](#predictions) | The same columns plus `scores` |
| [`Masks`](#masks) | A batch of masks |
| [`Classes`](#classes), [`Class`](#class) | The class list, keyed by label, and one entry of it |

The notation is the same on every type:

- **An attribute reads.** `gt.annotations.xyxy` is a new numpy array on every
  read, so editing it changes nothing in the dataset.
- **Brackets take a position or a slice**, never an id or a condition. `gt[0]`
  is the first image, and `gt[10:20]` is a `Dataset` of ten. Anything else
  raises `TypeError`, and a position out of range raises `IndexError`.
- **A condition goes through `filter`.**
- **Nothing changes in place.** Every type is immutable, and each method that
  narrows or reshapes one returns a new object. One `Dataset` can feed several
  evaluators.

A label is the category `id` of a COCO file. Every type pickles.
[Dataset operations](../guide/datasets.md) has worked
examples, and [detection](detection.md) has the evaluator that reads these
types.

In Rust, the same types are in `hotcoco::data`. An id is a `u64` there, and
`IdNames` has the text of one that is a string.

### Ids

An image id, a label, an annotation id, and the ids of a video and a track are
each an `int` or a `str`. You get back what you pass:

```python
pred = Predictions(
    image_ids=["0001eeaf4aed83f9", "0001eeaf4aed83f9"],
    labels=["/m/0k4j", "/m/01g317"],
    xyxy=boxes,
    scores=scores,
)
pred.filter(labels="/m/0k4j").image_ids    # array(['0001eeaf4aed83f9'], dtype=object)
```

- **`1` and `"1"` are two ids.** A column or a dataset whose image ids are part
  numbers and part strings raises `ValueError`, and so does an evaluator whose
  ground truth and predictions differ in kind. The same goes for each other
  kind of id. Labels can be numbers where image ids are strings. Track ids alone
  can differ: a tracker's are its own.
- **A lookup takes the kind the data has.** `gt.filter(labels="person")`, where
  the labels are numbers, raises `TypeError`. `"person"` is that class's name:
  `gt.filter(labels=gt.classes.filter(name="person"))`.
- **A column of strings is an `object` array of `str`**, so `rows.labels == "cat"`
  works as it does on numbers. A column of numbers is `int64`.
- **Images are evaluated in the order of their ids**: numbers by value, and
  strings as Python sorts them. The order ranks equal scores, so AP can move
  slightly when images are given ids that sort in another order.

A number is a whole number from 0 up; `1.0` is read as `1`. [`COCO`](coco.md),
like pycocotools, takes only numbers.

---

## `Dataset`

A ground truth. It reads as a list of images: `len(gt)`, `gt[0]`, `gt[10:20]`,
and `for image in gt`.

```python
gt = Dataset.load("instances_val2017.json")
len(gt)                      # 5000 images
gt[0]                        # the first Image
gt.get(image_id=139)         # the Image with that id
gt.annotations.labels        # every object's class
gt.classes[1].name           # "person"
```

### Constructors

| Constructor | Description |
|---|---|
| `Dataset.load(path)` | A COCO annotation file. LVIS files are COCO-shaped and load the same way. `FileNotFoundError` for a missing file, `ValueError` for one that is not COCO JSON |
| `Dataset.from_dict(data)` | A dict with `images`, `annotations`, and `categories` lists, as a COCO file holds them. `ValueError` naming the record and field of a bad value |

For the constructors of the other formats, see [Other formats](#formats).

What loading notices and keeps is a
[`DatasetWarning`](../guide/results.md#filtering-the-warnings): duplicate
annotation ids, classes that share a name, a segmentation that cannot be read
as a mask.

### Videos {#videos}

A COCO file with a `videos` list is a video dataset: each of its images is a frame.
[`Dataset.sequences`](#sequence) has the videos. These keys are read beside COCO's own:

| Record | Key | Description |
|---|---|---|
| video | `id` | Required |
| | `name`, `width`, `height`, `frame_rate` | Optional |
| | `neg_category_ids`, `not_exhaustive_category_ids` | The LVIS lists of a video, as TAO has them |
| image | `video_id` | The video the frame is in. Required on every image |
| | `frame_index` | The frame's number in its video, a whole number from 0 up. When no frame of a video has one, they are numbered from 0 in file order. `ValueError` when only some of them have it |
| annotation | `track_id` | The object the annotation follows. The same id in another video is another object. Read with or without `videos` |
| | `visibility` | How much of the object can be seen, from 0 to 1 |
| | `ignore` | Whether a [tracking protocol](../guide/tracking.md#what-each-protocol-cleans-up) leaves the object out |

An annotation with a `track_id` can leave out its `category_id`, when all of them do:
the dataset then has no labels. A results record names its image by `image_id`, or by
`video_id` and `frame_index`. [`COCO`](coco.md) reads no videos: these keys stay on its
records, as in pycocotools.

### Reading

| Member | Returns | Description |
|---|---|---|
| `len(gt)` | `int` | The number of images |
| `gt[i]` | `Image` | The image at position `i` |
| `gt[a:b]` | `Dataset` | Those images, with their annotations and the whole class list |
| `get(*, image_id)` | `Image` | The image with that id. `KeyError` when no image has it |
| `sequences` | `list[Sequence]` | The [videos](#videos), in file order. Empty for a dataset of stills |
| `get(*, sequence_id)` | `Sequence` | The video with that id. `KeyError` when no video has it |
| `annotations` | `Annotations` | Every object, in file order |
| `classes` | `Classes` | The class list |
| `to_dict()` | `dict` | A new COCO-shaped dict, key for key what `save` writes |
| `save(path)` | `None` | Write COCO JSON. Each record is written with the keys it holds, so a file that was loaded is written back as it was. `ValueError` for a NaN or infinity among the annotations, which JSON cannot hold |

### Other formats {#formats}

A `from_*` constructor loads another annotation format, and a `to_*` method
writes one.

| Format | Load | Write |
|---|---|---|
| YOLO | `Dataset.from_yolo(yolo_dir, images_dir=None)` | `to_yolo(output_dir)` |
| Pascal VOC | `Dataset.from_voc(voc_dir)` | `to_voc(output_dir)` |
| CVAT for Images 1.1 | `Dataset.from_cvat(cvat_path)` | `to_cvat(output_path)` |
| DOTA | `Dataset.from_dota(label_dir, images_dir=None, classes=None)` | `to_dota(output_dir)` |
| Open Images CSV | `Dataset.from_oid(csv_path, class_descriptions=None, images_dir=None)` | `to_oid(output_csv)` |
| MOTChallenge | [`Dataset.from_mot(gt_folder)`](#motchallenge) | |

```python
gt = Dataset.from_yolo("labels/val2017/", images_dir="images/val2017/")
gt.to_voc("voc/")    # {'images': 5000, 'annotations': 36335, ...}
```

They are the converters of [`COCO`](coco.md#convert), which describes each
format but [MOTChallenge](#motchallenge), and they read and write the same data. The
differences:

- **A path is a `str` or an `os.PathLike`.**
- **`from_dota` takes `classes`**, the class names in the order to number them,
  where `COCO.from_dota` takes `categories`.
- **`from_oid` keeps the ids of the file.** An image's id is its `ImageID`, and
  a label is a `LabelName` such as `"/m/0cmf2"`. `class_descriptions` gives a
  class its name. `to_oid` writes [string ids](#ids) as they are. For ids that
  are numbers, it writes the stems of the file names and the class names.

A `to_*` method returns a dict of counts: what it wrote, and what the format
cannot hold, under `skipped_*` keys.

The other formats have no ids of their own. Loading one numbers its images and
annotations from 1, and an image's name is its `file_name`. Writing one numbers
the classes, so labels that are strings are numbered in the order of the class
list.

An Open Images CSV has no row for an image without objects, so `from_oid`
cannot know of one. A prediction on such an image is left out of an
evaluation, with a `DatasetWarning`.

### MOTChallenge {#motchallenge}

`Dataset.from_mot(gt_folder)` reads the ground truth of MOT15, MOT16, MOT17, MOT20, and
data in the same layout, as a [video dataset](#videos). `Predictions.from_mot(pred_folder)`
reads a tracker's results. The [tracking
guide](../guide/tracking.md#evaluate-a-motchallenge-folder) shows the folders.

- **A video's id is its name**: the folder's in the ground truth, and the file's without
  `.txt` in the results. Both are read in name order, hidden ones left out.
- **Every frame is an image**, as many as `seqLength` in `seqinfo.ini` says. The images are
  numbered from 1 over all the videos, and `frame_id` is the file's number, from 1.
- **Column 7** is the confidence. In the ground truth it says whether to evaluate the
  row: `ignore` is `True` where it is 0, or a fraction below 1. In the results it is
  the score.
- **Column 8** is the class. There are no labels when no row has a class: in most trackers'
  files it is -1, and in MOT15's ground truth it is a position in the world. `classes`
  has MOTChallenge's 13 names. When some rows of the results have a class, the others are
  pedestrians.
- **Column 9** of a ground truth is `visibility`.

A file is comma-separated, or whitespace-separated on a line with no comma. Rows need 6
columns. `FileNotFoundError` names a missing folder or file. `ValueError` names the row or
line that is not numbers, has a negative or fractional frame or id, or has a frame past
`seqLength`, and a folder where some videos have classes, or some results have scores,
and others do not. There is no `to_mot`; `save` writes a COCO file.

### `filter`

```python
filter(
    condition=None, /, *,
    image_ids=None, labels=None, sequence_ids=None, track_ids=None,
) -> Dataset
```

| Parameter | Description |
|---|---|
| `condition` | A boolean array with one entry per annotation, or a function that is called with `gt.annotations` and returns one, such as `lambda a: a.area > 1024` |
| `image_ids` | One image id or any iterable of them |
| `labels` | One label, any iterable of them, or a `Classes` |
| `sequence_ids` | One video's id or any iterable of them |
| `track_ids` | One track id or any iterable of them. A track id means something only within its video, so on a dataset of several videos it needs `sequence_ids` beside it |

**`image_ids` and `sequence_ids` select images**: the others are dropped with their
annotations, and so is a video with no frame left.
**Every other condition drops annotations and keeps every image**, one left
with no annotations included, because a prediction on such an image is still a
false positive. The class list is always kept whole. Conditions given together
must all hold.

```python
gt.filter(image_ids=[139, 285])           # 2 images
gt.filter(labels=[1, 2])                  # 5000 images, people and bicycles only
gt.filter(lambda a: a.area > 1024)        # 5000 images, no small objects
```

A frame keeps its number when the frames before it are dropped.

### Reshaping

| Method | Returns | Description |
|---|---|---|
| `split(val_frac=0.2, test_frac=None, seed=42)` | `(train, val)` or `(train, val, test)` | Shuffle the images by `seed` and deal them into parts. The same images land in the same part as with [`COCO.split`](coco.md#split). `ValueError` for a fraction outside 0 to 1, two that add up to more than 1, or a negative `seed` |
| `sample(n=None, frac=None, seed=42)` | `Dataset` | `n` random images, or the fraction `frac`, with their annotations: the images [`COCO.sample`](coco.md#sample) picks. An `n` over the number of images gives every image. `ValueError` for a negative `n` or `seed`, and when both `n` and `frac` are given or neither is |
| `Dataset.concat(datasets)` | `Dataset` | The images and annotations of every dataset, in order, as one dataset. Images keep their ids, so a prediction still names its image; [`COCO.merge`](coco.md#merge) gives images new ids instead. Every dataset needs the first one's classes, by name and supercategory. One that numbers them differently is relabeled to the first one's labels, so relabel its predictions too, with `map_labels`. Annotation ids are offset when two annotations share one. `ValueError` when the class lists differ, when two datasets have an image with the same id, and when two annotations share an id that is a string |
| `map_labels(mapping)` | `Dataset` | Relabel: `mapping` gives a label its new label, or `None` to drop its annotations and its class. A label it does not list stays. Labels can go from numbers to strings, or back, when `mapping` lists them all. `KeyError` naming every label of `mapping` that is not a class |

Each part of a split, and a sample, keeps its images and annotations in file
order and the whole class list.

On a [video dataset](#videos), `split` and `sample` pick whole videos: `val_frac`, `n`,
and `frac` count videos, not frames. `concat` joins the videos of every dataset, and
raises `ValueError` when two have a video with the same id, and when only some of the
datasets have videos.

Two datasets are equal with `==` when they hold the same images, classes,
annotations, `info`, and licenses, each in the same order. Every type on this
page compares by value, which makes each of them unhashable. A NaN equals
nothing, as in numpy.

`map_labels` moves a class with its annotations. When the new label is a class
that stays, the annotations join it; otherwise the class is renumbered and
keeps its name. Every entry applies at once, so `{1: 2, 2: 1}` swaps two
labels. [`Predictions.map_labels`](#predictions) relabels predictions by the
same mapping.

### Inspecting

| Method | Returns | Description |
|---|---|---|
| `stats()` | `dict` | Counts and size summaries: the dict [`COCO.stats`](coco.md#stats) returns for the same data. A video dataset adds `sequence_count`, `track_count`, `frames_per_sequence`, and `track_length`, the last two with `min`, `max`, `mean`, and `median` |
| `healthcheck()` | `dict` | Structural errors and quality warnings: the dict [`COCO.healthcheck`](coco.md#healthcheck) returns, with `errors`, `warnings`, and `summary`. A video dataset adds two errors: `duplicate_track_id`, one track twice in a frame, and `duplicate_frame_id`, one number on two frames of a video |

---

## `Image`

One image of a dataset. Read one by position, `gt[0]`, or by id,
`gt.get(image_id=139)`; there is no constructor.

| Attribute | Type | Description |
|---|---|---|
| `id` | `int \| str` | The image's id, which annotations and predictions carry in `image_ids` |
| `file_name` | `str \| None` | The file name, or `None` when the file gives none |
| `width`, `height` | `int \| None` | The size in pixels, or `None` when the file gives none |
| `annotations` | `Annotations` | The objects on this image |
| `absent_labels` | `list[int]` or `list[str]` | LVIS: the classes known to be absent from this image. A file calls them `neg_category_ids` |
| `partial_labels` | `list[int]` or `list[str]` | LVIS: the classes not fully labeled in this image. A file calls them `not_exhaustive_category_ids` |
| `license`, `coco_url`, `flickr_url`, `date_captured` | `int \| None`, `str \| None` | The COCO fields of those names, or `None` |
| `sequence_id` | `int \| str \| None` | The video this image is a frame of, or `None` in a dataset of stills |
| `frame_id` | `int \| None` | The frame's number in its video, or `None` in a dataset of stills |
| `extra` | `dict` | The keys of the image record outside the COCO schema, as a new dict |

---

## `Sequence`

One video of a [video dataset](#videos). Read one from `gt.sequences`, or by id,
`gt.get(sequence_id="MOT17-02-FRCNN")`; there is no constructor. It reads as a list of its
frames in the order of their numbers, each an [`Image`](#image): `len(seq)`, `seq[0]`,
`seq[10:20]`, and `for image in seq`. A slice is a plain list, because a `Sequence` is
always the whole video.

```python
gt = Dataset.from_mot("data/gt/mot_challenge/MOT17-train")
seq = gt.get(sequence_id="MOT17-02-FRCNN")
len(seq), seq.frame_rate         # (600, 30.0)
seq[0].annotations.track_ids     # the tracks in its first frame
gt.filter(sequence_ids=seq.id, track_ids=3)    # one track, over every frame of its video
```

| Attribute | Type | Description |
|---|---|---|
| `id` | `int \| str` | The video's id |
| `name` | `str \| None` | Its name, or `None` when the file gives none, as for the next three |
| `width`, `height` | `int \| None` | The size in pixels |
| `frame_rate` | `float \| None` | Frames per second |
| `annotations` | `Annotations` | Every object of the video, in file order |
| `absent_labels`, `partial_labels` | `list[int]` or `list[str]` | The LVIS lists of the video, as on an [`Image`](#image) |
| `extra` | `dict` | The keys of the video record that no attribute has, as a new dict |

---

## `Annotations`

Labeled objects as equal-length columns: row `i` of every column describes
object `i`. `gt.annotations` holds a whole dataset's and `gt[0].annotations`
one image's. There is no column for oriented boxes yet: a `Dataset` or
`Predictions` read from records keeps them and a
[`DetectionEval("obb")`](detection.md) run scores them, but they cannot be
read back as an array or given as one. Make one from arrays for a
[validation loop](detection.md#update):

```python
Annotations(
    *,
    labels=None,
    xyxy=None, xywh=None, cxcywh=None,
    masks=None,
    image_ids=None,
    crowd=None,
    area=None,
    keypoints=None,
    group_of=None,
    track_ids=None,
    visibility=None,
    ignore=None,
)
```

| Parameter | Description |
|---|---|
| `labels` | The class of each object. Objects for tracking can go without; [`DetectionEval`](detection.md) needs them |
| `xyxy`, `xywh`, `cxcywh` | The boxes, shape `(n, 4)`. The keyword names the layout: corners, COCO's `[x, y, width, height]`, or center and size. Give at most one; two raise `TypeError` |
| `masks` | One mask per object: a [`Masks`](#masks), or a bool or uint8 array of shape `(n, H, W)` |
| `image_ids` | The image each object is on |
| `crowd` | Whether each object is a crowd region. Default: none is |
| `area` | The area of each object |
| `keypoints` | Shape `(n, K, 3)`, each keypoint `[x, y, visibility]` |
| `group_of` | Whether each object is an Open Images [group-of box](../guide/lvis-open-images.md#group-of-annotations), one box around several instances. Default: none is |
| `track_ids` | The track each object is a part of |
| `visibility` | How much of each object can be seen, from 0 to 1 |
| `ignore` | Whether a [tracking protocol](../guide/tracking.md#what-each-protocol-cleans-up) leaves the object out. Default: none is |

A column takes a numpy array, a list, or anything `numpy.asarray` reads, such
as a CPU tensor. Columns of
different lengths raise `ValueError` naming them. A column is stored as given:
`area` and boxes are not computed from `masks`.

### Columns

| Attribute | Type | Description |
|---|---|---|
| `len(a)` | `int` | The number of objects |
| `labels` | `int64 (n,)` or `None` | The class of each object. Labels that are strings are an `object` array of `str`, as is every other column of ids; see [Ids](#ids) |
| `image_ids` | `int64 (n,)` or `None` | The image each object is on |
| `ids` | `int64 (n,)` or `None` | Each object's own id, as a file's annotations have one |
| `xyxy`, `xywh`, `cxcywh` | `float64 (n, 4)` or `None` | The boxes in the named layout, whichever layout they were given in. A row with no box is NaN |
| `masks` | `Masks` or `None` | One mask per row. A row with no mask holds an empty mask of size 0 by 0 |
| `crowd` | `bool (n,)` | Whether each object is a crowd region |
| `area` | `float64 (n,)` or `None` | The area of each object, NaN where a row has none |
| `keypoints` | `float64 (n, K, 3)` or `None` | The keypoints, when every row has the same number of them |
| `group_of` | `bool (n,)` or `None` | Whether each object is an Open Images group-of box |
| `track_ids` | `int64 (n,)` or `None` | The track each object is a part of. An object without one is -1, or `None` among strings |
| `sequence_ids`, `frame_ids` | `int64 (n,)` or `None` | The video each object is in, and the number of its frame there |
| `visibility` | `float64 (n,)` or `None` | How much of each object can be seen, NaN where a row has none |
| `ignore` | `bool (n,)` or `None` | Whether a tracking protocol leaves the object out |

A column that was not given reads as `None`.

### Methods

| Method | Returns | Description |
|---|---|---|
| `a[i]`, `a[i:j]` | `Annotations` | The row at a position, or the rows of a slice |
| `filter(condition=None, /, *, image_ids=None, labels=None, sequence_ids=None, track_ids=None)` | `Annotations` | The rows that meet every condition. `condition` is a boolean array with one entry per row, or a function that is called with these rows and returns one. `labels` also takes a `Classes`. A condition on a column the rows do not have raises `ValueError` |
| `to_records()` | `list[dict]` | The objects as COCO records, new dicts on every call, with `[x, y, width, height]` boxes |

---

## `Predictions`

A model's objects: the columns of [`Annotations`](#annotations), plus
`scores`.

```python
pred = Predictions.load("detections.json")
pred = Predictions(xyxy=boxes, labels=labels, scores=scores, image_ids=image_ids)
pred.filter(lambda p: p.scores > 0.5).top_k(100)
```

### Constructors

| Constructor | Description |
|---|---|
| `Predictions(*, labels=None, scores=None, ...)` | From arrays. The parameters of `Annotations` without `visibility`, `ignore`, and `group_of`, plus `scores`, the confidence of each object, and `sequence_ids` and `frame_ids` |
| `Predictions.load(path)` | A COCO results file: a JSON array of result records, or an object whose `annotations` are the results. `FileNotFoundError` for a missing file |
| `Predictions.from_records(records)` | A list of result dicts: `image_id`, `category_id`, and a `bbox`, `segmentation`, or `keypoints`. `ValueError` naming the record and field of a bad value |
| `Predictions.from_oid(csv_path, images_dir=None)` | An Open Images detection CSV, whose `ImageID` and `LabelName` are the ids, as [`Dataset.from_oid`](#formats) reads them. A file without a `Score` column gives no scores. `images_dir` turns the boxes into pixels: give it to both or to neither |
| `Predictions.from_mot(pred_folder)` | A tracker's [MOTChallenge](#motchallenge) results, a `.txt` file per video |

`sequence_ids` and `frame_ids` name each object's image by its video and the frame's
number there, in place of `image_ids`. One value of `sequence_ids` is the video of every
row: `Predictions(xyxy=boxes, track_ids=tracks, frame_ids=frames, sequence_ids="walk-01")`.

Loading needs no ground truth. Scores are optional when predictions are made
or loaded, on every record or on none: a NaN score, or a score on some records
only, raises `ValueError`. A box run raises it for a prediction box that holds NaN. [`DetectionEval`](detection.md) ranks predictions by
score and raises `ValueError` for predictions without them. Beside a
`Dataset`, an evaluator pairs each prediction with its image by `image_ids`, or by
`sequence_ids` and `frame_ids`.

A segmentation that cannot be read as a mask keeps its record, with a
`DatasetWarning`.

### Columns and methods

Every column and method of `Annotations`, and:

| Member | Returns | Description |
|---|---|---|
| `scores` | `float64 (n,)` or `None` | The confidence of each object |
| `top_k(k)` | `Predictions` | The `k` highest-scoring rows of each image, in their original order. Equal scores keep the earlier row |
| `Predictions.concat(parts)` | `Predictions` | The rows of every part, in order. `ValueError` naming a column that only some parts have |
| `map_labels(mapping)` | `Predictions` | Relabel: `mapping` gives a label its new label, or `None` to drop its rows. A label it does not list stays |
| `save(path)` | `None` | Write a COCO results file: the records `to_records()` gives. `ValueError` for a NaN or infinity among the columns |

---

## `Masks`

A batch of masks, checked once when made. One mask is a batch of one, and the
masks of a batch can differ in size, as the masks of a whole dataset do. Make
a batch by naming what you have:

| Constructor | Description |
|---|---|
| `Masks.from_arrays(masks)` | Pixels: an array of shape `(n, H, W)`, or `(H, W)` for one mask, of dtype bool or uint8, in any memory layout. A nonzero pixel is foreground. `TypeError` for another dtype, `ValueError` for another shape |
| `Masks.from_rle(rles)` | COCO RLE dicts, one per mask: `{"size": [h, w], "counts": ...}` with `counts` as `str`, `bytes`, or a list of run lengths. `ValueError` naming the mask whose runs do not fit its size or do not decode |
| `Masks.from_polygons(polygons, *, height, width)` | One entry per mask, each a list of polygons, each a flat `[x, y, x, y, ...]` list, drawn on a `height` by `width` canvas. The polygons are kept as given and drawn when pixels are read |

| Member | Returns | Description |
|---|---|---|
| `len(m)` | `int` | The number of masks |
| `m[i]`, `m[i:j]` | `Masks` | The mask at a position, as a batch of one, or the masks of a slice |
| `area` | `int64 (n,)` | The number of foreground pixels of each mask |
| `xyxy` | `float64 (n, 4)` | The tight box around each mask's foreground. A mask with no foreground gives four zeros |
| `sizes` | `int64 (n, 2)` | The `(height, width)` of each mask |
| `to_arrays()` | `bool (n, H, W)` | The masks as pixels. `ValueError` when the masks are not all one size |
| `to_rle()` | `list[dict]` | COCO RLE dicts with `counts` as `str`, the form a results file holds |
| `m == other` | `bool` | Whether both hold the same masks: as many, each the same size and the same pixels, whichever form each was given in |

Defining `==` makes a `Masks` unhashable.

```python
import numpy as np

m = Masks.from_arrays(np.zeros((3, 480, 640), dtype=bool))
len(m), m.area, m.xyxy
m[0], m[1:]              # each a Masks
m.to_rle()               # COCO RLE dicts
```

---

## `Classes`

The class list of a dataset, keyed by label. It reads like a dict:
`classes[1]` is a [`Class`](#class), `len(classes)` counts them,
`1 in classes` tests a label, and iterating gives the labels in file order.
A label the list does not have raises `KeyError`. There is no constructor:
read one from `gt.classes`.

| Member | Returns | Description |
|---|---|---|
| `keys()`, `values()`, `items()` | `list` | The labels, the `Class` objects, and `(label, Class)` pairs, in file order |
| `filter(...)` | `Classes` | The classes that meet every condition; see [`filter`](#classesfilter) |
| `with_parents(mapping)` | `Classes` | The class list with parents added: `mapping` gives a child's name its parent's name, or a list of them. A name need not be a class, so a group such as `"mammal"` can be a parent and have parents of its own |
| `with_oid_hierarchy(path, class_descriptions=None)` | `Classes` | The class list with the parents an Open Images hierarchy file gives; see [Open Images](detection.md#open-images). The file names classes by MID, such as `/m/0jbk`, so a list with display names also needs the class descriptions file. `ValueError` when the file names no class of the list |
| `with_synsets(mapping)` | `Classes` | The class list with each listed label's `synset` set, such as `{17: "cat.n.01"}`. `KeyError` naming every label the list does not have |

### `filter` {#classesfilter}

```python
filter(
    condition=None, /, *,
    labels=None, name=None, supercategory=None, frequency=None,
    isthing=None, synset=None, parents=None, ancestors=None,
) -> Classes
```

A keyword is a field's name. One value means equals, and a list means any of
them. `parents` matches a direct parent; `ancestors` matches a name anywhere
above the class, or the class's own name. `labels` takes labels or another
`Classes`. `condition` is a function that is called with each `Class` and
returns `True` to keep it.

A `Classes` goes wherever labels go, so a filtered class list narrows a
dataset and its predictions alike:

```python
animals = gt.classes.filter(supercategory="animal")
gt.filter(labels=animals)
pred.filter(labels=animals)
```

## `Class`

One class: `gt.classes[1]`.

| Attribute | Type | Description |
|---|---|---|
| `label` | `int \| str` | What annotations and predictions carry for the class. A COCO file calls it the category `id` |
| `name` | `str` | The display name. A class loaded without one is named `cat_{label}`, or by its label when that is a string |
| `supercategory` | `str \| None` | The COCO supercategory, such as `"animal"` |
| `frequency` | `str \| None` | The LVIS frequency bucket: `"r"`, `"c"`, or `"f"` |
| `isthing` | `bool \| None` | Panoptic: `True` for a countable thing, `False` for stuff |
| `keypoints`, `skeleton` | `list \| None` | The keypoint names of a keypoint class, and the keypoint pairs that form its skeleton |
| `synset` | `str \| None` | The `synset` the category record carries, or the one `with_synsets` set |
| `parents` | `list[str]` | The names of the class's direct parents: its supercategory, then the parents added with `with_parents` or `with_oid_hierarchy` |
| `ancestors` | `list[str]` | Every name above the class in the hierarchy |
| `extra` | `dict` | The keys of the category record outside the COCO schema, as a new dict |
