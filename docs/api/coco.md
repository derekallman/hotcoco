# COCO

Load and query COCO-format datasets.

=== "Python"

    ```python
    from hotcoco import COCO

    coco = COCO("instances_val2017.json")
    ```

=== "Rust"

    ```rust
    use hotcoco::COCO;
    use std::path::Path;

    let coco = COCO::new(Path::new("instances_val2017.json"))?;
    ```

---

## Constructor

=== "Python"

    ```python
    COCO(annotation_file: str | os.PathLike | dict | None = None, image_dir: str | None = None)
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `annotation_file` | <code>str &#124; os.PathLike &#124; dict &#124; None</code> | `None` | Path to a COCO JSON file (a `str` or a `pathlib.Path`), an in-memory dataset dict, or `None` for an empty instance. |
    | `image_dir` | <code>str &#124; None</code> | `None` | Root directory for image files. Used by `browse()` and `coco explore`. Can also be set afterwards via `coco.image_dir = "..."`. |

=== "Rust"

    ```rust
    COCO::new(annotation_file: &Path) -> Result<Self, Box<dyn Error>>
    COCO::from_dataset(dataset: Dataset) -> Self
    ```

    | Parameter | Type | Description |
    |-----------|------|-------------|
    | `annotation_file` | `&Path` | Path to a COCO JSON annotation file |
    | `dataset` | `Dataset` | A pre-built `Dataset` struct (for `from_dataset`) |

---

## Properties

### `image_dir`

Root directory for image files, used by `browse()` and `coco explore`.
Set at construction time or assign directly. The result of `loadRes`, `filter`,
`split`, or `sample` keeps it.

```python
# At construction
coco = COCO("instances_val2017.json", image_dir="/data/coco/images")

# After construction
coco.image_dir = "/data/coco/images"
print(coco.image_dir)  # "/data/coco/images"
```

---

### `dataset`

The full dataset with `images`, `annotations`, and `categories`: the same dict
on every access, and the one assigned to it if there was one. Edit it in place
as pycocotools code does, and the next call that needs the data reads it back.
[The dataset is live](../getting-started/migration.md#the-dataset-is-live-params-containers-are-copies)
owns the details: what `COCO(d)` keeps, the cost of the read-back, the one case
that needs [`createIndex`](#createindex), and when
[`update_anns`](#update_anns) is the cheaper edit.

Keys outside the COCO schema (custom metadata on images, annotations, or
categories) are preserved through load, dataset ops, and `save` — see
[The COCO format](../getting-started/coco-format.md#unknown-keys-are-preserved).

=== "Python"

    ```python
    coco = COCO("instances_val2017.json")
    print(len(coco.dataset["images"]))       # 5000
    print(len(coco.dataset["annotations"]))  # 36781
    ```

=== "Rust"

    ```rust
    let coco = COCO::new(Path::new("instances_val2017.json"))?;
    println!("{}", coco.dataset.images.len());       // 5000
    println!("{}", coco.dataset.annotations.len());  // 36781
    ```

---

### `createIndex`

Read [`dataset`](#dataset) back and rebuild the index, as pycocotools'
`createIndex()` does. Every method does this on its own before it runs, so the
call is needed only for an edit made through a reference kept from before the
last call. Raises what assigning `dataset` raises for the same dict:
`ValueError` naming the record and the field.

=== "Python"

    ```python
    d = coco.dataset
    coco.getAnnIds()                 # reads d back
    d["annotations"].append(new_ann)   # a later edit through the kept reference
    coco.createIndex()                # read it back now
    ```

---

### `anns`, `imgs`, and `cats`

Each record by id, as in pycocotools: annotation id to its dict, image id to its
dict, category id to its dict. Each map is built on its first read and is the same
object on every read after, until the dataset changes, as
[`imgToAnns`](#imgtoanns-and-cattoimgs) is.

The dicts are copies, not the objects in [`dataset`](#dataset), so an edit to one
is not read back. Edit `dataset` instead.

---

### `imgToAnns` and `catToImgs`

The index maps pycocotools builds beside `anns`, each a `defaultdict(list)`.
lvis-api's names for them, `img_ann_map` and `cat_img_map`, read the same maps.

| Attribute | Maps | To |
|---|---|---|
| `imgToAnns` | image id | that image's annotation dicts, in dataset order; `[]` for an image with none |
| `catToImgs` | category id | the image id of each of its annotations, so an image appears once per annotation |

Each map is built on its first read and is the same object on every read
after, so `coco.imgToAnns[img_id]` in a loop costs one build. An edit to
[`dataset`](#dataset), `update_anns`, or `createIndex()` drops both, and the next
read builds new ones from the dataset as it stands. The annotation dicts are
the map's own copies, about as much memory again as `dataset["annotations"]`,
held until the dataset changes, and an edit to one is not read back.

---

### Copying, pickling, and subclassing

`copy.deepcopy(coco)` and `pickle` give an independent `COCO` holding the same
dataset, custom keys and [`image_dir`](#image_dir) included. [`Params`](params.md)
copies and pickles too, and so does `COCOeval`; see
[Copying and pickling](cocoeval.md#copying-and-pickling) for what its copy holds.

`COCO` and `COCOeval` can be subclassed, and a subclass `__init__` may call
`super().__init__(...)` with the constructor's arguments. Methods that return a
new dataset, such as `loadRes` and `filter`, return a plain `COCO`.

---

### `load_warnings`

The problems the loader tolerated, each also emitted as a
[`DatasetWarning`](../guide/results.md#filtering-the-warnings) when the dataset
was built; empty for a clean load. What the loader tolerates and flags is listed under
[Loading quirks worth knowing](../getting-started/coco-format.md#loading-quirks-worth-knowing).

This attribute [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20).
To collect the same messages, catch the warnings:

```python
import warnings

from hotcoco import COCO, DatasetWarning

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    coco = COCO("annotations.json")

for w in caught:
    if issubclass(w.category, DatasetWarning):
        print("loader:", w.message)
```

---

## Methods

The query and load methods take an id-list argument the way pycocotools does: a
single `int`, or any iterable of ints — a list, tuple, `set`, `dict.keys()`
view, or numpy array.

Each has a snake_case copy, such as `get_ann_ids`, that
[goes away on `COCO` in 2.0](../getting-started/migration.md#method-naming) and
stays on [`LVIS`](cocoeval.md#lvis), because the names are lvis-api's. The copies take
`None` as lvis-api does: no filter for `get_ann_ids`, `get_cat_ids`, and
`get_img_ids`, and every record for `load_anns`, `load_cats`, and `load_imgs`.

### `getAnnIds`

Get annotation IDs matching the given filters. All filters are ANDed together.

=== "Python"

    ```python
    getAnnIds(
        imgIds: int | Iterable[int] = [],
        catIds: int | Iterable[int] = [],
        areaRng: Sequence[float] | None = None,
        iscrowd: int | bool | None = None,
    ) -> list[int]
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `imgIds` | <code>int &#124; Iterable[int]</code> | `[]` | Filter by image IDs (empty = all) |
    | `catIds` | <code>int &#124; Iterable[int]</code> | `[]` | Filter by category IDs (empty = all) |
    | `areaRng` | <code>Sequence[float] &#124; None</code> | `None` | Filter by area range `[min, max]`; `None` or `[]` for no filter |
    | `iscrowd` | <code>int &#124; bool &#124; None</code> | `None` | Filter by crowd flag: `0` or `1`, or a bool |

    ```python
    ann_ids = coco.getAnnIds(imgIds=[42], catIds=[1])
    ann_ids = coco.getAnnIds(42)   # a bare id works, as in pycocotools
    ```

    The range excludes its end points, as pycocotools' `getAnnIds` does;
    evaluation's area ranges include them. The snake_case copy is stricter:
    `iscrowd` is a `bool` or `None`, and `area_rng` two values or `None`.

=== "Rust"

    ```rust
    fn get_ann_ids(
        &self,
        img_ids: &[u64],
        cat_ids: &[u64],
        area_rng: Option<[f64; 2]>,
        is_crowd: Option<bool>,
    ) -> Vec<u64>
    ```

    | Parameter | Type | Description |
    |-----------|------|-------------|
    | `img_ids` | `&[u64]` | Filter by image IDs (empty = all) |
    | `cat_ids` | `&[u64]` | Filter by category IDs (empty = all) |
    | `area_rng` | `Option<[f64; 2]>` | Filter by area range `[min, max]` |
    | `is_crowd` | `Option<bool>` | Filter by crowd flag |

    ```rust
    let ann_ids = coco.get_ann_ids(&[42], &[1], None, None);
    ```

---

### `getCatIds`

Get category IDs matching the given filters.

=== "Python"

    ```python
    getCatIds(
        catNms: str | list[str] = [],
        supNms: str | list[str] = [],
        catIds: int | Iterable[int] = [],
    ) -> list[int]
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `catNms` | <code>str &#124; list[str]</code> | `[]` | Filter by category names |
    | `supNms` | <code>str &#124; list[str]</code> | `[]` | Filter by supercategory names |
    | `catIds` | <code>int &#124; Iterable[int]</code> | `[]` | Filter by category IDs |

    ```python
    cat_ids = coco.getCatIds(catNms=["person", "dog"])
    ```

=== "Rust"

    ```rust
    fn get_cat_ids(&self, cat_nms: &[&str], sup_nms: &[&str], cat_ids: &[u64]) -> Vec<u64>
    ```

    ```rust
    let cat_ids = coco.get_cat_ids(&["person", "dog"], &[], &[]);
    ```

---

### `getImgIds`

Get image IDs matching the given filters.

=== "Python"

    ```python
    getImgIds(
        imgIds: int | Iterable[int] = [],
        catIds: int | Iterable[int] = [],
    ) -> list[int]
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `imgIds` | <code>int &#124; Iterable[int]</code> | `[]` | Filter by image IDs |
    | `catIds` | <code>int &#124; Iterable[int]</code> | `[]` | Filter by category IDs (images containing these categories) |

    ```python
    img_ids = coco.getImgIds(catIds=[1])
    ```

=== "Rust"

    ```rust
    fn get_img_ids(&self, img_ids: &[u64], cat_ids: &[u64]) -> Vec<u64>
    ```

    ```rust
    let img_ids = coco.get_img_ids(&[], &[1]);
    ```

---

### `loadAnns`

Load annotations by their IDs.

=== "Python"

    ```python
    loadAnns(ids: int | Iterable[int]) -> list[dict]
    ```

    Returns annotation dicts with keys like `id`, `image_id`, `category_id`, `bbox`, `area`, `segmentation`, `iscrowd`.

    ```python
    anns = coco.loadAnns([101, 102, 103])
    print(anns[0]["bbox"])  # [x, y, width, height]
    ```

=== "Rust"

    ```rust
    fn load_anns(&self, ids: &[u64]) -> Vec<&Annotation>
    ```

    Returns references to `Annotation` structs.

    ```rust
    let anns = coco.load_anns(&[101, 102, 103]);
    println!("{:?}", anns[0].bbox);  // [x, y, width, height]
    ```

---

### `loadCats`

Load categories by their IDs.

=== "Python"

    ```python
    loadCats(ids: int | Iterable[int]) -> list[dict]
    ```

    Returns category dicts with keys `id`, `name`, `supercategory`.

    ```python
    cats = coco.loadCats([1, 2, 3])
    print(cats[0]["name"])  # "person"
    ```

=== "Rust"

    ```rust
    fn load_cats(&self, ids: &[u64]) -> Vec<&Category>
    ```

    ```rust
    let cats = coco.load_cats(&[1, 2, 3]);
    println!("{}", cats[0].name);  // "person"
    ```

---

### `loadImgs`

Load images by their IDs.

=== "Python"

    ```python
    loadImgs(ids: int | Iterable[int]) -> list[dict]
    ```

    Returns image dicts with keys like `id`, `file_name`, `width`, `height`.

    ```python
    imgs = coco.loadImgs([42])
    print(f"{imgs[0]['width']}x{imgs[0]['height']}")
    ```

=== "Rust"

    ```rust
    fn load_imgs(&self, ids: &[u64]) -> Vec<&Image>
    ```

    ```rust
    let imgs = coco.load_imgs(&[42]);
    println!("{}x{}", imgs[0].width, imgs[0].height);
    ```

---

### `loadRes`

Load detection results into a new `COCO` object. Images and categories are
copied from the ground truth. Missing fields are computed from the detection
type:

| Detection type | Auto-computed fields |
|---------------|---------------------|
| bbox | `area` from bbox, polygon `segmentation` from bbox |
| segm | `area` from RLE mask |
| keypoints | `area` from keypoint extent bbox |
| obb | `area` from width × height, axis-aligned `bbox` enclosing the rotated box |

=== "Python"

    ```python
    loadRes(
        res: str | list[dict] | np.ndarray, *, segmentation: list | None = None
    ) -> COCO
    ```

    Three input formats are accepted:

    **JSON file path:**
    ```python
    coco_dt = coco_gt.loadRes("detections.json")
    ```

    **List of dicts (in-memory results):**
    ```python
    coco_dt = coco_gt.loadRes([
        {"image_id": 42, "category_id": 1, "bbox": [10, 20, 100, 80], "score": 0.95},
    ])
    ```

    **NumPy array** — shape `(N, 7)` with columns `[image_id, x, y, w, h, score, category_id]`,
    or `(N, 6)` with `category_id` defaulting to `1`, of any integer or float dtype,
    `float32` straight from a detector included (a `float32` id is exact only up to
    2^24, a property of the array, not of the parser). A box's area is its
    `w × h` in `float64`, as pycocotools computes it for the same boxes as Python
    floats; its `loadRes` of a `float32` array keeps the `float32` product instead
    (see [Known differences](../getting-started/migration.md#known-differences)).
    An `image_id` or `category_id` that is NaN, negative, or not a whole number
    raises `ValueError`; so does a NaN score.
    Matches pycocotools `loadNumpyAnnotations` convention:
    ```python
    arr = np.array([[42, 10, 20, 100, 80, 0.95, 1]], dtype=np.float64)
    coco_dt = coco_gt.loadRes(arr)
    ```

    `segmentation=` [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20):
    give `Predictions` the boxes and the `masks`. With an array, it is a list of `N` RLE or polygon entries, one per
    row, for segm evaluation without a dict per detection; with a file or a list
    of dicts it raises `TypeError`, since each dict carries its own. Every row has
    a box, so each detection's `area` is the box's `w × h`, as for a result dict
    that has a `bbox`. For mask-area size buckets, as torchmetrics computes them,
    write the mask areas with [`update_anns`](#update_anns) before evaluating;
    with RLE masks, [`mask.area`](mask.md#area) gives them in one call:
    ```python
    coco_dt = coco_gt.loadRes(arr, segmentation=rles)
    coco_dt.update_anns(ids=range(1, len(arr) + 1), area=mask.area(rles))  # rows are ids 1..N
    ```

=== "Rust"

    ```rust
    // From a file
    fn load_res(&self, res_file: &Path) -> Result<COCO, Box<dyn Error>>

    // From in-memory annotations
    fn load_res_anns(&self, anns: Vec<Annotation>) -> Result<COCO, Box<dyn Error>>
    ```

    ```rust
    let coco_dt = coco_gt.load_res(Path::new("detections.json"))?;
    let coco_dt = coco_gt.load_res_anns(my_annotations)?;
    ```

!!! tip
    A result carrying both `segmentation` and `keypoints` is treated as a segmentation result, matching pycocotools precedence.

Problems the loader tolerates — an `image_id` or `category_id` the ground truth
does not have, or bbox results whose boxes mostly read as
[`[x1, y1, x2, y2]` corner pairs](../getting-started/troubleshooting.md#bbox-format-x1-y1-x2-y2-vs-x-y-w-h) —
are each one `DatasetWarning`.

---

### `cap_detections_per_image`

```python
coco_dt.cap_detections_per_image(max_det: int | None) -> COCO
```

Not a pycocotools name: it [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). Use [`Predictions.top_k`](data.md#columns-and-methods), which keeps the `k` highest-scoring rows of each image.

Keep each image's `max_det` highest-scoring annotations across every category — lvis-api's per-image detection cap. `None` keeps every detection. Ties keep results-file order. Returns a new `COCO`, marked as capped: LVIS evaluation uses it as is, where it caps a plain `loadRes()` result at 300 itself. It is the cap [`LVISResults`](cocoeval.md#lvisresults) applies, so call it to evaluate LVIS under a different cap, or none.

---

### `from_arrays`

Not a pycocotools name: it [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). Give [`DetectionEval.update`](detection.md#update) the arrays of each image instead.

Build a dataset from columns, with no Python dict per annotation. Building the
list of dicts that `COCO(dict)` takes is most of its cost on a large dataset:
on 300,000 annotations `from_arrays` takes 0.015 s where building the dicts
and calling `COCO(dict)` takes 0.294 s. The result equals `COCO(dict)` over the
same annotations.

=== "Python"

    ```python
    COCO.from_arrays(
        images: list[dict],
        categories: list[dict],
        image_ids: ArrayLike,
        category_ids: ArrayLike,
        boxes: ArrayLike,
        *,
        ids: ArrayLike | None = None,
        area: ArrayLike | None = None,
        iscrowd: ArrayLike | None = None,
        segmentation: list[dict | list[list[float]]] | None = None,
    ) -> COCO
    ```

    | Parameter | Type | Description |
    |---|---|---|
    | `images`, `categories` | `list[dict]` | Image and category dicts, as `COCO(dict)` takes them. There is one per image and category, not per annotation. |
    | `image_ids`, `category_ids` | `ArrayLike` | One integer per annotation. A numpy array of any integer dtype is read without a per-element cost. |
    | `boxes` | `ArrayLike` | Shape `(N, 4)`, COCO `[x, y, w, h]`. A numpy array of any integer or float dtype is read without a per-element cost. |
    | `ids` | <code>ArrayLike &#124; None</code> | Annotation ids. Default: `1` to `N`. |
    | `area` | <code>ArrayLike &#124; None</code> | Default: each box's `w * h`. |
    | `iscrowd` | <code>ArrayLike &#124; None</code> | Ints or bools; a numpy array of any integer or bool dtype is read without a per-element cost. Default: none are crowds. |
    | `segmentation` | <code>list[dict &#124; list[list[float]]] &#124; None</code> | `N` RLE or polygon segmentations, for `segm`. `area` is then required, because the box area would not match the mask. |

    Raises `ValueError` for columns of different lengths, a `boxes` array that
    is not `(N, 4)`, an id that is negative or fractional, or `segmentation`
    without `area`, and `TypeError` for a column that is not an array or
    sequence. An id written as a whole float, such as `1.0`, is the id `1`.

    ```python
    gt = COCO.from_arrays(images, categories, image_ids, category_ids, boxes)
    ```

=== "Rust"

    ```rust
    fn from_arrays(
        images: Vec<Image>,
        categories: Vec<Category>,
        columns: AnnotationColumns,
    ) -> Result<COCO>
    ```

    `AnnotationColumns` holds `image_ids`, `category_ids`, and `boxes`
    (`Vec<[f64; 4]>`), and the optional `ids`, `area`, `iscrowd`, and
    `segmentation`, with the defaults above. A column of the wrong length, or
    `segmentation` without `area`, is `Error::InvalidInput`.

    ```rust
    let gt = COCO::from_arrays(images, categories, AnnotationColumns {
        image_ids, category_ids, boxes, ..Default::default()
    })?;
    ```

---

### `update_anns`

Not a pycocotools name: it [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). Give `Annotations` and [`Predictions`](data.md#predictions) the `area` you want instead.

Edit annotations that are already loaded, matched by `id`, keeping the indices
current. In Python each dict is **merged** into the annotation with the same
`id`: the keys you pass are set and every other field keeps its value, so a
one-field edit is a two-key dict. A key outside the COCO schema is a custom key,
added or replaced like any other. IDs do not move, so only an edit that changes
an `image_id` or a `category_id` costs a re-index.

This is what evaluating one dataset under several IoU types needs: each
annotation's active `area` follows the box for `bbox` and the mask for `segm`.

Adding or removing annotations, or dropping a key, is a change to the dataset's
shape: assign [`dataset`](#dataset) for those.

=== "Python"

    ```python
    update_anns(
        anns: list[dict] | None = None,
        *,
        create: bool = False,
        ids: ArrayLike | None = None,
        area: ArrayLike | None = None,
    ) -> None
    ```

    | Parameter | Type | Description |
    |---|---|---|
    | `anns` | <code>list[dict] &#124; None</code> | Partial or whole annotation dicts, each with an `id` already in the dataset. |
    | `create` | `bool`, keyword-only | Allow a schema-unknown key to create a new custom key on an annotation that does not have it yet. Default `False`. Only with `anns`; with `ids` it raises `TypeError`. |
    | `ids` | <code>ArrayLike &#124; None</code>, keyword-only | The column form: annotation ids, integers. Pass either `anns` or `ids`, not both. |
    | `area` | <code>ArrayLike &#124; None</code>, keyword-only | The column form's values: `area[i]` is written to annotation `ids[i]`. Required with `ids`. |

    The column form edits `area` across a dataset with no dict per annotation,
    which is the multi-IoU-type switch at array speed. It raises `KeyError`
    for ids the dataset does not have, and `ValueError` when the columns
    differ in length or an id is negative; nothing is written in any of those
    cases. On 300,000 annotations it takes 0.009 s where building and passing
    the dicts takes 0.091 s.

    ```python
    coco.update_anns(ids=ann_ids, area=new_areas)  # two numpy arrays of the same length
    ```

    ```python
    coco.update_anns([
        {"id": ann["id"], "area": mask.area(coco.annToRLE(ann))}
        for ann in coco.dataset["annotations"]
    ])
    ```

=== "Rust"

    ```rust
    fn update_anns(&mut self, anns: Vec<Annotation>) -> Result<()>
    fn update_ann_areas(&mut self, ids: &[u64], areas: &[f64]) -> Result<()>
    ```

    `update_anns` replaces whole records by `id`; `update_ann_areas` writes
    `areas[i]` to annotation `ids[i]` in place, the column form, without
    copying each record. An unknown id is `Error::UnknownAnnIds` and nothing
    is written. For another partial edit, change the record in
    `coco.dataset.annotations` and call `create_index()`.

Raises `KeyError` if a dict has no `id`, for the ids the dataset does not
have, all of them named, or for a key that is neither a COCO field nor a
custom key already on that annotation when `create` is `False` — a
misspelled schema field (`"Area"`, `"iscrowed"`) raises here instead of
quietly landing beside the field you meant to change. `TypeError` if the
argument is not a list, and `ValueError` if an element is not a dict or a
value does not fit its field, as `"big"` does not fit `area` — the same errors
assigning `dataset` raises.
Nothing is written in any of those cases. In a dataset with duplicate
annotation IDs, the last occurrence is the one edited — the record the ID
lookup holds.

!!! tip
    An evaluator built before the edit keeps the annotations it was built
    with — mutate first, then construct it. See
    [The dataset is live](../getting-started/migration.md#the-dataset-is-live-params-containers-are-copies).

---

### `annToRLE`

Convert an annotation to RLE format.

=== "Python"

    ```python
    annToRLE(ann: dict) -> dict
    ```

    Returns an RLE dict with `"size"` (`[h, w]`) and `"counts"` (`bytes`) — the
    same format `mask.encode` and pycocotools produce.

    ```python
    ann = coco.loadAnns([101])[0]
    rle = coco.annToRLE(ann)
    print(rle["size"])           # [height, width]
    print(type(rle["counts"]))   # <class 'bytes'>
    ```

=== "Rust"

    ```rust
    fn ann_to_rle(&self, ann: &Annotation) -> Option<Rle>
    ```

    Returns an `Rle` struct with `h`, `w`, and `counts` fields.

    ```rust
    let ann = &coco.load_anns(&[101])[0];
    if let Some(rle) = coco.ann_to_rle(ann) {
        println!("{}x{}", rle.h, rle.w);
    }
    ```

---

### `annToMask`

Convert an annotation to a binary mask.

=== "Python"

    ```python
    annToMask(ann: dict) -> numpy.ndarray
    ```

    Returns a binary mask of shape (h, w), dtype `uint8`.

    ```python
    ann = coco.loadAnns([101])[0]
    mask = coco.annToMask(ann)
    print(mask.shape)  # (height, width)
    ```

=== "Rust"

    ```rust
    fn ann_to_mask(&self, ann: &Annotation) -> Option<Vec<u8>>
    ```

    Returns a flat `Vec<u8>` in column-major order (h * w pixels).

    ```rust
    let ann = &coco.load_anns(&[101])[0];
    if let Some(mask) = coco.ann_to_mask(ann) {
        println!("pixels: {}", mask.len());
    }
    ```

---

### `stats`

Not a pycocotools name: it [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). Use [`Dataset.stats`](data.md#inspecting), which returns the same dict.

Compute dataset health-check statistics: annotation counts, image dimensions,
annotation area distribution, and per-category breakdowns.

=== "Python"

    ```python
    stats() -> dict
    ```

    Returns a dict with the following structure:

    | Key | Type | Description |
    |-----|------|-------------|
    | `image_count` | `int` | Total number of images |
    | `annotation_count` | `int` | Total number of annotations |
    | `category_count` | `int` | Number of categories |
    | `crowd_count` | `int` | Number of crowd annotations (`iscrowd=1`) |
    | `per_category` | `list[dict]` | Per-category stats, sorted by `ann_count` descending |
    | `image_width` | `dict` | Width summary stats (`min`, `max`, `mean`, `median`) |
    | `image_height` | `dict` | Height summary stats |
    | `annotation_area` | `dict` | Area summary stats |

    Each `per_category` entry has keys `id`, `name`, `ann_count`, `img_count`, `crowd_count`.

    ```python
    s = coco.stats()
    print(s["image_count"])        # 5000
    print(s["annotation_count"])   # 36781

    for cat in s["per_category"][:5]:
        print(f"{cat['name']}: {cat['ann_count']} annotations")
    ```

=== "Rust"

    ```rust
    fn stats(&self) -> DatasetStats
    ```

    Returns a `DatasetStats` struct with fields mirroring the Python dict.

    ```rust
    let s = coco.stats();
    println!("{} images", s.image_count);
    println!("{} annotations", s.annotation_count);
    for cat in &s.per_category {
        println!("{}: {} anns", cat.name, cat.ann_count);
    }
    ```

---

### `healthcheck`

Not a pycocotools name: it [goes away in 2.0](../getting-started/stability.md#names-that-go-away-in-20). Use [`Dataset.healthcheck`](data.md#inspecting), which checks a dataset without predictions.

Validate a dataset before training or evaluation.

=== "Python"

    ```python
    healthcheck(dt: COCO | None = None) -> dict
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `dt` | <code>COCO &#124; None</code> | `None` | Detections. When given, also runs GT/DT compatibility checks. |

    **Returns** a dict with `errors` and `warnings` (each a `list[dict]` with `code`,
    `message`, and context fields) plus a `summary` dict of dataset counts and the
    category `imbalance_ratio`.

    ```python
    report = coco.healthcheck()
    for f in report["errors"]:
        print(f"[{f['code']}] {f['message']}")
    ```

=== "Rust"

    ```rust
    fn healthcheck(&self) -> HealthReport
    fn healthcheck_compatibility(&self, dt: &COCO) -> HealthReport
    ```

    The Python method dispatches to `healthcheck_compatibility` when `dt` is given.

Four layers run in order — structural, quality, distribution, and, with `dt`,
GT/DT compatibility. The [healthcheck guide](../guide/datasets.md#healthcheck)
lists what each layer catches.

---

### `browse`

Launch an interactive dataset browser. Requires `pip install hotcoco[browse]`.

```python
browse(
    image_dir: str | None = None,
    dt: COCO | str | None = None,
    iou_type: str = "bbox",
    iou_thr: float = 0.5,
    eval: COCOeval | None = None,
    slices: dict[str, list[int]] | str | None = None,
    batch_size: int = 12,
    port: int = 7860,
) -> None
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `image_dir` | <code>str &#124; None</code> | `None` | Image directory. Overrides `self.image_dir` if given. |
| `dt` | <code>COCO &#124; str &#124; None</code> | `None` | Detection results to overlay. Pass a `COCO` object (from `loadRes()`) or a path string (auto-loaded). |
| `iou_type` | `str` | `"bbox"` | Similarity used to match detections against ground truth in the browser. |
| `iou_thr` | `float` | `0.5` | IoU threshold for the TP/FP/FN coloring. |
| `eval` | <code>COCOeval &#124; None</code> | `None` | A `COCOeval` that has run `evaluate()`; the dashboard accumulates on first request. Enables the eval dashboard tab — PR curves, confusion matrix, TIDE errors, calibration, per-image F1. |
| `slices` | <code>dict &#124; str &#124; None</code> | `None` | Named image subsets for the dashboard's slice breakdown, as a mapping or a path to a JSON file. |
| `batch_size` | `int` | `12` | Number of images loaded per batch. |
| `port` | `int` | `7860` | Local server port. |

```python
coco = COCO("instances_val2017.json", image_dir="/data/coco/images")
coco.browse(dt="bbox_results.json")
```

Passing `eval=` without `dt=` shows the dashboard but leaves the gallery without
detection overlays — pass both.

Raises `ValueError` if `image_dir` is `None` and `self.image_dir` is also `None`.
Raises `ImportError` if browse dependencies are not installed.

See the [Dataset browser guide](../guide/browse.md) for a full walkthrough.

---

## Dataset operations

The following methods reshape or subset a dataset, returning a new `COCO` object.
The original is never modified.

!!! warning "These go away in 2.0"
    None is a pycocotools name. [`Dataset`](data.md#dataset) has each of them, with
    `concat` for `merge`, and the [Dataset operations guide](../guide/datasets.md) has
    worked examples. `Dataset.filter` keeps images left with no annotation, and
    `Dataset.concat` keeps every image id. In Rust, the methods stay.

---

### `filter`

Subset the dataset by category, by image, by annotation area, or by any combination of the three. All criteria are ANDed.

=== "Python"

    ```python
    filter(
        cat_ids: list[int] | None = None,
        img_ids: list[int] | None = None,
        area_rng: list[float] | None = None,
        drop_empty_images: bool = True,
    ) -> COCO
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `cat_ids` | <code>list[int] &#124; None</code> | `None` | Keep only these category IDs |
    | `img_ids` | <code>list[int] &#124; None</code> | `None` | Keep only these image IDs |
    | `area_rng` | <code>list[float] &#124; None</code> | `None` | Area range `[min, max]` (inclusive) |
    | `drop_empty_images` | `bool` | `True` | Remove images with no matching annotations |

    ```python
    person_id = coco.getCatIds(catNms=["person"])[0]
    people = coco.filter(cat_ids=[person_id])
    medium  = coco.filter(area_rng=[1024.0, 9216.0])
    ```

=== "Rust"

    ```rust
    fn filter(
        &self,
        cat_ids: Option<&[u64]>,
        img_ids: Option<&[u64]>,
        area_rng: Option<[f64; 2]>,
        drop_empty_images: bool,
    ) -> Dataset
    ```

    Returns a `Dataset`; wrap with `COCO::from_dataset()` to re-index.

    ```rust
    let people = COCO::from_dataset(coco.filter(Some(&[1]), None, None, true));
    ```

---

### `merge`

Merge a list of datasets into one. All datasets must share the same category
taxonomy. Image and annotation IDs are remapped to be globally unique.

Raises `ValueError` (Python) or returns `Err` (Rust) if taxonomies differ.

=== "Python"

    ```python
    COCO.merge(datasets: list[COCO]) -> COCO  # classmethod
    ```

    | Parameter | Type | Description |
    |-----------|------|-------------|
    | `datasets` | `list[COCO]` | Two or more `COCO` objects with identical category sets |

    ```python
    batch1 = COCO("batch1.json")
    batch2 = COCO("batch2.json")
    combined = COCO.merge([batch1, batch2])
    ```

=== "Rust"

    ```rust
    fn merge(datasets: &[&Dataset]) -> Result<Dataset, String>
    ```

    ```rust
    let combined = COCO::from_dataset(
        COCO::merge(&[&ds1, &ds2]).expect("incompatible taxonomies")
    );
    ```

---

### `split`

Split the dataset into train/val (or train/val/test) subsets. Images are shuffled
deterministically; annotations follow their images. All splits share the full
category list.

=== "Python"

    ```python
    split(
        val_frac: float = 0.2,
        test_frac: float | None = None,
        seed: int = 42,
    ) -> tuple[COCO, COCO] | tuple[COCO, COCO, COCO]
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `val_frac` | `float` | `0.2` | Fraction of images for validation |
    | `test_frac` | <code>float &#124; None</code> | `None` | Fraction for a test set; omit (`None`) for a two-way split. `0.0` returns a three-way split with an empty test set. |
    | `seed` | `int` | `42` | Random seed for reproducibility |

    ```python
    train, val = coco.split(val_frac=0.2)
    train, val, test = coco.split(val_frac=0.15, test_frac=0.15)
    ```

=== "Rust"

    ```rust
    fn split(
        &self,
        val_frac: f64,
        test_frac: Option<f64>,
        seed: u64,
    ) -> Result<(Dataset, Dataset, Option<Dataset>)>
    ```

    A fraction outside `[0, 1]`, or `val_frac + test_frac` over 1, is
    `Error::InvalidInput`.

    ```rust
    let (train, val, _) = coco.split(0.2, None, 42)?;
    let train = COCO::from_dataset(train);
    ```

---

### `sample`

Draw a random subset of images with their annotations. The sample is deterministic
for the same seed.

=== "Python"

    ```python
    sample(
        n: int | None = None,
        frac: float | None = None,
        seed: int = 42,
    ) -> COCO
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `n` | <code>int &#124; None</code> | `None` | Exact number of images to sample |
    | `frac` | <code>float &#124; None</code> | `None` | Fraction of images to sample |
    | `seed` | `int` | `42` | Random seed for reproducibility |

    Provide either `n` or `frac`, not both.

    ```python
    subset = coco.sample(n=500, seed=0)
    subset = coco.sample(frac=0.1, seed=0)
    ```

=== "Rust"

    ```rust
    fn sample(&self, n: Option<usize>, frac: Option<f64>, seed: u64) -> Result<Dataset>
    ```

    ```rust
    let subset = COCO::from_dataset(coco.sample(Some(500), None, 0)?);
    ```

---

### `save`

Serialize the dataset to a COCO-format JSON file.

=== "Python"

    ```python
    save(path: str) -> None
    ```

    ```python
    coco.filter(cat_ids=[1]).sample(n=500, seed=0).save("person_sample.json")
    ```

=== "Rust"

    `save` is a Python-only convenience method. In Rust, serialize with `serde_json`:

    ```rust
    use std::fs::File;
    use std::io::BufWriter;

    let file = BufWriter::new(File::create("output.json")?);
    serde_json::to_writer_pretty(file, &coco.dataset)?;
    ```

---

## Format conversion {#convert}

!!! warning "These go away on `COCO` in 2.0"
    Use the same method on [`Dataset`](data.md#formats), which lists its few
    differences, and `Predictions.from_oid` for `load_res_oid`.

All ten converters share one contract:

- **Malformed input is an error, not a skip.** Parse failures raise `ValueError`
  naming the file and line/position; filesystem problems raise `IOError`. Records
  the target format cannot express (an annotation with no bbox in a
  bbox-only format, say) are skipped and **counted** in the returned stats dict
  under a `skipped_<reason>` key — nothing vanishes uncounted.
- **Missing image dimensions are an error wherever geometry must scale.**
  `to_yolo`, `from_yolo`, and `to_oid` need real `width`/`height` (YOLO and Open
  Images store normalized coordinates) and raise `ValueError` without them. Two
  documented exceptions: `from_oid` without `images_dir` keeps boxes normalized
  against a 1×1 image, and DOTA works in absolute pixels so dimensions are
  metadata only.
- **`file_name` is never invented.** Formats that record it (CVAT, VOC) round-trip
  it verbatim; formats keyed by file stem (YOLO, DOTA, Open Images) import the bare
  stem with no fabricated extension.
- **Exports fail loudly on ambiguity.** Two images whose file stems collide
  (`train/img.jpg` and `val/img.jpg` both writing `img.txt`) raise instead of
  silently overwriting, as does an annotation referencing a `category_id` missing
  from `categories`.

### `to_yolo`

Export the dataset to YOLO label format.

=== "Python"

    ```python
    to_yolo(output_dir: str) -> dict
    ```

    | Parameter | Type | Description |
    |-----------|------|-------------|
    | `output_dir` | `str` | Directory to write label files and `data.yaml`. Created if it doesn't exist. |

    Writes one `<stem>.txt` per image (normalized `class_idx cx cy w h` lines) and a
    `data.yaml` with `nc` and `names`. A name that holds YAML punctuation, or that YAML
    reads as something other than text (`no`, `1`), is quoted. Returns a stats dict:

    | Key | Type | Description |
    |-----|------|-------------|
    | `images` | `int` | Number of images processed |
    | `annotations` | `int` | Number of label lines written |
    | `skipped_crowd` | `int` | Crowd annotations skipped |
    | `skipped_no_bbox` | `int` | Annotations without a bbox skipped |

    ```python
    coco = COCO("instances_val2017.json")
    stats = coco.to_yolo("labels/val2017/")
    print(stats)
    # {'images': 5000, 'annotations': 36335, 'skipped_crowd': 446, 'skipped_no_bbox': 0}
    ```

    Raises `ValueError` if any image lacks `width`/`height` — see the
    [converter contract](#convert).

=== "Rust"

    ```rust
    use hotcoco::convert::{coco_to_yolo, YoloStats};
    use std::path::Path;

    let stats: YoloStats = coco_to_yolo(&coco.dataset, Path::new("labels/"))?;
    println!("{} annotations written", stats.annotations);
    ```

---

### `from_yolo`

Load a YOLO label directory as a COCO dataset. Class method.

=== "Python"

    ```python
    COCO.from_yolo(
        yolo_dir: str,
        images_dir: str | None = None,
    ) -> COCO
    ```

    | Parameter | Type | Default | Description |
    |-----------|------|---------|-------------|
    | `yolo_dir` | `str` | *required* | Directory containing `.txt` label files and `data.yaml` |
    | `images_dir` | <code>str &#124; None</code> | `None` | Source image directory. Each image's `width`/`height` is read from its file header, the format told by the content as Pillow tells it. |

    ```python
    coco = COCO.from_yolo("labels/val2017/", images_dir="images/val2017/")
    coco.save("reconstructed.json")
    ```

    `data.yaml` `names` is accepted in all three common forms — the flow list
    (`names: [a, b]`), the block list, indented or not, and the Ultralytics index-keyed dict
    (`names:\n  0: person`).

    Raises `ValueError` for an image whose dimensions cannot be determined,
    including a file in `images_dir` whose header is no image — see the
    [converter contract](#convert).

=== "Rust"

    ```rust
    use hotcoco::convert::{read_image_dims, yolo_to_coco};
    use std::path::Path;

    // (width, height) by file stem, read from each image's header.
    let dims = read_image_dims(Path::new("images/"))?;
    let dataset = yolo_to_coco(Path::new("labels/"), &dims)?;
    let coco = hotcoco::COCO::from_dataset(dataset);
    ```

!!! tip
    See [convert](../guide/datasets.md#convert) in the guide for a full
    worked example including a round-trip and CLI usage.

### `to_voc`

Export the dataset to Pascal VOC annotation format.

=== "Python"

    ```python
    to_voc(output_dir: str) -> dict
    ```

    Writes one XML file per image into `output_dir/Annotations/`, plus `labels.txt`.
    Coordinates use VOC's 1-based inclusive convention (`xmin = x + 1`,
    `xmax = x + w`, rounded to integers); COCO `iscrowd` exports as
    `<difficult>1</difficult>`. Returns a stats dict with keys: `images`,
    `annotations`, `crowd_as_difficult`, `skipped_no_bbox`.

    ```python
    coco = COCO("instances_val2017.json")
    stats = coco.to_voc("voc_output/")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::{coco_to_voc, VocStats};
    use std::path::Path;

    let stats: VocStats = coco_to_voc(&coco.dataset, Path::new("voc_output/"))?;
    ```

### `from_voc`

Load a Pascal VOC annotation directory as a COCO dataset.

=== "Python"

    ```python
    COCO.from_voc(voc_dir: str) -> COCO
    ```

    Scans `voc_dir/Annotations/` for `.xml` files (falls back to `voc_dir/` directly).
    Image dimensions come from each XML's `<size>` element. Coordinates can be
    integers or floats and are converted from VOC's 1-based inclusive convention
    (`x = xmin − 1`, `w = xmax − xmin + 1` — the exact inverse of `to_voc`);
    `<difficult>1</difficult>` imports as `iscrowd`. `<truncated>` has no COCO
    counterpart and is dropped.

    ```python
    coco = COCO.from_voc("VOCdevkit/VOC2012/")
    coco.save("voc2012_as_coco.json")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::voc_to_coco;
    use std::path::Path;

    let dataset = voc_to_coco(Path::new("VOCdevkit/VOC2012/"))?;
    let coco = hotcoco::COCO::from_dataset(dataset);
    ```

### `to_cvat`

Export the dataset to CVAT for Images 1.1 XML format.

=== "Python"

    ```python
    to_cvat(output_path: str) -> dict
    ```

    Writes a single XML file. Bboxes become `<box>`, polygons become `<polygon>`.
    Returns a stats dict with keys: `images`, `boxes`, `polygons`,
    `skipped_no_geometry`, `skipped_degenerate` (polygons with fewer than three
    points).

    ```python
    coco = COCO("instances_val2017.json")
    stats = coco.to_cvat("annotations.xml")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::{coco_to_cvat, CvatStats};
    use std::path::Path;

    let stats: CvatStats = coco_to_cvat(&coco.dataset, Path::new("annotations.xml"))?;
    ```

### `from_cvat`

Load a CVAT for Images 1.1 XML file as a COCO dataset.

=== "Python"

    ```python
    COCO.from_cvat(cvat_path: str) -> COCO
    ```

    Reads a single XML file. Supports `<box>` and `<polygon>` elements, in both
    the self-closing form and the open/close-pair form CVAT writes when a shape
    carries `<attribute>` children. Unsupported shapes (`<polyline>`, `<points>`,
    `<cuboid>`) and degenerate polygons are skipped and reported with a
    [`ConversionWarning`](../guide/results.md#filtering-the-warnings) naming the
    count — they don't stop the conversion.

    ```python
    coco = COCO.from_cvat("annotations.xml")
    coco.save("cvat_as_coco.json")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::cvat_to_coco;
    use std::path::Path;

    let dataset = cvat_to_coco(Path::new("annotations.xml"))?;
    let coco = hotcoco::COCO::from_dataset(dataset);
    ```

### `to_dota`

Export oriented bounding boxes to DOTA label format.

=== "Python"

    ```python
    to_dota(output_dir: str) -> dict
    ```

    Writes one `.txt` per image: 8 corner coordinates, category name, difficulty
    flag (COCO `iscrowd` exports as difficulty `1`, and imports back as
    `iscrowd`). Only annotations carrying an `obb` are written. Returns a stats
    dict with keys: `images`, `annotations`, `skipped_no_obb`.

    ```python
    stats = coco.to_dota("labelTxt/")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::{coco_to_dota, DotaStats};
    use std::path::Path;

    let stats: DotaStats = coco_to_dota(&coco.dataset, Path::new("labelTxt/"))?;
    ```

### `from_dota`

Load a DOTA label directory as a COCO dataset with oriented boxes.

=== "Python"

    ```python
    COCO.from_dota(
        label_dir: str,
        images_dir: str | None = None,
        categories: list[str] | None = None,
    ) -> COCO
    ```

    Each annotation gets both an `obb` and its axis-aligned `bbox` envelope.
    `images_dir` only fills `width`/`height` on the image records (they stay `0`
    without it). Without `categories`, category names are numbered in the
    order the label files first use them, reading the files in name order.

    ```python
    coco = COCO.from_dota("labelTxt/", images_dir="images/")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::dota_to_coco;
    use std::collections::HashMap;
    use std::path::Path;

    let dims: HashMap<String, (u32, u32)> = HashMap::new();
    let dataset = dota_to_coco(Path::new("labelTxt/"), None, &dims)?;
    ```

### `to_oid`

Export the dataset to Open Images challenge CSV format.

=== "Python"

    ```python
    to_oid(output_csv: str) -> dict
    ```

    Writes `ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf` — Open
    Images puts `XMax` before `YMin` — with coordinates normalized to `[0, 1]`.
    A `Score` column is added when any annotation carries a score, so detection
    files round-trip too. Returns a stats dict with keys: `images`,
    `annotations`, `group_of`, `skipped_no_bbox`.

    ```python
    stats = coco.to_oid("boxes.csv")
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::{coco_to_oid, OidStats};
    use std::path::Path;

    let stats: OidStats = coco_to_oid(&coco.dataset, Path::new("boxes.csv"))?;
    ```

### `from_oid`

Load an Open Images annotation CSV as a COCO dataset.

=== "Python"

    ```python
    COCO.from_oid(
        csv_path: str,
        class_descriptions: str | None = None,
        images_dir: str | None = None,
    ) -> COCO
    ```

    Reads the full V6 layout and the challenge subset alike — columns are
    resolved by name, not position. `IsGroupOf` becomes the `is_group_of`
    annotation field. `class_descriptions` resolves `LabelName` MIDs such as
    `/m/0cmf2` to names such as `Beer`; without it, category names stay as MIDs.

    Without `images_dir`, boxes stay in `[0, 1]` against a 1×1 image; see the
    [conversion guide](../guide/datasets.md#open-images) for what that does and
    does not affect.

    ```python
    gt = COCO.from_oid(
        "challenge-2019-validation-detection-bbox.csv",
        class_descriptions="class-descriptions-boxable.csv",
    )
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::oid_to_coco;
    use std::collections::HashMap;
    use std::path::Path;

    let dims: HashMap<String, (u32, u32)> = HashMap::new();
    let dataset = oid_to_coco(Path::new("boxes.csv"), None, &dims)?;
    ```

### `load_res_oid`

Load Open Images detections as a result `COCO`, aligned to this dataset.

=== "Python"

    ```python
    load_res_oid(csv_path: str, class_descriptions: str | None = None) -> COCO
    ```

    The Open Images counterpart to [`loadRes`](#loadres). `ImageID` is matched
    against image file-name stems and `LabelName` against category names, so pass
    the same `class_descriptions` used for the ground truth. A detection naming an
    unknown image or category raises rather than being skipped.

    ```python
    dt = gt.load_res_oid("predictions.csv")
    ev = COCOeval(gt, dt, "bbox", oid_style=True)
    ```

=== "Rust"

    ```rust
    use hotcoco::convert::oid_results_to_anns;
    use std::path::Path;

    let anns = oid_results_to_anns(&gt.dataset, Path::new("predictions.csv"), None)?;
    let dt = gt.load_res_anns(anns)?;
    ```
