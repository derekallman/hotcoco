//! MOTChallenge folders, MOT15 to MOT20: a ground truth with a folder per
//! sequence, and a tracker's results with a text file per sequence.
//!
//! Both are read into the [`data`](crate::data) types, because a record holds
//! no sequence whose id is text. The sequence's id is the name of its folder,
//! or of its results file, so the two go together without a lookup.

use std::path::Path;

use rayon::prelude::*;

use crate::data::{Dataset, IdNames, ObjectColumns, Predictions};
use crate::error::{Error, Result};
use crate::motchallenge::{self, Reading, SeqInfo, each_row, result_files, rows_in};
use crate::predictions::BoxFormat;
use crate::primitives::sim::{ForkSafe, join};
use crate::types::{Category, Extra, Image};

/// MOTChallenge's classes, by number from 1.
const CLASSES: [&str; 13] = [
    "pedestrian",
    "person_on_vehicle",
    "car",
    "bicycle",
    "motorbike",
    "non_mot_vehicle",
    "static_person",
    "distractor",
    "occluder",
    "occluder_on_ground",
    "occluder_full",
    "reflection",
    "crowd",
];

/// The number of the class pedestrian.
const PEDESTRIAN: u64 = 1;

/// Reads a MOTChallenge ground truth as a video dataset: one sequence for each
/// folder in `gt_folder`, in name order, hidden folders left out.
///
/// Sequence `s` is `{gt_folder}/{s}/gt/gt.txt` and `{gt_folder}/{s}/seqinfo.ini`,
/// and its id is `s`. Every frame that `seqinfo.ini` counts is an image, one
/// without objects too. Images are numbered from 1 over all the sequences, and
/// annotations too, in file order. A frame's number is the file's, from 1.
///
/// The columns of a row after its box are `ignore`, which is a confidence of 0,
/// `labels`, and `visibility`. A file has no labels when it has no class
/// column, when every class in it is negative, and when the column holds
/// numbers that are not whole, as MOT15's world coordinates do.
///
/// # Errors
///
/// `Error::Io`, naming the file, for one that is missing or cannot be read.
/// `Error::InvalidInput` for a folder without sequences, for a file that is not
/// rows of numbers, for a row with a frame, a track id, or a box that is none,
/// and when some sequences have classes and others do not.
pub fn mot_to_dataset(gt_folder: &Path) -> Result<Dataset> {
    let mut names = crate::motchallenge::sequence_folders(gt_folder)?;
    names.sort();
    if names.is_empty() {
        return Err(Error::InvalidInput(format!(
            "no sequence folders in {}",
            gt_folder.display()
        )));
    }
    let read = |name: &String| {
        let folder = gt_folder.join(name);
        let info = SeqInfo::read(&folder.join("seqinfo.ini"))?;
        let video = video(name, &info)?;
        let what = format!("sequence {name}: ground truth");
        let file = folder.join("gt").join("gt.txt");
        let table = Table::read(&file, "ground-truth", &what, Some(info.length()?))?;
        Ok((video, table))
    };
    let sequences = in_order(&names, read)?;
    let labeled = all_or_none(
        "classes",
        (sequences.iter())
            .map(|(video, table)| (video.name.as_str(), table.len() > 0, table.has_class())),
    )?;

    let (mut images, mut videos) = (Vec::new(), Vec::new());
    // The tables, and how many images come before each one's.
    let (mut tables, mut before) = (Vec::new(), Vec::new());
    for (video, table) in sequences {
        let first = images.len() as u64;
        // The count is the file's word, so it can be more than there is room for.
        let room = usize::try_from(video.frames).is_ok_and(|n| images.try_reserve(n).is_ok());
        if !room {
            return Err(Error::InvalidInput(format!(
                "sequence {}: seqLength {} is more frames than memory holds",
                video.name, video.frames
            )));
        }
        images.extend((1..=video.frames).map(|frame| video.image(first + frame, frame)));
        videos.push(video.record);
        tables.push(table);
        before.push(first);
    }
    let (objects, (image_ids, ignore, visibility)) = join(
        // A class of a file that has some, and is none itself, is 0.
        || objects(&tables, labeled, 0),
        || {
            let image_ids = gather(&tables, |at, table, all| {
                all.extend(table.frames.iter().map(|frame| before[at] + frame));
            });
            // Truncated, as the challenge's own code reads it.
            let ignore = gather(&tables, |_, table, all| {
                all.extend(table.conf.iter().map(|conf| conf.trunc() == 0.0));
            });
            let visibility = gather(&tables, |_, table, all| all.extend(&table.visibility));
            (image_ids, ignore, visibility)
        },
    );
    let whole = !visibility.is_empty() && visibility.len() == image_ids.len();
    let mut objects = objects.image_ids(image_ids).ignore(ignore);
    if whole {
        objects = objects.visibility(visibility);
    }
    let categories = (1..).zip(CLASSES).filter(|_| labeled);
    let categories = categories.map(|(id, name)| Category {
        id,
        name: name.to_owned(),
        ..Category::default()
    });
    Dataset::from_annotation_columns(images, videos, categories.collect(), objects)
}

/// Reads a tracker's MOTChallenge results: one sequence for each `.txt` file in
/// `pred_folder`, in name order, hidden files left out.
///
/// A file's name without `.txt` is the id of its sequence, and the frame
/// numbers are the file's: [`mot_to_dataset`] gives the ground truth the same.
/// The scores are the seventh column. The labels are the eighth, which most
/// trackers fill with -1: a row without a class is a pedestrian when another
/// has one, and with no class in any file there are no labels.
///
/// # Errors
///
/// As [`mot_to_dataset`], and `Error::InvalidInput` when some files have scores
/// and others do not.
pub fn mot_to_predictions(pred_folder: &Path) -> Result<Predictions> {
    let mut files = result_files(pred_folder)?;
    files.sort();
    if files.is_empty() {
        return Err(Error::InvalidInput(format!(
            "no .txt files in {}: a tracker's results are one file per sequence",
            pred_folder.display()
        )));
    }
    let tables = in_order(&files, |(name, path)| {
        let what = format!("sequence {name}: prediction");
        Table::read(path, "prediction", &what, None)
    })?;
    let labeled = tables.iter().any(Table::has_class);
    let scored = all_or_none(
        "scores",
        files
            .iter()
            .zip(&tables)
            .map(|((name, _), table)| (name.as_str(), table.len() > 0, table.scored)),
    )?;

    let mut names = IdNames::new();
    let ids = (files.iter())
        .map(|(name, _)| names.add(name))
        .collect::<Result<Vec<u64>>>()?;
    let (objects, (sequence_ids, frame_ids, scores)) = join(
        || objects(&tables, labeled, PEDESTRIAN),
        || {
            let sequence_ids = gather(&tables, |at, table, all| {
                all.resize(all.len() + table.len(), ids[at]);
            });
            let frame_ids = gather(&tables, |_, table, all| all.extend(&table.frames));
            let scores = gather(&tables, |_, table, all| all.extend(&table.conf));
            (sequence_ids, frame_ids, scores)
        },
    );
    let mut objects = objects
        .sequence_ids(sequence_ids)
        .frame_ids(frame_ids)
        .id_names(names);
    if scored {
        objects = objects.scores(scores);
    }
    Predictions::from_columns(objects)
}

/// `read` of every item, in parallel, or the error of the first that fails.
fn in_order<T: Sync, R: Send>(
    items: &[T],
    read: impl Fn(&T) -> Result<R> + Sync + Send,
) -> Result<Vec<R>> {
    // Gathered before the first error is taken: collected straight into a
    // `Result`, rayon returns whichever fails first.
    let results: Vec<Result<R>> = items.par_iter().fork_safe().map(read).collect();
    results.into_iter().collect()
}

/// Whether the files have `what`: all of them, or none. Each is given as its
/// sequence, whether it has rows, and whether it has `what`.
fn all_or_none<'a>(
    what: &str,
    files: impl Iterator<Item = (&'a str, bool, bool)> + Clone,
) -> Result<bool> {
    let find = |wanted: bool| {
        let mut files = files.clone().filter(|(_, rows, _)| *rows);
        files.find(|(_, _, has)| *has == wanted)
    };
    match (find(true), find(false)) {
        (Some((with, ..)), Some((without, ..))) => Err(Error::InvalidInput(format!(
            "sequence {with} has {what} and sequence {without} has none: give them to every \
             sequence, or to none"
        ))),
        (with, _) => Ok(with.is_some()),
    }
}

/// One sequence of a ground truth, as its `seqinfo.ini` has it.
struct Video {
    name: String,
    frames: u64,
    size: (Option<u32>, Option<u32>),
    /// The folder of the frames and the ending of their names.
    files: Option<(String, String)>,
    record: Extra,
}

fn video(name: &str, info: &SeqInfo) -> Result<Video> {
    let size = |key| info.number::<u32>(key, "whole number");
    let (width, height) = (size("imWidth")?, size("imHeight")?);
    let rate = info.number::<f64>("frameRate", "number")?;
    let mut record = vec![("id", name.into())];
    // `name` in the file is the folder's own name, or says what it is.
    record.push(("name", info.text("name").unwrap_or(name).into()));
    record.extend(width.map(|width| ("width", width.into())));
    record.extend(height.map(|height| ("height", height.into())));
    record.extend(rate.map(|rate| ("frame_rate", rate.into())));
    let files = info.text("imDir").zip(info.text("imExt"));
    Ok(Video {
        name: name.to_owned(),
        frames: info.length()? as u64,
        size: (width, height),
        files: files.map(|(folder, ending)| (folder.to_owned(), ending.to_owned())),
        record: record
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    })
}

impl Video {
    /// The image of frame `frame`, counted from 1.
    fn image(&self, id: u64, frame: u64) -> Image {
        let place = [
            ("video_id".to_owned(), self.name.as_str().into()),
            ("frame_index".to_owned(), frame.into()),
        ];
        Image {
            id,
            file_name: (self.files.as_ref()).map_or_else(String::new, |(folder, ending)| {
                format!("{}/{folder}/{frame:06}{ending}", self.name)
            }),
            width: self.size.0.unwrap_or_default(),
            height: self.size.1.unwrap_or_default(),
            extra: place.into_iter().collect(),
            ..Image::default()
        }
    }
}

/// One file's rows, by column.
#[derive(Default)]
struct Table {
    frames: Vec<u64>,
    track_ids: Vec<u64>,
    boxes: Vec<[f64; 4]>,
    /// The seventh column, 1 without one.
    conf: Vec<f64>,
    /// Whether there is a seventh column.
    scored: bool,
    /// The eighth column, empty for a file whose rows have no class.
    class: Vec<f64>,
    /// The ninth column of a file that has nine, and empty for any other.
    visibility: Vec<f64>,
}

impl Table {
    fn read(path: &Path, kind: &str, what: &str, num_frames: Option<usize>) -> Result<Self> {
        let text = motchallenge::read(path, kind)?;
        let reading = Reading {
            what,
            num_frames,
            needs_class: false,
            reads_class: false,
        };
        let mut table = Table::default();
        let mut ncols = 0;
        each_row(path, &text, |row| {
            if ncols == 0 {
                ncols = row.len();
                reading.check_columns(ncols)?;
                table.reserve(rows_in(&text), ncols);
            }
            let read = reading.row(table.len(), row)?;
            table.frames.push(read.frame);
            table.track_ids.push(read.id);
            table.boxes.push(read.xywh);
            table.conf.push(read.conf);
            table.class.extend(row.get(7));
            table.visibility.extend(row.get(8).filter(|_| ncols == 9));
            Ok(())
        })?;
        table.scored = ncols > 6;
        // In a file of MOT15's ten columns, the last three are a place in the
        // world, or -1.
        let world = |class: &f64| class.is_finite() && class.fract() != 0.0;
        if ncols >= 10 && table.class.iter().any(world) {
            table.class = Vec::new();
        }
        for (i, class) in table.class.iter().enumerate() {
            reading.finite(i, "class", Some(class))?;
        }
        Ok(table)
    }

    fn reserve(&mut self, rows: usize, ncols: usize) {
        self.frames.reserve(rows);
        self.track_ids.reserve(rows);
        self.boxes.reserve(rows);
        self.conf.reserve(rows);
        if ncols > 7 {
            self.class.reserve(rows);
        }
        if ncols == 9 {
            self.visibility.reserve(rows);
        }
    }

    fn len(&self) -> usize {
        self.frames.len()
    }

    fn has_class(&self) -> bool {
        self.class.iter().any(|&class| class_of(class).is_some())
    }
}

/// The class `value` is, truncated as the challenge's own code reads it.
/// `None` for a negative one, which is how a file says there is none.
fn class_of(value: f64) -> Option<u64> {
    let class = value.trunc();
    (class >= 0.0).then_some(class as u64)
}

/// One column of every table, a table after another. `column` adds the rows of
/// the table at a position.
fn gather<T>(tables: &[Table], column: impl Fn(usize, &Table, &mut Vec<T>)) -> Vec<T> {
    let mut all = Vec::with_capacity(tables.iter().map(Table::len).sum());
    for (at, table) in tables.iter().enumerate() {
        column(at, table, &mut all);
    }
    all
}

/// The columns both sides have, with the label `unclassed` for a row without a
/// class.
fn objects(tables: &[Table], labeled: bool, unclassed: u64) -> ObjectColumns {
    let (boxes, (track_ids, labels)) = join(
        || gather(tables, |_, table, all| all.extend(&table.boxes)),
        || {
            let track_ids = gather(tables, |_, table, all| all.extend(&table.track_ids));
            let labels = labeled.then(|| {
                gather(tables, |_, table, all| {
                    if table.class.is_empty() {
                        all.resize(all.len() + table.len(), unclassed);
                    } else {
                        let label = |&class: &f64| class_of(class).unwrap_or(unclassed);
                        all.extend(table.class.iter().map(label));
                    }
                })
            });
            (track_ids, labels)
        },
    );
    labels
        .map_or_else(ObjectColumns::unlabeled, ObjectColumns::new)
        .boxes(boxes, BoxFormat::Xywh)
        .track_ids(track_ids)
}
