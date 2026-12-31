//! Sequence and dataset loaders for MOTChallenge (2D boxes), MOTS (masks),
//! and TAO / BURST (COCO-video federated tracking).
//!
//! All loaders produce Seam 1 native types ([`Dataset`], [`Sequence`],
//! [`Predictions`]) and validate coordinates, integer ids, frame bounds, and
//! masks upfront.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;

use crate::data::sequence::validate_frame_count;
use crate::data::store::cols;
use crate::data::{
    Annotations, Classes, ColumnData, ColumnEntry, ColumnTable, Dataset, Image, ImageKeys, Masks,
    Predictions, Sequence,
};
use crate::error::{Error, Result};
use crate::primitives::sim::corner_area;
use crate::types::{
    self, Category, Extra, Segmentation, deserialize_flag, deserialize_opt_uint, deserialize_uint,
    deserialize_uint_vec, id_from_f64,
};

/// Metadata read from a sequence's `seqinfo.ini` `[Sequence]` section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SeqInfo {
    pub(crate) length: usize,
    pub(crate) width: Option<u32>,
    pub(crate) height: Option<u32>,
    pub(crate) frame_rate: Option<f64>,
}

/// A MOTChallenge text file's numeric rows, row-major.
pub(crate) struct MotRows {
    pub(crate) values: Vec<f64>,
    pub(crate) ncols: usize,
}

/// Parsed MOTS rows for one sequence or prediction file.
pub(crate) struct MotsParsed {
    pub(crate) frame_ids: Vec<u64>,
    pub(crate) track_ids: Vec<u64>,
    pub(crate) track_id_missing: Option<Vec<bool>>,
    pub(crate) class_ids: Vec<u64>,
    pub(crate) crowd: Vec<bool>,
    pub(crate) masks: Masks,
}

/// Reads `path` as UTF-8 text. Invalid UTF-8 bytes become [`Error::InvalidInput`];
/// filesystem failures preserve their [`std::io::ErrorKind`] in [`Error::Io`].
pub(crate) fn read_text(path: &Path, what: &str) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::InvalidData {
            return Error::InvalidInput(format!("{what} file {}: {e}", path.display()));
        }
        Error::io(
            e,
            format_args!("cannot read {what} file {}", path.display()),
        )
    })
}

fn validate_sequence_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains(['/', '\\']) {
        return Err(Error::InvalidInput(format!(
            "invalid sequence name {name:?}: must be a single relative path component"
        )));
    }
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err(Error::InvalidInput(format!(
            "invalid sequence name {name:?}: must be a single relative path component"
        ))),
    }
}

/// Discovers sequence names under `gt_folder` (or listed in `seqmap`), sorted
/// and validated for duplicates, path safety, and non-emptiness.
pub(crate) fn sequence_names(gt_folder: &Path, seqmap: Option<&Path>) -> Result<Vec<String>> {
    if let Some(path) = seqmap {
        return read_seqmap_checked(path);
    }
    let mut names = sequence_folders(gt_folder)?;
    names.sort();
    if names.is_empty() {
        return Err(Error::InvalidInput(format!(
            "no sequence folders in {}",
            gt_folder.display()
        )));
    }
    Ok(names)
}

fn sequence_folders(gt_folder: &Path) -> Result<Vec<String>> {
    let entries = std::fs::read_dir(gt_folder).map_err(|e| {
        Error::io(
            e,
            format_args!("cannot read ground-truth folder {}", gt_folder.display()),
        )
    })?;
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with('.') && entry.path().is_dir() {
            validate_sequence_name(&name)?;
            names.push(name);
        }
    }
    Ok(names)
}

fn read_seqmap(path: &Path) -> Result<Vec<String>> {
    let text = read_text(path, "seqmap")?;
    let mut names = Vec::new();
    for line in text.lines().skip(1) {
        let name = line.split(',').next().unwrap_or("").trim();
        if !name.is_empty() {
            validate_sequence_name(name)?;
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

fn read_seqmap_checked(path: &Path) -> Result<Vec<String>> {
    let mut names = read_seqmap(path)?;
    names.sort();
    if let Some([name, _]) = names.windows(2).find(|w| w[0] == w[1]) {
        return Err(Error::InvalidInput(format!(
            "sequence {name} is named twice in the seqmap"
        )));
    }
    if names.is_empty() {
        return Err(Error::InvalidInput(format!(
            "seqmap {} names no sequence",
            path.display()
        )));
    }
    Ok(names)
}

/// The `key = value` pairs of a `seqinfo.ini`'s `[Sequence]` section.
fn seqinfo_pairs(text: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut in_sequence = false;
    text.lines().filter_map(move |line| {
        let line = line.trim();
        if let Some(section) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            in_sequence = section.trim() == "Sequence";
            return None;
        }
        let (key, value) = line.split_once(['=', ':'])?;
        in_sequence.then(|| (key.trim(), value.trim()))
    })
}

fn parse_seq_length(path: &Path, text: &str) -> Result<usize> {
    let Some((_, value)) =
        seqinfo_pairs(text).find(|(key, _)| key.eq_ignore_ascii_case("seqLength"))
    else {
        return Err(Error::InvalidInput(format!(
            "{}: no seqLength in a [Sequence] section",
            path.display()
        )));
    };
    let length = value.parse().map_err(|_| {
        Error::InvalidInput(format!(
            "{}: seqLength {value:?} is not a whole number",
            path.display()
        ))
    })?;
    validate_frame_count(&path.display().to_string(), length)?;
    Ok(length)
}

/// The first `seqLength` of a `seqinfo.ini`'s `[Sequence]` section. An
/// evaluation reads nothing else from the file, so a size or a rate it cannot
/// parse is no error here.
pub(crate) fn read_seq_length(path: &Path) -> Result<usize> {
    let text = read_text(path, "seqinfo")?;
    parse_seq_length(path, &text)
}

/// Reads `[Sequence]` metadata (`seqLength`, optional `imWidth`, `imHeight`,
/// `frameRate`) from a `seqinfo.ini` file, for a loader that returns it.
pub(crate) fn read_seqinfo(path: &Path) -> Result<SeqInfo> {
    let text = read_text(path, "seqinfo")?;
    let length = parse_seq_length(path, &text)?;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut frame_rate: Option<f64> = None;

    for (key, val) in seqinfo_pairs(&text) {
        if key.eq_ignore_ascii_case("imWidth") {
            let w: u32 = val.parse().map_err(|_| {
                Error::InvalidInput(format!(
                    "{}: imWidth {:?} is not a whole number",
                    path.display(),
                    val
                ))
            })?;
            width = (w > 0).then_some(w);
        } else if key.eq_ignore_ascii_case("imHeight") {
            let h: u32 = val.parse().map_err(|_| {
                Error::InvalidInput(format!(
                    "{}: imHeight {:?} is not a whole number",
                    path.display(),
                    val
                ))
            })?;
            height = (h > 0).then_some(h);
        } else if key.eq_ignore_ascii_case("frameRate") {
            let fps: f64 = val.parse().map_err(|_| {
                Error::InvalidInput(format!(
                    "{}: frameRate {:?} is not a number",
                    path.display(),
                    val
                ))
            })?;
            frame_rate = (fps.is_finite() && fps > 0.0).then_some(fps);
        }
    }

    Ok(SeqInfo {
        length,
        width,
        height,
        frame_rate,
    })
}

/// Reads a MOTChallenge numeric text file: comma-separated, or whitespace-separated
/// on a line with no comma, dropping one empty field after a trailing comma and
/// skipping blank lines.
pub(crate) fn read_mot_rows_file(path: &Path, what: &str) -> Result<MotRows> {
    let text = read_text(path, what)?;
    let mut values = Vec::new();
    let mut fields: Vec<&str> = Vec::new();
    let mut ncols = 0;
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        fields.clear();
        if line.contains(',') {
            fields.extend(line.split(',').map(str::trim));
        } else {
            fields.extend(line.split_whitespace());
        }
        if fields.last() == Some(&"") {
            fields.pop();
        }
        if ncols == 0 {
            ncols = fields.len();
        } else if fields.len() != ncols {
            return Err(Error::InvalidInput(format!(
                "{} line {}: {} fields, where the first row has {ncols}",
                path.display(),
                n + 1,
                fields.len()
            )));
        }
        for &field in &fields {
            values.push(field.parse::<f64>().map_err(|_| {
                Error::InvalidInput(format!(
                    "{} line {}: {field:?} is not a number",
                    path.display(),
                    n + 1
                ))
            })?);
        }
    }
    Ok(MotRows { values, ncols })
}

/// Parses a space-delimited 6-column MOTS file (`frame id class_id h w rle`)
/// and validates every compressed RLE string upfront via [`Masks::from_rle_strings`].
pub(crate) fn parse_mots_file(
    path: &Path,
    seq_name: &str,
    what: &str,
    num_frames: Option<usize>,
    allow_ignore: bool,
) -> Result<MotsParsed> {
    let text = read_text(path, what)?;
    let mut frame_ids = Vec::new();
    let mut track_ids = Vec::new();
    let mut track_id_missing = Vec::new();
    let mut any_missing_track_id = false;
    let mut class_ids = Vec::new();
    let mut crowd = Vec::new();
    let mut sizes = Vec::new();
    let mut rle_slices: Vec<&str> = Vec::new();

    for (line_idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let fields = match (
            it.next(),
            it.next(),
            it.next(),
            it.next(),
            it.next(),
            it.next(),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) if it.next().is_none() => {
                [a, b, c, d, e, f]
            }
            _ => {
                let got = line.split_whitespace().count();
                return Err(Error::InvalidInput(format!(
                    "sequence {seq_name} ({}): line {}: expected 6 space-delimited columns \
                     (frame id class_id h w rle), got {got}",
                    path.display(),
                    line_idx + 1,
                )));
            }
        };
        let line_no = line_idx + 1;
        let frame: u64 = fields[0].parse().map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: frame {:?} is not a positive integer",
                path.display(),
                fields[0]
            ))
        })?;
        if frame < 1 || num_frames.is_some_and(|nf| frame > nf as u64) {
            return Err(Error::InvalidInput(match num_frames {
                Some(nf) => format!(
                    "sequence {seq_name} ({}): line {line_no}: frame {frame} is out of range 1..={nf}",
                    path.display()
                ),
                None => format!(
                    "sequence {seq_name} ({}): line {line_no}: frame {frame} must be >= 1",
                    path.display()
                ),
            }));
        }
        let raw_id: i64 = fields[1].parse().map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: track id {:?} is not an integer",
                path.display(),
                fields[1]
            ))
        })?;
        let class_id: u64 = fields[2].parse().map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: class_id {:?} is not a non-negative integer",
                path.display(),
                fields[2]
            ))
        })?;
        i64::try_from(class_id).map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: class_id {class_id} exceeds i64::MAX",
                path.display()
            ))
        })?;
        let is_ignore = allow_ignore && class_id == 10;
        let (track_id, missing_tid) = if is_ignore {
            match u64::try_from(raw_id) {
                Ok(id) => (id, false),
                Err(_) => {
                    any_missing_track_id = true;
                    (0, true)
                }
            }
        } else {
            let id = u64::try_from(raw_id).map_err(|_| {
                Error::InvalidInput(format!(
                    "sequence {seq_name} ({}): line {line_no}: track id {raw_id} must be >= 0",
                    path.display()
                ))
            })?;
            (id, false)
        };
        let h: u32 = fields[3].parse().map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: img_height {:?} is not a positive integer",
                path.display(),
                fields[3]
            ))
        })?;
        let w: u32 = fields[4].parse().map_err(|_| {
            Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: img_width {:?} is not a positive integer",
                path.display(),
                fields[4]
            ))
        })?;
        if h == 0 || w == 0 {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name} ({}): line {line_no}: image dimensions {h}x{w} must be positive",
                path.display()
            )));
        }

        frame_ids.push(frame);
        track_ids.push(track_id);
        track_id_missing.push(missing_tid);
        class_ids.push(class_id);
        crowd.push(is_ignore);
        sizes.push((h, w));
        rle_slices.push(fields[5]);
    }

    let masks = Masks::from_rle_strings(&rle_slices, &sizes).map_err(|e| match e {
        Error::InvalidInput(msg) => {
            Error::InvalidInput(format!("sequence {seq_name} ({}): {msg}", path.display()))
        }
        other => other,
    })?;

    Ok(MotsParsed {
        frame_ids,
        track_ids,
        track_id_missing: any_missing_track_id.then_some(track_id_missing),
        class_ids,
        crowd,
        masks,
    })
}

fn pred_sequence_files(
    pred_folder: &Path,
    seqmap: Option<&Path>,
    gt: Option<&Dataset>,
) -> Result<Vec<(String, PathBuf, Option<usize>)>> {
    if let Some(path) = seqmap {
        let names = read_seqmap_checked(path)?;
        return match gt {
            Some(gt) => {
                let sequences = gt.sequences();
                if sequences.is_empty() {
                    return Err(Error::InvalidInput(
                        "ground-truth dataset has no sequences".into(),
                    ));
                }
                names
                    .into_iter()
                    .map(|name| {
                        let seq_idx =
                            sequences
                                .iter()
                                .position(|s| s.name() == name)
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "sequence {name} in seqmap is not in ground-truth dataset"
                                    ))
                                })?;
                        let pred = pred_folder.join(format!("{name}.txt"));
                        Ok((name, pred, Some(seq_idx)))
                    })
                    .collect()
            }
            None => Ok(names
                .into_iter()
                .map(|name| {
                    let pred = pred_folder.join(format!("{name}.txt"));
                    (name, pred, None)
                })
                .collect()),
        };
    }

    if let Some(gt) = gt {
        let sequences = gt.sequences();
        if sequences.is_empty() {
            return Err(Error::InvalidInput(
                "ground-truth dataset has no sequences".into(),
            ));
        }
        return sequences
            .iter()
            .enumerate()
            .map(|(idx, seq)| {
                let name = seq.name();
                validate_sequence_name(name)?;
                Ok((
                    name.to_owned(),
                    pred_folder.join(format!("{name}.txt")),
                    Some(idx),
                ))
            })
            .collect();
    }

    let entries = std::fs::read_dir(pred_folder).map_err(|e| {
        Error::io(
            e,
            format_args!("cannot read prediction folder {}", pred_folder.display()),
        )
    })?;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "txt") {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if !stem.starts_with('.') {
                validate_sequence_name(stem)?;
                files.push((stem.to_owned(), path, None));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

struct MotCommonRow {
    track_id: u64,
    xywh: [f64; 4],
    conf: f64,
    raw_class: i64,
}

fn parse_mot_common_fields(
    row: &[f64],
    ncols: usize,
    bad: &impl Fn(String) -> Error,
) -> Result<MotCommonRow> {
    let track_id = id_from_f64(row[1])
        .filter(|&id| i64::try_from(id).is_ok())
        .ok_or_else(|| {
            bad(format!(
                "track id {} is not a whole number in 0..={}",
                row[1],
                i64::MAX
            ))
        })?;
    let xywh = [row[2], row[3], row[4], row[5]];
    if let Some(v) = xywh.iter().find(|v| !v.is_finite()) {
        return Err(bad(format!("box value {v} is not a finite number")));
    }
    if !corner_area(xywh).is_finite() {
        return Err(bad(format!(
            "box {xywh:?} reaches past the largest float, so its IoU is not a number"
        )));
    }
    let conf = match row.get(6) {
        Some(&c) if !c.is_finite() => {
            return Err(bad(format!("confidence {c} is not a finite number")));
        }
        Some(&c) => c,
        None => 1.0,
    };
    let raw_class = if ncols >= 8 {
        let c = row[7];
        if !c.is_finite() {
            return Err(bad(format!("class {c} is not a finite number")));
        }
        c.trunc() as i64
    } else {
        1
    };
    Ok(MotCommonRow {
        track_id,
        xywh,
        conf,
        raw_class,
    })
}

fn mot_pedestrian_classes() -> Result<Classes> {
    Classes::from_categories(vec![Category {
        id: 1,
        name: "pedestrian".to_owned(),
        ..Default::default()
    }])
}

/// Loads a MOTChallenge ground-truth folder (`{gt_folder}/{seq}/gt/gt.txt` and
/// `{gt_folder}/{seq}/seqinfo.ini`) into a sequence-backed [`Dataset`].
///
/// Each sequence gets `labels = [1; n]` (`pedestrian`) and preserves MOTChallenge's
/// `"raw_class_id"` (when `>= 8` columns), `"conf"`, `"zero_marked"`, and
/// `"visibility"` columns in `Annotations::table()`.
///
/// # Errors
///
/// Returns [`Error::Io`] on missing/unreadable files or folders and
/// [`Error::InvalidInput`] on invalid `seqinfo.ini`, non-UTF-8 content,
/// malformed rows, fewer than 6 columns, out-of-range frames, negative/fractional
/// track ids, or non-finite box/confidence/class/visibility values.
pub fn load_mot(gt_folder: &Path, seqmap: Option<&Path>) -> Result<Dataset> {
    let names = sequence_names(gt_folder, seqmap)?;
    let classes = mot_pedestrian_classes()?;
    let mut sequences = Vec::with_capacity(names.len());

    for seq_name in names {
        let dir = gt_folder.join(&seq_name);
        let seqinfo = read_seqinfo(&dir.join("seqinfo.ini"))?;
        let rows = read_mot_rows_file(&dir.join("gt").join("gt.txt"), "ground-truth")?;
        if !rows.values.is_empty() && rows.ncols < 6 {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: ground truth rows need at least 6 columns, got {}",
                rows.ncols
            )));
        }

        let n = rows.values.len().checked_div(rows.ncols).unwrap_or(0);
        let mut frame_ids = Vec::with_capacity(n);
        let mut track_ids = Vec::with_capacity(n);
        let mut boxes = Vec::with_capacity(n);
        let mut confs = Vec::with_capacity(n);
        let mut zero_marked = Vec::with_capacity(n);
        let mut raw_classes = Vec::with_capacity(n);
        let mut visibilities = Vec::with_capacity(n);

        if n > 0 {
            for (i, row) in rows.values.chunks_exact(rows.ncols).enumerate() {
                let bad = |msg: String| {
                    Error::InvalidInput(format!("sequence {seq_name}: ground truth row {i}: {msg}"))
                };
                let frame = id_from_f64(row[0])
                    .filter(|&f| f >= 1 && f <= seqinfo.length as u64)
                    .ok_or_else(|| {
                        bad(format!(
                            "frame {} is not a whole number from 1 to {}",
                            row[0], seqinfo.length
                        ))
                    })?;
                let common = parse_mot_common_fields(row, rows.ncols, &bad)?;
                let vis = match row.get(8) {
                    Some(&v) if !v.is_finite() => {
                        return Err(bad(format!("visibility {v} is not a finite number")));
                    }
                    Some(&v) => v,
                    None => 1.0,
                };

                frame_ids.push(frame);
                track_ids.push(common.track_id);
                boxes.push(common.xywh);
                confs.push(common.conf);
                zero_marked.push(rows.ncols >= 7 && common.conf.trunc() == 0.0);
                raw_classes.push(common.raw_class);
                visibilities.push(vis);
            }
        }

        let mut table = ColumnTable::new(n);
        table.insert_full(cols::CATEGORY_ID, ColumnData::U64(vec![1u64; n]))?;
        table.insert_full(cols::ISCROWD, ColumnData::Bool(vec![false; n]))?;
        table.insert_full(cols::BBOX, ColumnData::Boxes(boxes))?;
        table.insert_full(cols::TRACK_ID, ColumnData::U64(track_ids))?;
        table.insert_full(cols::FRAME_ID, ColumnData::U64(frame_ids))?;
        table.insert_full(cols::CONF, ColumnData::F64(confs))?;
        table.insert_full(cols::ZERO_MARKED, ColumnData::Bool(zero_marked))?;
        table.insert_full(cols::VISIBILITY, ColumnData::F64(visibilities))?;
        table.insert_full(cols::RAW_CLASS_ID, ColumnData::I64(raw_classes))?;

        let annotations = Annotations::from_table(table);
        let seq = Sequence::new(seq_name, seqinfo.length, annotations)?
            .with_dims(seqinfo.width, seqinfo.height)
            .with_frame_rate(seqinfo.frame_rate)
            .with_classes(classes.clone());
        sequences.push(seq);
    }

    Dataset::from_sequences(classes, sequences)
}

/// Loads MOTChallenge prediction files (`{pred_folder}/{seq}.txt`) into [`Predictions`].
///
/// When `seqmap` is provided, only the sequences listed in that seqmap are
/// loaded. When `gt` is provided, validates frame indices against each
/// sequence's `num_frames` and populates `image_ids` and `sequence_ids` aligned
/// to `gt`.
pub fn load_mot_predictions(
    pred_folder: &Path,
    seqmap: Option<&Path>,
    gt: Option<&Dataset>,
) -> Result<Predictions> {
    let files = pred_sequence_files(pred_folder, seqmap, gt)?;
    let mut boxes = Vec::new();
    let mut scores = Vec::new();
    let mut track_ids = Vec::new();
    let mut frame_ids = Vec::new();
    let mut sequence_names = Vec::new();
    let mut raw_classes = Vec::new();
    let mut image_ids = gt.map(|_| Vec::new());
    let mut sequence_ids = gt.map(|_| Vec::new());

    for (seq_name, path, seq_idx) in files {
        let rows = read_mot_rows_file(&path, "prediction")?;
        if !rows.values.is_empty() && rows.ncols < 6 {
            return Err(Error::InvalidInput(format!(
                "sequence {seq_name}: prediction rows need at least 6 columns, got {}",
                rows.ncols
            )));
        }
        if rows.ncols == 0 {
            continue;
        }
        let gt_seq = gt.and_then(|d| seq_idx.map(|idx| &d.sequences()[idx]));
        for (i, row) in rows.values.chunks_exact(rows.ncols).enumerate() {
            let bad = |msg: String| {
                Error::InvalidInput(format!("sequence {seq_name}: prediction row {i}: {msg}"))
            };
            let frame = id_from_f64(row[0])
                .filter(|&f| f >= 1)
                .ok_or_else(|| bad(format!("frame {} is not a whole number 1 or more", row[0])))?;
            if let Some(seq) = gt_seq
                && frame > seq.num_frames() as u64
            {
                return Err(bad(format!(
                    "frame {frame} is out of range 1..={}",
                    seq.num_frames()
                )));
            }
            let common = parse_mot_common_fields(row, rows.ncols, &bad)?;

            boxes.push(common.xywh);
            scores.push(common.conf);
            track_ids.push(common.track_id);
            frame_ids.push(frame);
            sequence_names.push(seq_name.clone());
            raw_classes.push(common.raw_class);
            if let (Some(img_ids), Some(seq_ids), Some(seq)) =
                (image_ids.as_mut(), sequence_ids.as_mut(), gt_seq)
            {
                img_ids.push(seq.frames()[(frame - 1) as usize].id());
                seq_ids.push(seq.id());
            }
        }
    }

    let n = boxes.len();
    let mut table = ColumnTable::new(n);
    table.insert_full(cols::CATEGORY_ID, ColumnData::U64(vec![1u64; n]))?;
    table.insert_full(cols::ISCROWD, ColumnData::Bool(vec![false; n]))?;
    table.insert_full(cols::BBOX, ColumnData::Boxes(boxes))?;
    table.insert_full(cols::SCORE, ColumnData::F64(scores))?;
    table.insert_full(cols::TRACK_ID, ColumnData::U64(track_ids))?;
    table.insert_full(cols::FRAME_ID, ColumnData::U64(frame_ids))?;
    table.insert_full(cols::SEQUENCE_NAME, ColumnData::Strings(sequence_names))?;
    table.insert_full(cols::RAW_CLASS_ID, ColumnData::I64(raw_classes))?;
    if let Some(img_ids) = image_ids {
        table.insert_full(cols::IMAGE_ID, ColumnData::U64(img_ids))?;
    }
    if let Some(seq_ids) = sequence_ids {
        table.insert_full(cols::SEQUENCE_ID, ColumnData::U64(seq_ids))?;
    }
    Ok(Predictions::from_table(table))
}

// ---------------------------------------------------------------------------
fn mots_classes(seen_classes: &BTreeSet<u64>) -> Result<Classes> {
    let mut categories = Vec::with_capacity(seen_classes.len());
    for &id in seen_classes {
        let name = match id {
            1 => "car".to_owned(),
            2 => "pedestrian".to_owned(),
            other => format!("class_{other}"),
        };
        categories.push(Category {
            id,
            name,
            ..Default::default()
        });
    }
    Classes::from_categories(categories)
}

/// Loads a MOTS ground-truth folder (`{gt_folder}/{seq}/gt/gt.txt` and
/// `{gt_folder}/{seq}/seqinfo.ini`) into a sequence-backed [`Dataset`].
///
/// Space-delimited 6-column format (`frame id class_id h w rle`). Class `10`
/// rows become `crowd = true` ignore regions (accepting `id = -1` or shared
/// ids); non-ignore rows require non-negative `track_id`. Every compressed RLE
/// string is validated upfront via [`Masks::from_rle_strings`].
///
/// # Errors
///
/// Returns [`Error::Io`] on missing/unreadable files or folders and
/// [`Error::InvalidInput`] on invalid `seqinfo.ini`, non-UTF-8 content, wrong
/// column counts, invalid frame/id/class/dimensions, or invalid RLE counts.
pub fn load_mots(gt_folder: &Path, seqmap: Option<&Path>) -> Result<Dataset> {
    let names = sequence_names(gt_folder, seqmap)?;
    let mut seen_classes = BTreeSet::new();

    struct ParsedSeq {
        name: String,
        seqinfo: SeqInfo,
        parsed: MotsParsed,
    }
    let mut parsed_seqs = Vec::with_capacity(names.len());
    for seq_name in names {
        let dir = gt_folder.join(&seq_name);
        let seqinfo = read_seqinfo(&dir.join("seqinfo.ini"))?;
        let parsed = parse_mots_file(
            &dir.join("gt").join("gt.txt"),
            &seq_name,
            "ground-truth",
            Some(seqinfo.length),
            true,
        )?;
        for (&cid, &is_crowd) in parsed.class_ids.iter().zip(&parsed.crowd) {
            if !is_crowd {
                seen_classes.insert(cid);
            }
        }
        parsed_seqs.push(ParsedSeq {
            name: seq_name,
            seqinfo,
            parsed,
        });
    }

    let classes = mots_classes(&seen_classes)?;
    let mut sequences = Vec::with_capacity(parsed_seqs.len());
    for item in parsed_seqs {
        let n = item.parsed.frame_ids.len();
        let mut table = ColumnTable::new(n);
        table.insert_full(cols::CATEGORY_ID, ColumnData::U64(item.parsed.class_ids))?;
        table.insert_full(cols::ISCROWD, ColumnData::Bool(item.parsed.crowd))?;
        table.insert_full(cols::MASK, ColumnData::Masks(item.parsed.masks))?;
        table.insert(
            cols::TRACK_ID,
            crate::data::ColumnEntry::sparse(
                ColumnData::U64(item.parsed.track_ids),
                item.parsed.track_id_missing,
            ),
        )?;
        table.insert_full(cols::FRAME_ID, ColumnData::U64(item.parsed.frame_ids))?;

        let annotations = Annotations::from_table(table);
        let seq = Sequence::new(item.name, item.seqinfo.length, annotations)?
            .with_dims(item.seqinfo.width, item.seqinfo.height)
            .with_frame_rate(item.seqinfo.frame_rate)
            .with_classes(classes.clone());
        sequences.push(seq);
    }

    Dataset::from_sequences(classes, sequences)
}

/// Loads MOTS prediction files (`{pred_folder}/{seq}.txt`) into [`Predictions`].
///
/// Space-delimited 6-column format (`frame id class_id h w rle`). Validates
/// positive dimensions, non-negative `track_id` and `class_id`, and all RLE
/// strings upfront via [`Masks::from_rle_strings`]. When `seqmap` is provided,
/// only the sequences listed in that seqmap are loaded. When `gt` is provided,
/// validates frames against `gt`'s sequences and populates `image_ids` and
/// `sequence_ids`.
pub fn load_mots_predictions(
    pred_folder: &Path,
    seqmap: Option<&Path>,
    gt: Option<&Dataset>,
) -> Result<Predictions> {
    let files = pred_sequence_files(pred_folder, seqmap, gt)?;
    let mut mask_batches = Vec::with_capacity(files.len());
    let mut labels = Vec::new();
    let mut track_ids = Vec::new();
    let mut frame_ids = Vec::new();
    let mut sequence_names = Vec::new();
    let mut image_ids = gt.map(|_| Vec::new());
    let mut sequence_ids = gt.map(|_| Vec::new());

    for (seq_name, path, seq_idx) in files {
        let gt_seq = gt.and_then(|d| seq_idx.map(|idx| &d.sequences()[idx]));
        let parsed = parse_mots_file(
            &path,
            &seq_name,
            "prediction",
            gt_seq.map(Sequence::num_frames),
            false,
        )?;
        let n = parsed.frame_ids.len();
        if n == 0 {
            continue;
        }
        if let (Some(img_ids), Some(seq_ids), Some(seq)) =
            (image_ids.as_mut(), sequence_ids.as_mut(), gt_seq)
        {
            for &f in &parsed.frame_ids {
                img_ids.push(seq.frames()[(f - 1) as usize].id());
                seq_ids.push(seq.id());
            }
        }
        labels.extend(parsed.class_ids);
        track_ids.extend(parsed.track_ids);
        frame_ids.extend(parsed.frame_ids);
        sequence_names.resize(sequence_names.len() + n, seq_name);
        mask_batches.push(parsed.masks);
    }

    let n = labels.len();
    let batch_refs: Vec<&Masks> = mask_batches.iter().collect();
    let masks = Masks::concat(&batch_refs);

    let mut table = ColumnTable::new(n);
    table.insert_full(cols::CATEGORY_ID, ColumnData::U64(labels))?;
    table.insert_full(cols::ISCROWD, ColumnData::Bool(vec![false; n]))?;
    table.insert_full(cols::MASK, ColumnData::Masks(masks))?;
    table.insert_full(cols::SCORE, ColumnData::F64(vec![1.0; n]))?;
    table.insert_full(cols::TRACK_ID, ColumnData::U64(track_ids))?;
    table.insert_full(cols::FRAME_ID, ColumnData::U64(frame_ids))?;
    table.insert_full(cols::SEQUENCE_NAME, ColumnData::Strings(sequence_names))?;
    if let Some(img_ids) = image_ids {
        table.insert_full(cols::IMAGE_ID, ColumnData::U64(img_ids))?;
    }
    if let Some(seq_ids) = sequence_ids {
        table.insert_full(cols::SEQUENCE_ID, ColumnData::U64(seq_ids))?;
    }
    Ok(Predictions::from_table(table))
}

// ---------------------------------------------------------------------------
// TAO / BURST (COCO-video JSON)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TaoDatasetRaw {
    videos: Vec<TaoVideoRaw>,
    images: Vec<TaoImageRaw>,
    #[serde(default)]
    tracks: Option<Vec<TaoTrackRaw>>,
    annotations: Vec<TaoAnnotationRaw>,
    categories: Vec<Category>,
}

#[derive(Deserialize)]
struct TaoVideoRaw {
    #[serde(deserialize_with = "deserialize_uint")]
    id: u64,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    width: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    height: Option<u32>,
    #[serde(default)]
    frame_rate: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_uint_vec")]
    neg_category_ids: Vec<u64>,
    #[serde(default, deserialize_with = "deserialize_uint_vec")]
    not_exhaustive_category_ids: Vec<u64>,
}

#[derive(Deserialize)]
struct TaoImageRaw {
    #[serde(deserialize_with = "deserialize_uint")]
    id: u64,
    #[serde(deserialize_with = "deserialize_uint")]
    video_id: u64,
    #[serde(default)]
    file_name: String,
    #[serde(default, deserialize_with = "deserialize_uint")]
    height: u32,
    #[serde(default, deserialize_with = "deserialize_uint")]
    width: u32,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    frame_index: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    license: Option<u64>,
    #[serde(default)]
    coco_url: Option<String>,
    #[serde(default)]
    flickr_url: Option<String>,
    #[serde(default)]
    date_captured: Option<String>,
    #[serde(default, deserialize_with = "deserialize_uint_vec")]
    neg_category_ids: Vec<u64>,
    #[serde(default, deserialize_with = "deserialize_uint_vec")]
    not_exhaustive_category_ids: Vec<u64>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
struct TaoTrackRaw {
    #[serde(deserialize_with = "deserialize_uint")]
    id: u64,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    video_id: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    category_id: Option<u64>,
}

#[derive(Deserialize)]
struct TaoAnnotationRaw {
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    id: Option<u64>,
    #[serde(deserialize_with = "deserialize_uint")]
    image_id: u64,
    #[serde(deserialize_with = "deserialize_uint")]
    category_id: u64,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    track_id: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    video_id: Option<u64>,
    #[serde(default)]
    bbox: Option<[f64; 4]>,
    #[serde(default)]
    area: Option<f64>,
    #[serde(default)]
    segmentation: Option<Segmentation>,
    #[serde(default, deserialize_with = "deserialize_flag")]
    iscrowd: bool,
}

#[derive(Deserialize)]
struct TaoPredictionRaw {
    #[serde(deserialize_with = "deserialize_uint")]
    image_id: u64,
    #[serde(deserialize_with = "deserialize_uint")]
    category_id: u64,
    #[serde(deserialize_with = "deserialize_uint")]
    track_id: u64,
    score: f64,
    #[serde(default, deserialize_with = "deserialize_opt_uint")]
    video_id: Option<u64>,
    #[serde(default)]
    bbox: Option<[f64; 4]>,
    #[serde(default)]
    segmentation: Option<Segmentation>,
}

#[derive(Clone, Copy)]
struct RowCtx(&'static str, usize);

impl std::fmt::Display for RowCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}[{}]", self.0, self.1)
    }
}

fn push_sparse<T>(
    vals: &mut Vec<T>,
    missing: &mut Vec<bool>,
    val: Option<T>,
    default: impl FnOnce() -> T,
) {
    match val {
        Some(v) => {
            vals.push(v);
            missing.push(false);
        }
        None => {
            vals.push(default());
            missing.push(true);
        }
    }
}

fn check_i64_id(val: u64, what: impl std::fmt::Display) -> Result<()> {
    i64::try_from(val)
        .map_err(|_| Error::InvalidInput(format!("{what} {val} exceeds i64::MAX")))?;
    Ok(())
}

fn validate_bbox_finite(bbox: [f64; 4], what: impl std::fmt::Display) -> Result<()> {
    if let Some(v) = bbox.iter().find(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{what}: box value {v} is not a finite number"
        )));
    }
    if !corner_area(bbox).is_finite() {
        return Err(Error::InvalidInput(format!(
            "{what}: box {bbox:?} reaches past the largest float, so its IoU is not a number"
        )));
    }
    Ok(())
}

fn seg_canvas_size(seg: &Segmentation, img_h: u32, img_w: u32) -> (u32, u32) {
    if img_h > 0 && img_w > 0 {
        (img_h, img_w)
    } else {
        match seg {
            Segmentation::CompressedRle { size, .. }
            | Segmentation::UncompressedRle { size, .. } => (size[0], size[1]),
            Segmentation::Polygon(_) | Segmentation::PolygonText(_) | Segmentation::Rect(_) => {
                (img_h, img_w)
            }
        }
    }
}

fn empty_segmentation() -> (Segmentation, u32, u32) {
    (Segmentation::Polygon(Vec::new()), 0, 0)
}

fn common_frame_dims(frames: &[Image]) -> (Option<u32>, Option<u32>) {
    let mut w: Option<u32> = None;
    let mut h: Option<u32> = None;
    let mut w_ok = true;
    let mut h_ok = true;
    for frame in frames {
        if let Some(fw) = frame.width() {
            match w {
                None => w = Some(fw),
                Some(prev) if prev != fw => w_ok = false,
                _ => {}
            }
        }
        if let Some(fh) = frame.height() {
            match h {
                None => h = Some(fh),
                Some(prev) if prev != fh => h_ok = false,
                _ => {}
            }
        }
    }
    (w_ok.then_some(w).flatten(), h_ok.then_some(h).flatten())
}

/// Loads a TAO / BURST COCO-video ground-truth JSON file into a
/// sequence-backed [`Dataset`].
///
/// Preserves real video ids (as `Sequence::id()`), real image ids (as
/// `Image::id()`), federated `neg_category_ids` /
/// `not_exhaustive_category_ids` on both sequences and frames, and category
/// `frequency` buckets (`"r"`, `"c"`, `"f"`). Images within each video are
/// ordered by `(frame_index if present, else image id / file order)` and
/// mapped to 1-based `frame_ids`. Supports `bbox` and/or `segmentation`
/// (compressed RLE, uncompressed RLE, and polygons).
///
/// # Errors
///
/// Returns [`Error::Io`] on missing/unreadable files (preserving
/// [`std::io::ErrorKind`]), [`Error::Json`] on malformed JSON or missing
/// required top-level keys (`videos`, `images`, `annotations`, `categories`),
/// and [`Error::InvalidInput`] on duplicate video/image/category/track ids,
/// unknown `video_id`/`image_id`/`category_id` references, mismatched
/// `video_id`, non-finite box/area/polygon values, or invalid masks.
pub fn load_tao(gt_json: &Path) -> Result<Dataset> {
    let bytes = std::fs::read(gt_json).map_err(|e| {
        Error::io(
            e,
            format_args!("cannot read TAO file {}", gt_json.display()),
        )
    })?;
    let raw: TaoDatasetRaw = serde_json::from_slice(&bytes).map_err(Error::Json)?;

    // Validate categories (unique ids via Classes::from_categories + i64 range).
    let mut cat_ids =
        FxHashSet::with_capacity_and_hasher(raw.categories.len(), rustc_hash::FxBuildHasher);
    for cat in &raw.categories {
        check_i64_id(cat.id, "category id")?;
        cat_ids.insert(cat.id);
    }
    let classes = Classes::from_categories(raw.categories)?;

    // Validate videos (unique ids, positive finite frame_rate if present).
    let mut video_idx_by_id: FxHashMap<u64, usize> =
        FxHashMap::with_capacity_and_hasher(raw.videos.len(), rustc_hash::FxBuildHasher);
    for (idx, video) in raw.videos.iter().enumerate() {
        check_i64_id(video.id, "video id")?;
        if video_idx_by_id.insert(video.id, idx).is_some() {
            return Err(Error::InvalidInput(format!(
                "duplicate video id {}",
                video.id
            )));
        }
        if let Some(fps) = video.frame_rate
            && (!fps.is_finite() || fps <= 0.0)
        {
            return Err(Error::InvalidInput(format!(
                "video {}: frame_rate must be finite and positive, got {fps}",
                video.id
            )));
        }
    }

    // Group images by video, validating uniqueness and video_id references.
    struct IndexedImage {
        image: Image,
        frame_index: Option<u64>,
        file_order: usize,
    }
    let mut images_by_video: Vec<Vec<IndexedImage>> =
        (0..raw.videos.len()).map(|_| Vec::new()).collect();
    let mut seen_image_ids: FxHashSet<u64> =
        FxHashSet::with_capacity_and_hasher(raw.images.len(), rustc_hash::FxBuildHasher);
    for (file_order, img) in raw.images.into_iter().enumerate() {
        check_i64_id(img.id, "image id")?;
        if !seen_image_ids.insert(img.id) {
            return Err(Error::InvalidInput(format!(
                "duplicate image id {}",
                img.id
            )));
        }
        let &vid_idx = video_idx_by_id.get(&img.video_id).ok_or_else(|| {
            Error::InvalidInput(format!(
                "image {}: unknown video_id {}",
                img.id, img.video_id
            ))
        })?;
        let given = ImageKeys::default()
            .with(ImageKeys::FILE_NAME, !img.file_name.is_empty())
            .with(ImageKeys::WIDTH, img.width != 0)
            .with(ImageKeys::HEIGHT, img.height != 0)
            .with(
                ImageKeys::NEG_CATEGORY_IDS,
                !img.neg_category_ids.is_empty(),
            )
            .with(
                ImageKeys::NOT_EXHAUSTIVE_CATEGORY_IDS,
                !img.not_exhaustive_category_ids.is_empty(),
            );
        let record = types::Image {
            id: img.id,
            file_name: img.file_name,
            height: img.height,
            width: img.width,
            license: img.license,
            coco_url: img.coco_url,
            flickr_url: img.flickr_url,
            date_captured: img.date_captured,
            neg_category_ids: img.neg_category_ids,
            not_exhaustive_category_ids: img.not_exhaustive_category_ids,
            extra: img.extra,
        };
        images_by_video[vid_idx].push(IndexedImage {
            image: Image::of(record, given),
            frame_index: img.frame_index,
            file_order,
        });
    }

    // Order images within each video and build image_id -> (vid_idx, frame_id_1based, h, w).
    let mut frames_by_video: Vec<Vec<Image>> = Vec::with_capacity(raw.videos.len());
    let mut image_lookup: FxHashMap<u64, (usize, u64, u32, u32)> =
        FxHashMap::with_capacity_and_hasher(seen_image_ids.len(), rustc_hash::FxBuildHasher);
    for (vid_idx, mut imgs) in images_by_video.into_iter().enumerate() {
        imgs.sort_by_key(|item| {
            (
                item.frame_index.is_none(),
                item.frame_index.unwrap_or(0),
                item.image.id(),
                item.file_order,
            )
        });
        let vid_h = raw.videos[vid_idx].height.filter(|&h| h > 0);
        let vid_w = raw.videos[vid_idx].width.filter(|&w| w > 0);
        let mut frames = Vec::with_capacity(imgs.len());
        for (pos, item) in imgs.into_iter().enumerate() {
            let fid = pos as u64 + 1;
            let h = item.image.height().or(vid_h).unwrap_or(0);
            let w = item.image.width().or(vid_w).unwrap_or(0);
            image_lookup.insert(item.image.id(), (vid_idx, fid, h, w));
            frames.push(item.image);
        }
        frames_by_video.push(frames);
    }

    // Validate optional tracks table.
    if let Some(tracks) = &raw.tracks {
        let mut seen_track_ids: FxHashSet<u64> =
            FxHashSet::with_capacity_and_hasher(tracks.len(), rustc_hash::FxBuildHasher);
        for (i, track) in tracks.iter().enumerate() {
            check_i64_id(track.id, format_args!("{}.id", RowCtx("tracks", i)))?;
            if !seen_track_ids.insert(track.id) {
                return Err(Error::InvalidInput(format!(
                    "duplicate track id {}",
                    track.id
                )));
            }
            if let Some(vid) = track.video_id
                && !video_idx_by_id.contains_key(&vid)
            {
                return Err(Error::InvalidInput(format!(
                    "track {}: unknown video_id {vid}",
                    track.id
                )));
            }
            if let Some(cid) = track.category_id
                && !cat_ids.contains(&cid)
            {
                return Err(Error::InvalidInput(format!(
                    "track {}: unknown category_id {cid}",
                    track.id
                )));
            }
        }
    }

    // Dataset-wide optional column presence so `concat_parts` sees identical schemas.
    let any_id = raw.annotations.iter().any(|a| a.id.is_some());
    let any_bbox = raw.annotations.iter().any(|a| a.bbox.is_some());
    let any_area = raw.annotations.iter().any(|a| a.area.is_some());
    let any_seg = raw.annotations.iter().any(|a| a.segmentation.is_some());

    struct SeqAnnsBuilder {
        ids: Vec<u64>,
        id_missing: Vec<bool>,
        category_ids: Vec<u64>,
        iscrowd: Vec<bool>,
        frame_ids: Vec<u64>,
        track_ids: Vec<u64>,
        track_id_missing: Vec<bool>,
        boxes: Vec<[f64; 4]>,
        bbox_missing: Vec<bool>,
        areas: Vec<f64>,
        area_missing: Vec<bool>,
        segs: Vec<(Segmentation, u32, u32)>,
        seg_missing: Vec<bool>,
    }
    impl SeqAnnsBuilder {
        fn new() -> Self {
            Self {
                ids: Vec::new(),
                id_missing: Vec::new(),
                category_ids: Vec::new(),
                iscrowd: Vec::new(),
                frame_ids: Vec::new(),
                track_ids: Vec::new(),
                track_id_missing: Vec::new(),
                boxes: Vec::new(),
                bbox_missing: Vec::new(),
                areas: Vec::new(),
                area_missing: Vec::new(),
                segs: Vec::new(),
                seg_missing: Vec::new(),
            }
        }
    }

    let mut builders: Vec<SeqAnnsBuilder> = (0..raw.videos.len())
        .map(|_| SeqAnnsBuilder::new())
        .collect();

    for (i, ann) in raw.annotations.into_iter().enumerate() {
        let what = RowCtx("annotations", i);
        let &(vid_idx, fid, img_h, img_w) = image_lookup.get(&ann.image_id).ok_or_else(|| {
            Error::InvalidInput(format!("{what}: unknown image_id {}", ann.image_id))
        })?;
        let owning_vid = raw.videos[vid_idx].id;
        if let Some(vid) = ann.video_id
            && vid != owning_vid
        {
            return Err(Error::InvalidInput(format!(
                "{what}: video_id {vid} does not match owning video id {owning_vid} for image_id {}",
                ann.image_id
            )));
        }
        if !cat_ids.contains(&ann.category_id) {
            return Err(Error::InvalidInput(format!(
                "{what}: unknown category_id {}",
                ann.category_id
            )));
        }
        if let Some(id) = ann.id {
            check_i64_id(id, format_args!("{what}.id"))?;
        }
        let (track_id, tid_missing) = match ann.track_id {
            Some(tid) => {
                check_i64_id(tid, format_args!("{what}.track_id"))?;
                (tid, false)
            }
            None if ann.iscrowd => (0, true),
            None => {
                return Err(Error::InvalidInput(format!(
                    "{what}: non-crowd annotation requires track_id"
                )));
            }
        };
        if let Some(bbox) = ann.bbox {
            validate_bbox_finite(bbox, what)?;
        }
        if let Some(area) = ann.area
            && !area.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "{what}: area {area} is not a finite number"
            )));
        }

        let b = &mut builders[vid_idx];
        b.category_ids.push(ann.category_id);
        b.iscrowd.push(ann.iscrowd);
        b.frame_ids.push(fid);
        b.track_ids.push(track_id);
        b.track_id_missing.push(tid_missing);
        if any_id {
            push_sparse(&mut b.ids, &mut b.id_missing, ann.id, || 0);
        }
        if any_bbox {
            push_sparse(&mut b.boxes, &mut b.bbox_missing, ann.bbox, || [0.0; 4]);
        }
        if any_area {
            push_sparse(&mut b.areas, &mut b.area_missing, ann.area, || 0.0);
        }
        if any_seg {
            let seg = ann.segmentation.map(|s| {
                let (h, w) = seg_canvas_size(&s, img_h, img_w);
                (s, h, w)
            });
            push_sparse(&mut b.segs, &mut b.seg_missing, seg, empty_segmentation);
        }
    }

    let mut sequences = Vec::with_capacity(raw.videos.len());
    for ((video, frames), b) in raw.videos.into_iter().zip(frames_by_video).zip(builders) {
        let seq_name = video
            .name
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| video.id.to_string());
        let (frame_w, frame_h) = common_frame_dims(&frames);
        let width = video.width.filter(|&w| w > 0).or(frame_w);
        let height = video.height.filter(|&h| h > 0).or(frame_h);

        let n = b.category_ids.len();
        let annotations = if n == 0 {
            Annotations::default()
        } else {
            let mut table = ColumnTable::new(n);
            table.insert_full(cols::CATEGORY_ID, ColumnData::U64(b.category_ids))?;
            table.insert_full(cols::ISCROWD, ColumnData::Bool(b.iscrowd))?;
            table.insert_full(cols::FRAME_ID, ColumnData::U64(b.frame_ids))?;
            table.insert(
                cols::TRACK_ID,
                ColumnEntry::sparse(ColumnData::U64(b.track_ids), Some(b.track_id_missing)),
            )?;
            if any_id {
                table.insert(
                    cols::ID,
                    ColumnEntry::sparse(ColumnData::U64(b.ids), Some(b.id_missing)),
                )?;
            }
            if any_bbox {
                table.insert(
                    cols::BBOX,
                    ColumnEntry::sparse(ColumnData::Boxes(b.boxes), Some(b.bbox_missing)),
                )?;
            }
            if any_area {
                table.insert(
                    cols::AREA,
                    ColumnEntry::sparse(ColumnData::F64(b.areas), Some(b.area_missing)),
                )?;
            }
            if any_seg {
                let masks = Masks::from_segmentations(b.segs).map_err(|e| match e {
                    Error::InvalidInput(msg) => {
                        Error::InvalidInput(format!("video {seq_name:?}: {msg}"))
                    }
                    other => other,
                })?;
                table.insert(
                    cols::MASK,
                    ColumnEntry::sparse(ColumnData::Masks(masks), Some(b.seg_missing)),
                )?;
            }
            Annotations::from_table(table)
        };

        let seq = Sequence::from_frames(video.id, seq_name, frames, annotations)?
            .with_sequence_dims(width, height)
            .with_frame_rate(video.frame_rate)
            .with_classes(classes.clone())
            .with_neg_category_ids(video.neg_category_ids)
            .with_not_exhaustive_category_ids(video.not_exhaustive_category_ids);
        sequences.push(seq);
    }

    Dataset::from_numbered_sequences(classes, sequences)
}

/// Loads TAO / BURST prediction JSON (`[{image_id, category_id, track_id, score,
/// bbox?, segmentation?, video_id?}]`) into [`Predictions`].
///
/// Requires a finite `score`, valid non-negative integer `image_id`,
/// `category_id`, and `track_id`, and at least one of `bbox` or
/// `segmentation` on every row. When `gt` is provided, resolves every
/// `image_id` across `gt`'s sequences, checks `video_id` matches the owning
/// sequence id when present, and populates `sequence_names`, `sequence_ids`,
/// and 1-based `frame_ids`.
///
/// # Errors
///
/// Returns [`Error::Io`] on missing/unreadable files (preserving
/// [`std::io::ErrorKind`]), [`Error::Json`] on malformed JSON or wrong field
/// types, and [`Error::InvalidInput`] on non-finite scores or boxes, missing
/// geometry, invalid masks, unknown `image_id`, or mismatched `video_id`.
pub fn load_tao_predictions(pred_json: &Path, gt: Option<&Dataset>) -> Result<Predictions> {
    let bytes = std::fs::read(pred_json).map_err(|e| {
        Error::io(
            e,
            format_args!("cannot read TAO predictions file {}", pred_json.display()),
        )
    })?;
    let rows: Vec<TaoPredictionRaw> = serde_json::from_slice(&bytes).map_err(Error::Json)?;

    let gt_lookup = if let Some(gt) = gt {
        let sequences = gt.sequences();
        if sequences.is_empty() {
            return Err(Error::InvalidInput(
                "ground-truth dataset has no sequences".into(),
            ));
        }
        let total_frames: usize = sequences.iter().map(|s| s.frames().len()).sum();
        let mut map: FxHashMap<u64, (u64, &str, u64, u32, u32)> =
            FxHashMap::with_capacity_and_hasher(total_frames, rustc_hash::FxBuildHasher);
        for seq in sequences {
            let sid = seq.id();
            let sname = seq.name();
            let seq_h = seq.height().filter(|&h| h > 0);
            let seq_w = seq.width().filter(|&w| w > 0);
            for (pos, frame) in seq.frames().iter().enumerate() {
                let h = frame.height().or(seq_h).unwrap_or(0);
                let w = frame.width().or(seq_w).unwrap_or(0);
                map.insert(frame.id(), (sid, sname, pos as u64 + 1, h, w));
            }
        }
        Some(map)
    } else {
        None
    };

    let n = rows.len();
    let any_bbox = rows.iter().any(|r| r.bbox.is_some());
    let any_seg = rows.iter().any(|r| r.segmentation.is_some());

    let mut image_ids = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    let mut track_ids = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut boxes = if any_bbox {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut bbox_missing = if any_bbox {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut segs = if any_seg {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut seg_missing = if any_seg {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    struct GtCols {
        sequence_names: Vec<String>,
        sequence_ids: Vec<u64>,
        frame_ids: Vec<u64>,
    }
    let mut gt_cols = gt_lookup.as_ref().map(|_| GtCols {
        sequence_names: Vec::with_capacity(n),
        sequence_ids: Vec::with_capacity(n),
        frame_ids: Vec::with_capacity(n),
    });

    for (i, row) in rows.into_iter().enumerate() {
        let what = RowCtx("predictions", i);
        check_i64_id(row.image_id, format_args!("{what}.image_id"))?;
        check_i64_id(row.category_id, format_args!("{what}.category_id"))?;
        check_i64_id(row.track_id, format_args!("{what}.track_id"))?;
        if !row.score.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{what}: score {} is not a finite number",
                row.score
            )));
        }
        if row.bbox.is_none() && row.segmentation.is_none() {
            return Err(Error::InvalidInput(format!(
                "{what}: prediction must provide bbox and/or segmentation"
            )));
        }
        if let Some(bbox) = row.bbox {
            validate_bbox_finite(bbox, what)?;
        }

        let (img_h, img_w) = if let Some(lookup) = &gt_lookup {
            let &(sid, sname, fid, h, w) = lookup.get(&row.image_id).ok_or_else(|| {
                Error::InvalidInput(format!("{what}: unknown image_id {}", row.image_id))
            })?;
            if let Some(vid) = row.video_id
                && vid != sid
            {
                return Err(Error::InvalidInput(format!(
                    "{what}: video_id {vid} does not match sequence id {sid} for image_id {}",
                    row.image_id
                )));
            }
            if let Some(cols_out) = gt_cols.as_mut() {
                cols_out.sequence_names.push(sname.to_owned());
                cols_out.sequence_ids.push(sid);
                cols_out.frame_ids.push(fid);
            }
            (h, w)
        } else {
            (0, 0)
        };

        image_ids.push(row.image_id);
        labels.push(row.category_id);
        track_ids.push(row.track_id);
        scores.push(row.score);
        if any_bbox {
            push_sparse(&mut boxes, &mut bbox_missing, row.bbox, || [0.0; 4]);
        }
        if any_seg {
            let seg = row.segmentation.map(|s| {
                let (h, w) = seg_canvas_size(&s, img_h, img_w);
                (s, h, w)
            });
            push_sparse(&mut segs, &mut seg_missing, seg, empty_segmentation);
        }
    }

    let mut table = ColumnTable::new(n);
    table.insert_full(cols::IMAGE_ID, ColumnData::U64(image_ids))?;
    table.insert_full(cols::CATEGORY_ID, ColumnData::U64(labels))?;
    table.insert_full(cols::ISCROWD, ColumnData::Bool(vec![false; n]))?;
    table.insert_full(cols::SCORE, ColumnData::F64(scores))?;
    table.insert_full(cols::TRACK_ID, ColumnData::U64(track_ids))?;
    if any_bbox {
        table.insert(
            cols::BBOX,
            ColumnEntry::sparse(ColumnData::Boxes(boxes), Some(bbox_missing)),
        )?;
    }
    if any_seg {
        let masks = Masks::from_segmentations(segs).map_err(|e| match e {
            Error::InvalidInput(msg) => Error::InvalidInput(format!("predictions: {msg}")),
            other => other,
        })?;
        table.insert(
            cols::MASK,
            ColumnEntry::sparse(ColumnData::Masks(masks), Some(seg_missing)),
        )?;
    }
    if let Some(cols_out) = gt_cols {
        table.insert_full(
            cols::SEQUENCE_NAME,
            ColumnData::Strings(cols_out.sequence_names),
        )?;
        table.insert_full(cols::SEQUENCE_ID, ColumnData::U64(cols_out.sequence_ids))?;
        table.insert_full(cols::FRAME_ID, ColumnData::U64(cols_out.frame_ids))?;
    }
    Ok(Predictions::from_table(table))
}
