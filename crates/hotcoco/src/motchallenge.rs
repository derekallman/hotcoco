//! MOTChallenge's text files: `gt.txt`, a tracker's results, and
//! `seqinfo.ini`.
//!
//! Reading one is the same job for the tracking driver, which evaluates the
//! rows, and for [`convert`](crate::convert), which makes a dataset of them.
//! Nothing here knows what a row is for.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::primitives::sim::corner_area;
use crate::types::id_from_f64;

/// A text file's rows, row-major.
pub(crate) struct Rows {
    pub(crate) values: Vec<f64>,
    pub(crate) ncols: usize,
}

/// One row of a file: `frame, id, x, y, w, h[, conf[, class, …]]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Row {
    /// The frame's number, as the file has it.
    pub(crate) frame: u64,
    /// The track id.
    pub(crate) id: u64,
    pub(crate) xywh: [f64; 4],
    /// The confidence, 1 in a row without one.
    pub(crate) conf: f64,
    /// The class, when it is read and there is one.
    pub(crate) class: Option<f64>,
}

/// How [`rows`] reads a table.
pub(crate) struct Reading<'a> {
    /// What the rows are of, for messages: `sequence MOT17-02: prediction`.
    pub(crate) what: &'a str,
    /// The number of frames, when it is known: a frame is then one of
    /// `1..=n`.
    pub(crate) num_frames: Option<usize>,
    /// Whether a row needs a confidence and a class.
    pub(crate) needs_class: bool,
    /// Whether the class column is read, where there is one.
    pub(crate) reads_class: bool,
}

/// The rows of `values`, row-major with `ncols` to a row, each one checked.
///
/// # Errors
///
/// `Error::InvalidInput`, naming the row, for rows with too few columns, for
/// a frame or a track id that is not a whole number in its range, and for a
/// box, a confidence, or a class read that is not finite.
pub(crate) fn rows(values: &[f64], ncols: usize, reading: &Reading<'_>) -> Result<Vec<Row>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    reading.check_columns(ncols)?;
    if values.len() % ncols != 0 {
        return Err(Error::InvalidInput(format!(
            "{} has {} values, which is not a whole number of {ncols}-column rows",
            reading.what,
            values.len()
        )));
    }
    (values.chunks_exact(ncols).enumerate())
        .map(|(i, row)| reading.row(i, row))
        .collect()
}

impl Reading<'_> {
    /// An error unless `ncols` columns are enough.
    pub(crate) fn check_columns(&self, ncols: usize) -> Result<()> {
        let (min, columns) = if self.needs_class {
            (8, "frame, id, x, y, w, h, conf, class")
        } else {
            (6, "frame, id, x, y, w, h")
        };
        if ncols < min {
            return Err(Error::InvalidInput(format!(
                "{} rows need at least {min} columns ({columns}), got {ncols}",
                self.what
            )));
        }
        Ok(())
    }

    /// Row `i`, whose six columns or more are `row`, checked as [`rows`] says.
    pub(crate) fn row(&self, i: usize, row: &[f64]) -> Result<Row> {
        let at = |msg: String| self.bad(i, &msg);
        let frame = id_from_f64(row[0])
            .filter(|&f| (self.num_frames).is_none_or(|n| f >= 1 && f <= n as u64))
            .ok_or_else(|| {
                at(match self.num_frames {
                    Some(n) => format!("frame {} is not a whole number from 1 to {n}", row[0]),
                    None => format!("frame {} is not a whole number 0 or more", row[0]),
                })
            })?;
        let id = id_from_f64(row[1]).ok_or_else(|| {
            at(format!(
                "track id {} is not a whole number 0 or more",
                row[1]
            ))
        })?;
        let xywh = [row[2], row[3], row[4], row[5]];
        check_box(xywh).map_err(at)?;
        let class = row.get(7).filter(|_| self.reads_class);
        Ok(Row {
            frame,
            id,
            xywh,
            conf: self.finite(i, "confidence", row.get(6))?.unwrap_or(1.0),
            class: self.finite(i, "class", class)?,
        })
    }

    /// `value`, the `name` of row `i`, which is a finite number where there is
    /// one.
    pub(crate) fn finite(&self, i: usize, name: &str, value: Option<&f64>) -> Result<Option<f64>> {
        match value {
            Some(v) if !v.is_finite() => {
                Err(self.bad(i, &format!("{name} {v} is not a finite number")))
            }
            value => Ok(value.copied()),
        }
    }

    fn bad(&self, i: usize, msg: &str) -> Error {
        Error::InvalidInput(format!("{} row {i}: {msg}", self.what))
    }
}

/// Why a track's box `[x, y, w, h]` cannot be matched, if it cannot.
pub(crate) fn check_box(xywh: [f64; 4]) -> std::result::Result<(), String> {
    if let Some(v) = xywh.iter().find(|v| !v.is_finite()) {
        return Err(format!("box value {v} is not a finite number"));
    }
    // Finite values whose far edge or area is not, the area taken from the
    // corners as the IoU kernel takes it: two such boxes make an IoU of
    // inf / inf, NaN, which the assignment refuses. Refused here, as a box
    // that is not finite is; TrackEval raises on the NaN only.
    if !corner_area(xywh).is_finite() {
        let [x, y, w, h] = xywh;
        return Err(format!(
            "box [{x:?}, {y:?}, {w:?}, {h:?}] reaches past the largest float, so its IoU is not a number"
        ));
    }
    Ok(())
}

/// The folders directly under `gt_folder`, hidden ones left out.
pub(crate) fn sequence_folders(gt_folder: &Path) -> Result<Vec<String>> {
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
            names.push(name);
        }
    }
    Ok(names)
}

/// The result files directly under `pred_folder`, one per sequence, each
/// beside the name of its sequence, which is the file's name without `.txt`.
/// Hidden files and those of another kind are left out.
pub(crate) fn result_files(pred_folder: &Path) -> Result<Vec<(String, PathBuf)>> {
    let entries = std::fs::read_dir(pred_folder).map_err(|e| {
        Error::io(
            e,
            format_args!("cannot read prediction folder {}", pred_folder.display()),
        )
    })?;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(sequence) = name.strip_suffix(".txt")
            && !name.starts_with('.')
            && entry.path().is_file()
        {
            files.push((sequence.to_owned(), entry.path()));
        }
    }
    Ok(files)
}

/// The `[Sequence]` section of a `seqinfo.ini`.
pub(crate) struct SeqInfo {
    path: PathBuf,
    entries: Vec<(String, String)>,
}

impl SeqInfo {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let text = read(path, "seqinfo")?;
        let mut in_sequence = false;
        let mut entries = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if let Some(section) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                in_sequence = section.trim() == "Sequence";
                continue;
            }
            if let Some((key, value)) = line.split_once(['=', ':']).filter(|_| in_sequence) {
                entries.push((key.trim().to_owned(), value.trim().to_owned()));
            }
        }
        Ok(SeqInfo {
            path: path.to_owned(),
            entries,
        })
    }

    /// The value of `key`, which is matched in any case.
    pub(crate) fn text(&self, key: &str) -> Option<&str> {
        let found = |(name, _): &&(String, String)| name.eq_ignore_ascii_case(key);
        self.entries
            .iter()
            .find(found)
            .map(|(_, value)| value.as_str())
    }

    /// The value of `key` as a number, `kind` for messages.
    pub(crate) fn number<T: std::str::FromStr>(&self, key: &str, kind: &str) -> Result<Option<T>> {
        let parse = |value: &str| {
            value.parse().map_err(|_| {
                Error::InvalidInput(format!(
                    "{}: {key} {value:?} is not a {kind}",
                    self.path.display()
                ))
            })
        };
        self.text(key).map(parse).transpose()
    }

    /// `seqLength`: how many frames there are.
    pub(crate) fn length(&self) -> Result<usize> {
        self.number("seqLength", "whole number")?.ok_or_else(|| {
            Error::InvalidInput(format!(
                "{}: no seqLength in a [Sequence] section",
                self.path.display()
            ))
        })
    }
}

/// The rows of a MOTChallenge text file, by the rules of [`each_row`].
pub(crate) fn read_rows_file(path: &Path, what: &str) -> Result<Rows> {
    let text = read(path, what)?;
    let mut rows = Rows {
        values: Vec::new(),
        ncols: 0,
    };
    each_row(path, &text, |row| {
        if rows.ncols == 0 {
            rows.ncols = row.len();
            rows.values.reserve(rows_in(&text) * row.len());
        }
        rows.values.extend_from_slice(row);
        Ok(())
    })?;
    Ok(rows)
}

/// About how many rows `text` has: as many as if each were as long as the
/// first.
pub(crate) fn rows_in(text: &str) -> usize {
    text.lines()
        .next()
        .map_or(0, |line| text.len() / (line.len() + 1) + 1)
}

/// Gives `read` each row of `text`, a MOTChallenge file: comma-separated, or
/// whitespace-separated on a line with no comma, one empty field after a
/// trailing comma dropped, blank lines skipped. Every row has as many fields
/// as the first. `path` is for messages.
pub(crate) fn each_row(
    path: &Path,
    text: &str,
    mut read: impl FnMut(&[f64]) -> Result<()>,
) -> Result<()> {
    let mut row = Vec::new();
    let mut ncols = 0;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        row.clear();
        let mut bad = None;
        let mut push = |field: &str| {
            row.push(number(field).unwrap_or_else(|| {
                bad.get_or_insert_with(|| field.to_owned());
                f64::NAN
            }));
        };
        if line.contains(',') {
            let fields = line.strip_suffix(',').unwrap_or(line).split(',');
            fields.map(str::trim).for_each(&mut push);
        } else {
            line.split_whitespace().for_each(&mut push);
        }
        let error = |why: String| {
            let (path, line) = (path.display(), n + 1);
            Err(Error::InvalidInput(format!("{path} line {line}: {why}")))
        };
        if ncols == 0 {
            ncols = row.len();
        } else if row.len() != ncols {
            let fields = row.len();
            return error(format!("{fields} fields, where the first row has {ncols}"));
        }
        if let Some(field) = bad {
            return error(format!("{field:?} is not a number"));
        }
        read(&row)?;
    }
    Ok(())
}

/// `field` as a number: what `str::parse` gives. A plain decimal of up to 15
/// digits is two whole numbers a float holds, whose quotient is rounded once,
/// as the parser rounds it; a benchmark's files hold little else.
fn number(field: &str) -> Option<f64> {
    const TENS: [f64; 16] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    let (negative, digits) = match field.as_bytes() {
        [b'-', digits @ ..] => (true, digits),
        digits => (false, digits),
    };
    let (mut whole, mut count, mut point) = (0u64, 0, None);
    for &byte in digits {
        match byte {
            b'0'..=b'9' if count < 15 => {
                whole = whole * 10 + u64::from(byte - b'0');
                count += 1;
            }
            b'.' if point.is_none() => point = Some(count),
            _ => return field.parse().ok(),
        }
    }
    if count == 0 {
        return field.parse().ok();
    }
    let value = whole as f64 / TENS[count - point.unwrap_or(count)];
    Some(if negative { -value } else { value })
}

/// `path` as text. Bytes that are not UTF-8 are bad content, a `ValueError`
/// as a line that is not numbers is, and as the converters and the JSON
/// loader raise them; only a filesystem failure is an I/O error.
pub(crate) fn read(path: &Path, what: &str) -> Result<String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `number` is a shortcut, so it answers as the parser does: to the bit,
    /// signed zeros and refusals included.
    #[test]
    fn a_number_is_what_the_parser_reads() {
        let mut fields: Vec<String> = [
            "",
            "-",
            "+",
            ".",
            "-.",
            "0",
            "-0",
            "-0.0",
            "00",
            "007",
            "1.",
            ".5",
            "-.5",
            "+1",
            "1.2.3",
            "--1",
            "1-",
            "1e3",
            "1E-3",
            "-1e-400",
            "1e400",
            "nan",
            "NaN",
            "inf",
            "-infinity",
            "0x10",
            "1_000",
            "1,5",
            " 1",
            "٣",
            // 15 digits, which a float holds, then 16 and more, which it may not.
            "999999999999999",
            "0.999999999999999",
            "9999999999999999",
            "0.1234567890123456",
            "9007199254740993",
            "0.000000000000001",
            "0.0000000000000001",
        ]
        .map(String::from)
        .into();
        // Every number of digits before and after the point.
        let digits = "8675309142857163";
        for whole in 0..=digits.len() {
            for sign in ["", "-"] {
                fields.push(format!("{sign}{}.{}", &digits[..whole], &digits[whole..]));
                fields.push(format!(
                    "{sign}{}.{}",
                    &digits[1..whole.max(1)],
                    &digits[whole.max(1)..]
                ));
                fields.push(format!("{sign}{}", &digits[..whole]));
            }
        }
        // And what a file has: two decimals, and a confidence of six.
        fields.extend((0..200_000).map(|i| format!("{}.{:02}", i / 100, i % 100)));
        fields.extend((0..100_000).map(|i| format!("0.{:06}", i * 7)));
        for field in fields {
            let bits = |value: Option<f64>| value.map(f64::to_bits);
            assert_eq!(bits(number(&field)), bits(field.parse().ok()), "{field:?}");
        }
    }
}
