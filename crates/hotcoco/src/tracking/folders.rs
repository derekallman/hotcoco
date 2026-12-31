//! A benchmark laid out as TrackEval expects it: the sequences, their
//! `seqinfo.ini` frame counts, and the MOTChallenge / MOTS text files of each side.
//!
//! Low-level parsing lives in [`crate::io`] so `TrackingEval::update_folders`
//! and `hotcoco::io::load_mot*` share one parser with zero drift.

use std::path::{Path, PathBuf};

use crate::data::Masks;
use crate::error::Result;
use crate::io;

/// The files of one sequence.
pub(super) struct SequenceFiles {
    pub(super) name: String,
    pub(super) gt: PathBuf,
    pub(super) seqinfo: PathBuf,
    pub(super) pred: PathBuf,
}

/// The rows of a MOTChallenge text file.
pub(super) use crate::io::read_mot_rows_file as read_rows_file;

/// Parsed rows of a space-delimited 6-column MOTS file.
pub(super) struct MotsParsed {
    /// 0-based frame index (`0..num_frames`) per row.
    pub(super) frame_ids: Vec<usize>,
    pub(super) track_ids: Vec<u64>,
    pub(super) classes: Vec<i64>,
    pub(super) crowd: Vec<bool>,
    pub(super) masks: Masks,
}

/// The sequences to evaluate, in name order: those `seqmap` names, or every
/// folder of `gt_folder` whose name does not start with a dot.
pub(super) fn sequences(
    gt_folder: &Path,
    pred_folder: &Path,
    seqmap: Option<&Path>,
) -> Result<Vec<SequenceFiles>> {
    let names = io::sequence_names(gt_folder, seqmap)?;
    Ok(names
        .into_iter()
        .map(|name| {
            let dir = gt_folder.join(&name);
            SequenceFiles {
                gt: dir.join("gt").join("gt.txt"),
                seqinfo: dir.join("seqinfo.ini"),
                pred: pred_folder.join(format!("{name}.txt")),
                name,
            }
        })
        .collect())
}

/// The `seqLength` of a `seqinfo.ini`'s `[Sequence]` section.
pub(super) fn seq_length(path: &Path) -> Result<usize> {
    io::read_seq_length(path)
}

/// Reads a space-delimited 6-column MOTS file (`frame id class_id h w rle`)
/// and validates every compressed RLE string upfront via [`Masks::from_rle_strings`].
pub(super) fn read_mots_file(
    path: &Path,
    seq: &str,
    what: &str,
    num_frames: usize,
    allow_ignore: bool,
) -> Result<MotsParsed> {
    let parsed = io::parse_mots_file(path, seq, what, Some(num_frames), allow_ignore)?;
    let frame_ids = parsed
        .frame_ids
        .into_iter()
        .map(|f| f as usize - 1)
        .collect();
    let classes = parsed
        .class_ids
        .into_iter()
        .map(|c| i64::try_from(c).expect("io::parse_mots_file validated class_id <= i64::MAX"))
        .collect();
    Ok(MotsParsed {
        frame_ids,
        track_ids: parsed.track_ids,
        classes,
        crowd: parsed.crowd,
        masks: parsed.masks,
    })
}
