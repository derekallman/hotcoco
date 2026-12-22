//! A benchmark laid out as TrackEval expects it: which sequences there are,
//! and where the files of each one are.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::motchallenge::{read, sequence_folders};

/// The files of one sequence.
pub(super) struct SequenceFiles {
    pub(super) name: String,
    pub(super) gt: PathBuf,
    pub(super) seqinfo: PathBuf,
    pub(super) pred: PathBuf,
}

/// The sequences to evaluate, in name order: those `seqmap` names, or every
/// folder of `gt_folder` whose name does not start with a dot.
pub(super) fn sequences(
    gt_folder: &Path,
    pred_folder: &Path,
    seqmap: Option<&Path>,
) -> Result<Vec<SequenceFiles>> {
    let mut names = match seqmap {
        Some(path) => read_seqmap(path)?,
        None => sequence_folders(gt_folder)?,
    };
    names.sort();
    if let Some([name, _]) = names.windows(2).find(|w| w[0] == w[1]) {
        return Err(Error::InvalidInput(format!(
            "sequence {name} is named twice in the seqmap"
        )));
    }
    if names.is_empty() {
        return Err(Error::InvalidInput(match seqmap {
            Some(path) => format!("seqmap {} names no sequence", path.display()),
            None => format!("no sequence folders in {}", gt_folder.display()),
        }));
    }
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

/// A TrackEval seqmap: a header line, then a sequence name first on each
/// line; lines with no name are skipped.
fn read_seqmap(path: &Path) -> Result<Vec<String>> {
    let text = read(path, "seqmap")?;
    Ok(text
        .lines()
        .skip(1)
        .filter_map(|line| {
            let name = line.split(',').next().unwrap_or("").trim();
            (!name.is_empty()).then(|| name.to_owned())
        })
        .collect())
}
