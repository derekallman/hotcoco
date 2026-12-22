//! Where the images of an evaluator get their ids: the rule shared by every
//! evaluator that is fed image by image.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Where an evaluator's image ids come from. One evaluator has one source:
/// an id counted here could be the id another update gives, and the later
/// image would replace the earlier.
///
/// The source is the form the caller feeds in, never what the data happened
/// to hold: an item without rows is in the form its neighbors are in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum ImageIds {
    /// No image yet.
    #[default]
    Unset,
    /// The data: a dataset's images, or the ids of items.
    Given,
    /// Counted here, for items that carry none: `1..=count` so far, in the
    /// order the images arrived.
    Counted { count: u64 },
}

impl ImageIds {
    /// That an update whose images carry ids can follow the earlier ones.
    pub(crate) fn check_given(self) -> Result<()> {
        match self {
            ImageIds::Counted { .. } => Err(mixed("image ids", "none")),
            ImageIds::Unset | ImageIds::Given => Ok(()),
        }
    }

    /// How many images were counted before an update whose images carry no
    /// ids: they are numbered from the next.
    pub(crate) fn check_counted(self) -> Result<u64> {
        match self {
            ImageIds::Given => Err(mixed("none", "image ids")),
            ImageIds::Unset => Ok(0),
            ImageIds::Counted { count } => Ok(count),
        }
    }

    /// The source of two evaluators' images together, and what to add to the
    /// ids of `other`: images counted there are numbered after the ones
    /// counted here, as if its updates had followed.
    pub(crate) fn merged(self, other: ImageIds) -> Result<(ImageIds, u64)> {
        match (self, other) {
            (ours, ImageIds::Unset) => Ok((ours, 0)),
            (ImageIds::Unset, theirs) => Ok((theirs, 0)),
            (ImageIds::Given, ImageIds::Given) => Ok((ImageIds::Given, 0)),
            (ImageIds::Counted { count: ours }, ImageIds::Counted { count: theirs }) => {
                let count = ours + theirs;
                Ok((ImageIds::Counted { count }, ours))
            }
            (ImageIds::Given, ImageIds::Counted { .. })
            | (ImageIds::Counted { .. }, ImageIds::Given) => Err(Error::InvalidState(
                "cannot merge an evaluator whose images carry ids with one that numbered \
                 its images by position: the numbers could be the other's ids. Give every \
                 item image_ids when evaluating across processes."
                    .into(),
            )),
        }
    }
}

/// The error for one evaluator given image ids by some updates and none by
/// others.
fn mixed(this: &str, earlier: &str) -> Error {
    Error::InvalidState(format!(
        "this update gives {this}, and the evaluator's earlier updates gave {earlier}: an \
         image numbered by position could take an id the data gives. Give every update image \
         ids or none, or use one evaluator for each."
    ))
}
