//! A video's ground truth and predictions as the tracking driver reads them:
//! a box, a track, and a frame per row, sequence by sequence.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::dataset::Dataset;
use super::objects::{Annotations, Predictions, TrackColumns};
use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::primitives::sim::ForkSafe;
use crate::table::{SequencePair, SequencePairs, TrackClasses, TrackRow, TrackSide};

impl Dataset {
    /// The sequences of the dataset, each with the predictions on it: what
    /// [`TrackingEval::update_sequences`](crate::tracking::TrackingEval::update_sequences)
    /// evaluates. A sequence is named by its id, as text.
    ///
    /// The predictions name their images by `image_ids`, or by `sequence_ids`
    /// and `frame_ids`. A sequence without predictions stays: everything in it
    /// is missed.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput` when the dataset has no sequences, when a row of
    /// either side has no track or no box, and when a prediction is on an
    /// image, a sequence, or a frame that the dataset does not have.
    pub fn sequence_pairs(&self, predictions: &Predictions) -> Result<SequencePairs> {
        if self.sequences().is_empty() {
            return Err(Error::InvalidInput(
                "the ground truth is no video dataset, and a tracking evaluator goes through \
                 the frames of each sequence: a COCO file needs a videos list, and a video_id \
                 on every image"
                    .into(),
            ));
        }
        self.pairs(predictions, 0..self.sequences().len())
    }

    /// [`sequence_pairs`](Self::sequence_pairs) of the sequence at `position`
    /// alone.
    ///
    /// # Errors
    ///
    /// Those of [`sequence_pairs`](Self::sequence_pairs), and
    /// `Error::InvalidInput` for a prediction on another sequence and for a
    /// position that is out of range.
    pub fn sequence_pair(
        &self,
        position: usize,
        predictions: &Predictions,
    ) -> Result<SequencePairs> {
        if position >= self.sequences().len() {
            return Err(Error::InvalidInput(format!(
                "sequence position {position} is out of range for {} sequences",
                self.sequences().len()
            )));
        }
        self.pairs(predictions, position..position + 1)
    }

    /// The sequences at the positions `wanted`, which are all of them or one.
    fn pairs(
        &self,
        predictions: &Predictions,
        wanted: std::ops::Range<usize>,
    ) -> Result<SequencePairs> {
        // Each image's place: its sequence, and its frame's position there.
        let mut places = vec![(0u32, 0u32); self.len()];
        for sequence in 0..self.sequences().len() {
            for (frame, &image) in self.frames_of(sequence).iter().enumerate() {
                places[image] = (sequence as u32, frame as u32);
            }
        }
        let annotations = self.annotations();
        let truth = annotations.track_columns("the annotations")?;
        let found = predictions.track_columns("the predictions")?;
        // The rows on each sequence, each beside its frame, in their own order.
        let mut on = vec![Vec::new(); wanted.len()];
        for (row, image) in self.image_positions(predictions)?.into_iter().enumerate() {
            let (sequence, frame) = places[image];
            let sequence = sequence as usize;
            if !wanted.contains(&sequence) {
                let id = |at: usize| self.id_names().show(self.sequences()[at].id());
                return Err(Error::InvalidInput(format!(
                    "the predictions are on the sequence {}, and this update is of the \
                     sequence {} alone: give it the predictions on that one, such as \
                     pred.filter(sequence_ids=...)",
                    id(sequence),
                    id(wanted.start)
                )));
            }
            on[sequence - wanted.start].push((row as u32, frame));
        }

        let pair = |sequence: usize, on: &[(u32, u32)]| {
            let images = self.frames_of(sequence);
            let count = images.iter().map(|&image| self.rows_of(image).len()).sum();
            let mut gt = Vec::with_capacity(count);
            for (frame, &image) in images.iter().enumerate() {
                for &row in self.rows_of(image) {
                    let named = |names: &IdNames| match annotations.ids() {
                        Some(ids) => format!("annotation {}", names.show(ids[row as usize])),
                        None => format!("annotation row {row}"),
                    };
                    gt.push(truth.row(row as usize, frame, named)?);
                }
            }
            let mut pred = Vec::with_capacity(on.len());
            for &(row, frame) in on {
                let named = |_: &IdNames| format!("prediction row {row}");
                pred.push(found.row(row as usize, frame as usize, named)?);
            }
            let id = self.sequences()[sequence].id();
            let name = (self.id_names().text(id)).map_or_else(|| id.to_string(), str::to_owned);
            let number = |&image: &usize| self.images()[image].frame_id().unwrap_or_default();
            Ok(SequencePair {
                name: Some(name),
                frames: images.iter().map(number).collect(),
                gt: side(gt, truth.names),
                pred: side(pred, found.names),
            })
        };
        // Gathered before the first error is taken: collected straight into a
        // `Result`, rayon returns whichever fails first.
        let sequences: Vec<Result<SequencePair>> = (on.par_iter().fork_safe().enumerate())
            .map(|(at, on)| pair(wanted.start + at, on))
            .collect();
        Ok(SequencePairs {
            sequences: sequences.into_iter().collect::<Result<_>>()?,
            gt_classes: truth.classes(),
            pred_classes: found.classes(),
        })
    }
}

impl SequencePairs {
    /// One sequence as a loop has it: the ground truth and the predictions of
    /// each frame, in order. Frames count from 0 in messages.
    ///
    /// `name` is the sequence's id. Without one the evaluator numbers it.
    ///
    /// # Errors
    ///
    /// `Error::InvalidInput`, naming the frame, for objects without tracks or
    /// without boxes, and when some frames have labels and others do not.
    pub fn from_frames(
        name: Option<String>,
        frames: &[(&Annotations, &Predictions)],
    ) -> Result<Self> {
        let (gt, gt_classes) = of_frames("gt", frames.iter().map(|(gt, _)| gt.track_columns("")))?;
        let (pred, pred_classes) = of_frames(
            "pred",
            frames.iter().map(|(_, pred)| pred.track_columns("")),
        )?;
        let pair = SequencePair {
            name,
            frames: (0..frames.len() as u64).collect(),
            gt,
            pred,
        };
        Ok(SequencePairs {
            sequences: vec![pair],
            gt_classes,
            pred_classes,
        })
    }
}

/// One side of a sequence from the objects of each of its frames. `what` is
/// the side's name in messages.
fn of_frames<'a>(
    what: &str,
    frames: impl Iterator<Item = Result<TrackColumns<'a>>>,
) -> Result<(TrackSide, TrackClasses)> {
    let mut rows = Vec::new();
    let mut names = IdNames::new();
    let mut classes: Option<(usize, TrackClasses)> = None;
    for (frame, columns) in frames.enumerate() {
        let at = |e: Error| match e {
            Error::InvalidInput(why) => Error::InvalidInput(format!("{what}[{frame}]: {why}")),
            other => other,
        };
        let columns = columns.map_err(at)?;
        if columns.len() == 0 {
            continue;
        }
        let these = columns.classes();
        match classes {
            None => classes = Some((frame, these)),
            Some((_, known)) if known == these => {}
            Some((first, known)) => {
                return Err(Error::InvalidInput(format!(
                    "{what}[{first}] has {} and {what}[{frame}] has {}: give the objects of \
                     every frame labels of one kind, or none",
                    known.describe(),
                    these.describe()
                )));
            }
        }
        names.join(columns.names)?;
        for row in 0..columns.len() {
            let named = |_: &IdNames| format!("row {row}");
            rows.push(columns.row(row, frame, named).map_err(at)?);
        }
    }
    names.check_one_kind(
        &format!("the track ids of {what}"),
        rows.iter().map(|row: &TrackRow| row.id),
    )?;
    let classes = classes.map_or(TrackClasses::None, |(_, classes)| classes);
    Ok((side(rows, &names), classes))
}

/// `rows` as one side of a sequence. Tracks whose ids are text get their
/// numbers in the order of the texts: the numbers [`IdNames`] has for them
/// are in no order that means anything, and the order decides between equal
/// assignments.
fn side(mut rows: Vec<TrackRow>, names: &IdNames) -> TrackSide {
    let is_text = |row: &TrackRow| names.text(row.id).is_some();
    if !rows.first().is_some_and(is_text) {
        return TrackSide {
            rows,
            texts: Vec::new(),
        };
    }
    let mut ids: Vec<u64> = rows.iter().map(|row| row.id).collect();
    ids.sort_unstable();
    ids.dedup();
    names.sort(&mut ids);
    let rank: FxHashMap<u64, u64> = ids.iter().copied().zip(0..).collect();
    for row in &mut rows {
        row.id = rank[&row.id];
    }
    TrackSide {
        rows,
        texts: ids.iter().map(|&id| names.show(id).to_string()).collect(),
    }
}
