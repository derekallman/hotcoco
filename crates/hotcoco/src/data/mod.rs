//! The native data model: what an evaluator reads.
//!
//! [`types`](crate::types) is the COCO file format, one record per object.
//! This module is the model the 2.0 API is built on: the objects of a dataset
//! or of a model's output held as equal-length columns, with the pieces that
//! cannot be a plain column given a type of their own.
//!
//! | Type | What it holds |
//! |---|---|
//! | [`masks::Masks`] | A batch of masks, checked once when made. |
//! | [`classes::Classes`] | The class list, keyed by label, with each class's parents. |
//! | [`objects::Annotations`] | Labeled objects, as equal-length columns. |
//! | [`objects::Predictions`] | A model's objects: the same columns, plus scores. |
//! | [`dataset::Image`] | One image and its facts. |
//! | [`video::Sequence`] | One video and its facts. Its frames are images. |
//! | [`dataset::Dataset`] | Images, classes, and annotations: a ground truth. |
//!
//! Preview: nothing here is stable until 2.0.

pub mod classes;
pub mod dataset;
pub mod masks;
pub mod objects;
mod tracks;
pub mod video;

pub use crate::id_names::IdNames;
pub use classes::{Class, ClassFilter, Classes};
pub use dataset::{Dataset, FileRecords, Image, ImageKeys};
pub use masks::Masks;
pub use objects::{Annotations, Column, ObjectColumns, ObjectFilter, Predictions, RecordKeys};
pub use video::Sequence;
