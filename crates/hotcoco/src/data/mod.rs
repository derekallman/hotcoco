//! The native data model: what an evaluator reads.
//!
//! [`types`](crate::types) is the COCO file format, one record per object.
//! This module is the model the native API is built on: the objects of a dataset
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
//! | [`dataset::Dataset`] | Images, classes, and annotations: a ground truth. |
//! | [`sequence::Sequence`] | A sequence of frames and its annotations. |
//! | [`index::GroupIndex`] | Generic CSR grouping index over integer keys. |
//! | [`store::ColumnStore`] | Open column store: unit and child tables. |
//!
//! Preview: [Stability and versions](https://derekallman.github.io/hotcoco/getting-started/stability/)
//! says what might change, and when.

pub mod classes;
pub mod dataset;
pub mod index;
pub mod masks;
pub mod objects;
pub mod sequence;
pub mod store;

pub use classes::{Class, ClassFilter, Classes};
pub use dataset::{Dataset, Image, ImageKeys};
pub use index::{GroupIndex, GroupKey};
pub use masks::Masks;
pub use objects::{Annotations, Column, ObjectColumns, ObjectFilter, Predictions, RecordKeys};
pub use sequence::Sequence;
pub use store::{ChildTable, ColumnData, ColumnEntry, ColumnStore, ColumnTable, cols};
