//! The ids of an evaluation whose ids are text, as numbers in the order of
//! their texts.
//!
//! The analyses that match again break a tie by id: the image two equal scores
//! are on, the annotation two equal boxes overlap. The number of a text is a
//! hash of it, whose order means nothing, so they are given a [`Ranks`]'s
//! numbers instead, and what they find is given its own ids back.

use std::collections::HashMap;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::coco::{COCO, GtSource};
use crate::id_names::IdNames;

use super::ImageDiagnostics;
use super::dets::DtSource;

/// The ids of one kind. Those not among them are their own rank: every id
/// when none is text, and a class hierarchy's group.
#[derive(Default)]
pub(super) struct Ranking {
    /// In order: rank `r` is `ids[r - 1]`.
    ids: Vec<u64>,
    ranks: FxHashMap<u64, u64>,
}

impl Ranking {
    fn new(names: &IdNames, ids: impl Iterator<Item = u64>) -> Self {
        let mut ids: Vec<u64> = ids.collect();
        if !ids.iter().any(|&id| names.text(id).is_some()) {
            return Self::default();
        }
        names.sort(&mut ids);
        ids.dedup();
        let ranks = ids.iter().copied().zip(1..).collect();
        Ranking { ids, ranks }
    }

    pub(super) fn rank(&self, id: u64) -> u64 {
        self.ranks.get(&id).copied().unwrap_or(id)
    }

    pub(super) fn rank_all(&self, ids: &mut [u64]) {
        for id in ids {
            *id = self.rank(*id);
        }
    }

    /// The id with rank `rank`.
    pub(super) fn id(&self, rank: u64) -> u64 {
        let row = usize::try_from(rank.wrapping_sub(1)).ok();
        row.and_then(|row| self.ids.get(row)).map_or(rank, |&id| id)
    }

    fn key_ids<V>(&self, map: &mut HashMap<u64, V>) {
        if !self.ids.is_empty() {
            *map = map.drain().map(|(rank, v)| (self.id(rank), v)).collect();
        }
    }
}

/// The [`Ranking`] of each kind of id an evaluation has. A detection's id is a
/// row number, and needs none.
#[derive(Default)]
pub(super) struct Ranks {
    pub(super) images: Ranking,
    pub(super) labels: Ranking,
    annotations: Ranking,
}

impl Ranks {
    /// The ranks of the ids of `gt`, and it and `dt` with them for ids: both
    /// as they came when `names` has no text, and copied otherwise.
    pub(super) fn give(names: &IdNames, gt: GtSource, dt: DtSource) -> (Self, GtSource, DtSource) {
        if names.is_empty() {
            return (Self::default(), gt, dt);
        }
        let gt = gt.records();
        let given = &gt.dataset;
        let ranks = Ranks {
            images: Ranking::new(names, given.images.iter().map(|image| image.id)),
            labels: Ranking::new(names, given.categories.iter().map(|category| category.id)),
            annotations: Ranking::new(names, given.annotations.iter().map(|ann| ann.id)),
        };
        let gt = GtSource::Records(ranks.records(gt, &ranks.annotations));
        let dt = DtSource::Records(ranks.records(dt.records(), &Ranking::default()));
        (ranks, gt, dt)
    }

    fn records(&self, coco: Arc<COCO>, annotations: &Ranking) -> Arc<COCO> {
        let mut dataset = match Arc::try_unwrap(coco) {
            Ok(mut coco) => std::mem::take(&mut coco.dataset),
            Err(shared) => shared.dataset.clone(),
        };
        for image in &mut dataset.images {
            image.id = self.images.rank(image.id);
            self.labels.rank_all(&mut image.neg_category_ids);
            self.labels.rank_all(&mut image.not_exhaustive_category_ids);
        }
        for ann in &mut dataset.annotations {
            ann.id = annotations.rank(ann.id);
            ann.image_id = self.images.rank(ann.image_id);
            ann.category_id = self.labels.rank(ann.category_id);
        }
        for category in &mut dataset.categories {
            category.id = self.labels.rank(category.id);
        }
        Arc::new(COCO::from_dataset(dataset))
    }

    /// `found`, with the ids its ranks stand for.
    pub(super) fn restore(&self, found: &mut ImageDiagnostics) {
        self.images.key_ids(&mut found.images);
        let index = &mut found.annotations;
        self.annotations.key_ids(&mut index.gt_status);
        self.annotations.key_ids(&mut index.gt_match);
        for gt_id in index.dt_match.values_mut() {
            *gt_id = self.annotations.id(*gt_id);
        }
        for error in &mut found.label_errors {
            error.image_id = self.images.id(error.image_id);
            error.dt_category_id = self.labels.id(error.dt_category_id);
            error.gt_id = error.gt_id.map(|id| self.annotations.id(id));
            error.gt_category_id = error.gt_category_id.map(|id| self.labels.id(id));
        }
    }
}
