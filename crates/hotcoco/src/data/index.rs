//! Generic CSR grouping index over integer keys.
//!
//! [`GroupIndex`] groups row indices `0..n` by `u64`, `[u64; 2]`, or
//! `[u64; 3]` keys in compressed sparse row (CSR) layout, preserving both
//! first-seen key order and within-group row order without per-group heap
//! allocations.

use std::hash::Hash;

use rustc_hash::{FxBuildHasher, FxHashMap};

/// A fixed-arity integer key supported by [`GroupIndex`].
pub trait GroupKey: Copy + Eq + Hash + Ord {
    /// Number of `u64` components in the key.
    const ARITY: usize;
}

impl GroupKey for u64 {
    const ARITY: usize = 1;
}

impl GroupKey for [u64; 2] {
    const ARITY: usize = 2;
}

impl GroupKey for [u64; 3] {
    const ARITY: usize = 3;
}

/// Compressed sparse row (CSR) grouping index from keys `K` to row indices.
///
/// Keys keep their first-seen order and each group's rows keep their original
/// order `0..n_rows`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupIndex<K: GroupKey> {
    keys: Vec<K>,
    offsets: Vec<usize>,
    rows: Vec<usize>,
    lookup: FxHashMap<K, usize>,
}

impl<K: GroupKey> Default for GroupIndex<K> {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            offsets: vec![0],
            rows: Vec::new(),
            lookup: FxHashMap::default(),
        }
    }
}

impl<K: GroupKey> GroupIndex<K> {
    /// Builds an index over `0..n_rows`, keying row `r` by `key_at(r)`.
    pub fn build(n_rows: usize, key_at: impl Fn(usize) -> K) -> Self {
        Self::build_filtered(n_rows, |r| Some(key_at(r)))
    }

    /// Builds an index over `0..n_rows`, skipping rows where `key_at(r)` is `None`.
    pub fn build_filtered(n_rows: usize, key_at: impl Fn(usize) -> Option<K>) -> Self {
        if n_rows == 0 {
            return Self::default();
        }
        let mut keys = Vec::new();
        let mut counts = Vec::new();
        let mut lookup = FxHashMap::with_hasher(FxBuildHasher);
        let mut row_slots = vec![usize::MAX; n_rows];
        let mut indexed = 0usize;

        for (r, slot_out) in row_slots.iter_mut().enumerate() {
            let Some(key) = key_at(r) else {
                continue;
            };
            let slot = *lookup.entry(key).or_insert_with(|| {
                let s = keys.len();
                keys.push(key);
                counts.push(0usize);
                s
            });
            counts[slot] += 1;
            *slot_out = slot;
            indexed += 1;
        }

        let mut offsets = Vec::with_capacity(keys.len() + 1);
        offsets.push(0);
        let mut sum = 0usize;
        for c in counts {
            sum += c;
            offsets.push(sum);
        }

        let mut cursor = offsets.clone();
        let mut rows = vec![0usize; indexed];
        for (r, &slot) in row_slots.iter().enumerate() {
            if slot != usize::MAX {
                let pos = cursor[slot];
                rows[pos] = r;
                cursor[slot] = pos + 1;
            }
        }

        Self {
            keys,
            offsets,
            rows,
            lookup,
        }
    }

    /// Returns the row indices for `key` in original row order, or `&[]` when absent.
    pub fn get(&self, key: K) -> &[usize] {
        match self.lookup.get(&key) {
            Some(&slot) => &self.rows[self.offsets[slot]..self.offsets[slot + 1]],
            None => &[],
        }
    }

    /// Returns the distinct keys in first-seen order.
    pub fn keys(&self) -> &[K] {
        &self.keys
    }

    /// Iterates `(key, rows)` pairs in first-seen key order.
    pub fn iter(&self) -> impl Iterator<Item = (K, &[usize])> + '_ {
        self.keys
            .iter()
            .enumerate()
            .map(|(slot, &key)| (key, &self.rows[self.offsets[slot]..self.offsets[slot + 1]]))
    }

    /// Number of distinct keys in the index.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether the index has no keys.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Total number of indexed rows.
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_index_has_valid_csr_invariants() {
        let idx: GroupIndex<u64> = GroupIndex::build(0, |_| 1);
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.num_rows(), 0);
        assert_eq!(idx.keys(), &[] as &[u64]);
        assert_eq!(idx.get(1), &[] as &[usize]);
        assert_eq!(idx.iter().count(), 0);
    }

    #[test]
    fn preserves_first_seen_keys_and_row_order() {
        let keys = [10u64, 5, 10, 7, 5, 10];
        let idx = GroupIndex::build(keys.len(), |r| keys[r]);
        assert!(!idx.is_empty());
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.num_rows(), 6);
        assert_eq!(idx.keys(), &[10, 5, 7]);
        assert_eq!(idx.get(10), &[0, 2, 5]);
        assert_eq!(idx.get(5), &[1, 4]);
        assert_eq!(idx.get(7), &[3]);
        assert_eq!(idx.get(99), &[] as &[usize]);
        let collected: Vec<(u64, Vec<usize>)> = idx.iter().map(|(k, r)| (k, r.to_vec())).collect();
        assert_eq!(
            collected,
            vec![(10, vec![0, 2, 5]), (5, vec![1, 4]), (7, vec![3])]
        );
    }

    #[test]
    fn filtered_skips_none_and_supports_composite_keys() {
        let rows = [Some([1u64, 2]), None, Some([1, 3]), Some([1, 2]), None];
        let idx = GroupIndex::build_filtered(rows.len(), |r| rows[r]);
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.num_rows(), 3);
        assert_eq!(idx.keys(), &[[1, 2], [1, 3]]);
        assert_eq!(idx.get([1, 2]), &[0, 3]);
        assert_eq!(idx.get([1, 3]), &[2]);
        assert_eq!(idx.get([2, 2]), &[] as &[usize]);

        let tri = GroupIndex::build(2, |r| [1u64, 2, r as u64]);
        assert_eq!(tri.get([1, 2, 0]), &[0]);
        assert_eq!(tri.get([1, 2, 1]), &[1]);
    }
}
