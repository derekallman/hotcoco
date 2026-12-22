//! Category hierarchy for Open Images detection evaluation.
//!
//! Supports five construction methods:
//! - [`Hierarchy::from_parent_map`] — from an explicit child→parent mapping.
//! - [`Hierarchy::from_parents`] — the same, for a category with several parents.
//! - [`Hierarchy::from_categories`] — derives hierarchy from `Category.supercategory` fields.
//! - [`Hierarchy::from_classes`] — reads the parents a class list holds.
//! - [`Hierarchy::from_oid_json`] — parses the Open Images hierarchy JSON format.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::Category;
use crate::data::Classes;
use crate::data::classes::OidTree;

/// Resolve a name to its category id, minting a virtual one on first miss.
///
/// Shared by [`Hierarchy::from_categories`] (over supercategory names),
/// [`Hierarchy::from_classes`] (over parents' names), and
/// [`Hierarchy::from_oid_json`] (over OID labels) — all need "real id if
/// known, else a stable id reused across repeat references, else a fresh one
/// counting down from `u64::MAX - 1`." The caller does its own real-id lookup
/// (its map's key type varies — `&str` vs `String`) and passes the result in,
/// so this function needs no generic over the map's key.
fn resolve_id(
    name: &str,
    real_id: Option<u64>,
    virtual_ids: &mut HashMap<String, u64>,
    next_virtual_id: &mut u64,
) -> u64 {
    if let Some(id) = real_id {
        id
    } else if let Some(&id) = virtual_ids.get(name) {
        id
    } else {
        let id = *next_virtual_id;
        virtual_ids.insert(name.to_string(), id);
        *next_virtual_id = next_virtual_id.wrapping_sub(1);
        id
    }
}

/// A category hierarchy used for Open Images evaluation.
///
/// A category can have several parents, as 45 of the 601 Open Images classes
/// do. The hierarchy supports ancestor lookups (self + every category above it)
/// for GT/DT expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct Hierarchy {
    /// cat_id → list of direct child cat_ids
    children_map: HashMap<u64, Vec<u64>>,
    /// cat_id → its direct parents, for every node: a root's list is empty
    parents_map: HashMap<u64, Vec<u64>>,
    /// cat_id → the first of its parents
    parent_map: HashMap<u64, u64>,
    /// cat_id → [self, parents, grandparents, ...] (self included, nearest first)
    ancestors_map: HashMap<u64, Vec<u64>>,
    /// Virtual node IDs → human-readable name (supercategory string or OID label).
    /// Only populated for nodes that don't exist in the original dataset.
    pub virtual_names: HashMap<u64, String>,
}

impl Hierarchy {
    /// Build a hierarchy from an explicit child→parent mapping.
    ///
    /// [`from_parents`](Self::from_parents) takes a category with several
    /// parents.
    pub fn from_parent_map(parent_map: HashMap<u64, u64>) -> Self {
        Self::from_parents(
            parent_map
                .into_iter()
                .map(|(child, parent)| (child, vec![parent]))
                .collect(),
        )
    }

    /// Build a hierarchy from the direct parents of each category.
    ///
    /// A category with an empty list is a root that
    /// [`all_ids`](Self::all_ids) names, as is one that is only a parent.
    ///
    /// # Examples
    ///
    /// ```
    /// use hotcoco::Hierarchy;
    ///
    /// // A teapot (1) is both kitchenware (2) and tableware (3).
    /// let h = Hierarchy::from_parents([(1, vec![2, 3])].into());
    /// assert_eq!(h.ancestors(1), &[1, 2, 3]);
    /// ```
    pub fn from_parents(mut parents_map: HashMap<u64, Vec<u64>>) -> Self {
        let named: Vec<u64> = parents_map.values().flatten().copied().collect();
        for id in named {
            parents_map.entry(id).or_default();
        }
        let mut all_ids: Vec<u64> = parents_map.keys().copied().collect();
        all_ids.sort_unstable();

        // In id order, so a category's children are too.
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for &child in &all_ids {
            for &parent in &parents_map[&child] {
                let children = children_map.entry(parent).or_default();
                if children.last() != Some(&child) {
                    children.push(child);
                }
            }
        }

        // Precompute ancestors for every node, nearest first.
        let mut ancestors_map: HashMap<u64, Vec<u64>> = HashMap::new();
        // One set for every walk, cleared between them: a `contains` scan of
        // the growing list made a chain of depth d cost d³ over all its nodes,
        // ten seconds at 8,000 deep.
        let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for &id in &all_ids {
            let mut ancestors = vec![id];
            seen.clear();
            seen.insert(id);
            let mut at = 0;
            while let Some(current) = ancestors.get(at) {
                for &parent in &parents_map[current] {
                    // A node is walked once. Two paths can lead to one parent,
                    // and a cyclic map (mutually-referencing `supercategory`
                    // names or a hand-built map) would loop forever.
                    if seen.insert(parent) {
                        ancestors.push(parent);
                    }
                }
                at += 1;
            }
            ancestors_map.insert(id, ancestors);
        }

        let parent_map = parents_map
            .iter()
            .filter_map(|(&child, parents)| Some((child, *parents.first()?)))
            .collect();
        Hierarchy {
            children_map,
            parents_map,
            parent_map,
            ancestors_map,
            virtual_names: HashMap::new(),
        }
    }

    /// The same hierarchy with each category's id as `id_of` gives it.
    pub(super) fn renumbered(&self, id_of: impl Fn(u64) -> u64) -> Self {
        let parents = self.parents_map.iter().map(|(&child, parents)| {
            let parents = parents.iter().map(|&parent| id_of(parent)).collect();
            (id_of(child), parents)
        });
        let mut renumbered = Self::from_parents(parents.collect());
        let names = self.virtual_names.iter();
        renumbered.virtual_names = names.map(|(&id, name)| (id_of(id), name.clone())).collect();
        renumbered
    }

    /// Derive a hierarchy from `Category.supercategory` fields.
    ///
    /// For each category with a `supercategory` value, looks for a matching category
    /// by name. If no matching category exists, creates a virtual node (using IDs
    /// counting down from `u64::MAX - 1`) to represent the supercategory.
    pub fn from_categories(categories: &[Category]) -> Self {
        let name_to_id = crate::types::cat_name_to_id(categories);

        let mut parent_map: HashMap<u64, u64> = HashMap::new();
        let mut virtual_id = u64::MAX - 1;
        let mut virtual_names: HashMap<String, u64> = HashMap::new();

        for cat in categories {
            if let Some(ref supercat) = cat.supercategory {
                if supercat == &cat.name || supercat.is_empty() {
                    // Skip self-referencing supercategories, and the empty
                    // name some exporters write for "none".
                    continue;
                }
                let real_id = name_to_id.get(supercat.as_str()).copied();
                let parent_id = resolve_id(supercat, real_id, &mut virtual_names, &mut virtual_id);
                parent_map.insert(cat.id, parent_id);
            }
        }

        let mut h = Self::from_parent_map(parent_map);
        // Invert virtual_names (name → id) back to (id → name) for expand.rs.
        h.virtual_names = virtual_names.into_iter().map(|(k, v)| (v, k)).collect();
        h
    }

    /// The hierarchy a class list holds: each class's supercategory and the
    /// parents added with [`Classes::with_parents`].
    ///
    /// A parent that is the name of a class is that class, the last of
    /// several that share the name. Any other gets a virtual node, and so do
    /// the parents of its own. For a list without added parents, this is
    /// [`from_categories`](Self::from_categories) of its records.
    pub fn from_classes(classes: &Classes) -> Self {
        let name_to_id: HashMap<&str, u64> = classes.iter().map(|c| (c.name(), c.id())).collect();
        let mut virtual_id = u64::MAX - 1;
        let mut virtual_names: HashMap<String, u64> = HashMap::new();
        // The virtual nodes in the order they were made, whose parents go by
        // name.
        let mut groups: Vec<(&str, u64)> = Vec::new();
        let mut parents: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut id_of = |name| {
            let made = virtual_names.len();
            let real_id = name_to_id.get(name).copied();
            let id = resolve_id(name, real_id, &mut virtual_names, &mut virtual_id);
            (id, virtual_names.len() > made)
        };
        for class in classes {
            for name in classes.parents_of(class) {
                let (id, new) = id_of(name);
                if new {
                    groups.push((name, id));
                }
                parents.entry(class.id()).or_default().push(id);
            }
        }
        let mut at = 0;
        while let Some(&(group, group_id)) = groups.get(at) {
            for name in classes.parents_of_name(group) {
                let (id, new) = id_of(name);
                if new {
                    groups.push((name, id));
                }
                parents.entry(group_id).or_default().push(id);
            }
            at += 1;
        }

        let mut h = Self::from_parents(parents);
        h.virtual_names = virtual_names.into_iter().map(|(k, v)| (v, k)).collect();
        h
    }

    /// Parse an Open Images hierarchy JSON string.
    ///
    /// The JSON has a nested structure with `LabelName` and `Subcategory` fields.
    /// `label_to_id` maps OID label strings such as "/m/0jbk" to category IDs.
    /// Labels not found in `label_to_id` get virtual nodes.
    ///
    /// A label listed under several parents has all of them, as in the TF
    /// Object Detection API's `OIDHierarchicalLabelsExpansion`. As there, the
    /// outermost node is not a class: Open Images files put every class under
    /// one, "Entity", to hold them together. It is an ancestor only when
    /// `label_to_id` names it.
    ///
    /// # Errors
    ///
    /// [`Error::Json`](crate::error::Error::Json) if `json` is not the OID
    /// hierarchy shape.
    pub fn from_oid_json(
        json: &str,
        label_to_id: &HashMap<String, u64>,
    ) -> crate::error::Result<Self> {
        let tree = OidTree::read(json)?;
        let mut virtual_id = u64::MAX - 1;
        let mut virtual_labels: HashMap<String, u64> = HashMap::new();
        let mut parents: HashMap<u64, Vec<u64>> = HashMap::new();
        for (child, parent) in &tree.edges {
            let mut id_of = |label: &str| {
                let real_id = label_to_id.get(label).copied();
                resolve_id(label, real_id, &mut virtual_labels, &mut virtual_id)
            };
            let above = parents.entry(id_of(child)).or_default();
            if *parent == tree.root && !label_to_id.contains_key(parent) {
                continue;
            }
            let parent = id_of(parent);
            if !above.contains(&parent) {
                above.push(parent);
            }
        }

        let mut h = Self::from_parents(parents);
        h.virtual_names = virtual_labels.into_iter().map(|(k, v)| (v, k)).collect();
        Ok(h)
    }

    /// Returns ancestors of `cat_id`: `[self, parent, grandparent, ...]`,
    /// nearest first and each once, over all the parents of each.
    ///
    /// Returns a single-element slice `[cat_id]` if `cat_id` has no parent,
    /// or an empty slice if `cat_id` is entirely unknown to the hierarchy.
    pub fn ancestors(&self, cat_id: u64) -> &[u64] {
        self.ancestors_map
            .get(&cat_id)
            .map_or(&[], std::vec::Vec::as_slice)
    }

    /// Returns direct children of `cat_id`, or an empty slice if none.
    pub fn children(&self, cat_id: u64) -> &[u64] {
        self.children_map
            .get(&cat_id)
            .map_or(&[], std::vec::Vec::as_slice)
    }

    /// The child → parent edges, with the first parent of a category that
    /// has several: [`parents`](Self::parents) has them all.
    pub fn parent_map(&self) -> &HashMap<u64, u64> {
        &self.parent_map
    }

    /// Returns the direct parents of `cat_id`, or an empty slice if it is a
    /// root or unknown.
    pub fn parents(&self, cat_id: u64) -> &[u64] {
        self.parents_map
            .get(&cat_id)
            .map_or(&[], std::vec::Vec::as_slice)
    }

    /// Returns the parent of `cat_id`, the first of several, or `None` if it
    /// is a root.
    pub fn parent(&self, cat_id: u64) -> Option<u64> {
        self.parent_map.get(&cat_id).copied()
    }

    /// Returns the human-readable name for a virtual node, if known.
    pub fn name_of(&self, id: u64) -> Option<&str> {
        self.virtual_names.get(&id).map(std::string::String::as_str)
    }

    /// Returns all node IDs known to this hierarchy (sorted).
    pub fn all_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.ancestors_map.keys().copied().collect();
        ids.sort_unstable();
        ids
    }
}

/// A [`Hierarchy`] as a saved state holds it.
#[derive(Serialize, Deserialize)]
pub(super) struct HierarchyState {
    parents: BTreeMap<u64, Vec<u64>>,
    names: BTreeMap<u64, String>,
}

impl From<&Hierarchy> for HierarchyState {
    fn from(h: &Hierarchy) -> Self {
        HierarchyState {
            parents: h.parents_map.clone().into_iter().collect(),
            names: h.virtual_names.clone().into_iter().collect(),
        }
    }
}

impl From<HierarchyState> for Hierarchy {
    fn from(state: HierarchyState) -> Self {
        let mut h = Hierarchy::from_parents(state.parents.into_iter().collect());
        h.virtual_names = state.names.into_iter().collect();
        h
    }
}
