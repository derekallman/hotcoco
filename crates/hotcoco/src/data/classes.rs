//! The class list of a dataset, keyed by label, with each class's parents.
//!
//! Classes group in two ways, and a [`ClassFilter`] can select on either:
//!
//! - **A fact classes share**, one level deep: `supercategory` (COCO),
//!   `frequency` (LVIS), `isthing` (panoptic).
//! - **A parent chain**, any depth. A parent is a name. It can be the name of
//!   another class in the list, as in Open Images where "Animal" is itself a
//!   class, or the name of a group that is not a class, such as COCO's
//!   "animal" or a WordNet entry. A name can have more than one parent.
//!
//! A class's `supercategory` is its first parent, unless it is the empty
//! string, which means no parent. Add any other edge with
//! [`Classes::with_parents`].
//!
//! The first hop above a class is the class's own: its `supercategory`, then
//! the edges added for its name. Two classes that share a name therefore keep
//! separate supercategories. Every hop above the first goes by name, so a
//! chain that passes through a name two classes share continues through the
//! supercategories of both.
//!
//! ```
//! use hotcoco::data::classes::{ClassFilter, Classes};
//! use hotcoco::types::Category;
//!
//! let category = |id, name: &str, group: &str| Category {
//!     id,
//!     name: name.to_string(),
//!     supercategory: Some(group.to_string()),
//!     ..Category::default()
//! };
//! let classes = Classes::from_categories(vec![
//!     category(17, "cat", "animal"),
//!     category(18, "dog", "animal"),
//!     category(3, "car", "vehicle"),
//! ])?;
//!
//! let animals = classes.filter(&ClassFilter::new().ancestors(["animal"]));
//! assert_eq!(animals.ids(), [17, 18]);
//! # Ok::<(), hotcoco::Error>(())
//! ```

use std::collections::{BTreeMap, HashMap, VecDeque};

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::id_names::IdNames;
use crate::types::{Category, Extra};

/// The extra key a class's WordNet entry is read from and written to.
const SYNSET_KEY: &str = "synset";

/// One class: its label, its name, and the facts its dataset records about it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Class {
    record: Category,
}

impl Class {
    /// The label annotations and predictions carry. COCO calls it the
    /// category id. For a label that is text, this is the number
    /// [`Classes::id_names`] has the text of.
    pub fn id(&self) -> u64 {
        self.record.id
    }

    /// The display name. Never empty: a class loaded without a name has the
    /// placeholder `cat_{id}`, or its label when that is text.
    pub fn name(&self) -> &str {
        &self.record.name
    }

    /// The COCO supercategory, such as "animal", as the category record
    /// holds it. It is also the class's first parent in the hierarchy, unless
    /// it is the empty string, which is no parent.
    pub fn supercategory(&self) -> Option<&str> {
        self.record.supercategory.as_deref()
    }

    /// The supercategory as a parent: `None` when it is missing or empty.
    fn group(&self) -> Option<&str> {
        self.supercategory().filter(|group| !group.is_empty())
    }

    /// The LVIS frequency bucket: "r" (rare), "c" (common), or "f" (frequent).
    pub fn frequency(&self) -> Option<&str> {
        self.record.frequency.as_deref()
    }

    /// Panoptic: `true` for a countable thing, `false` for stuff, `None` when
    /// the dataset does not say.
    pub fn isthing(&self) -> Option<bool> {
        self.record.isthing
    }

    /// The keypoint names, for a keypoint class.
    pub fn keypoints(&self) -> Option<&[String]> {
        self.record.keypoints.as_deref()
    }

    /// The keypoint pairs that form the skeleton, for a keypoint class.
    pub fn skeleton(&self) -> Option<&[[u32; 2]]> {
        self.record.skeleton.as_deref()
    }

    /// The WordNet entry, such as "dog.n.01". Read from the `synset` key of
    /// the category record when that key holds a string, or set with
    /// [`Classes::with_synsets`].
    pub fn synset(&self) -> Option<&str> {
        self.record
            .extra
            .get(SYNSET_KEY)
            .and_then(serde_json::Value::as_str)
    }

    /// The keys of the category record that are not in the COCO schema.
    pub fn extra(&self) -> &Extra {
        &self.record.extra
    }
}

impl PartialEq for Class {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (&self.record, &other.record);
        a.id == b.id
            && a.name == b.name
            && a.supercategory == b.supercategory
            && a.skeleton == b.skeleton
            && a.keypoints == b.keypoints
            && a.frequency == b.frequency
            && a.isthing == b.isthing
            && a.extra == b.extra
    }
}

/// The class list of a dataset: one entry per class in file order, keyed by
/// label, plus the hierarchy the classes sit in.
///
/// The hierarchy is a set of edges from a name to its parents' names. Every
/// method that returns a new list ([`filter`](Self::filter),
/// [`with_parents`](Self::with_parents), [`with_synsets`](Self::with_synsets))
/// keeps every edge, so a class that was filtered out still counts as an
/// ancestor of the classes that remain.
///
/// Two classes may share a name. Each keeps its own supercategory as its
/// first parent, and a chain that passes through the shared name continues
/// through the supercategories of both.
///
/// A deserialized list is built the way [`from_categories`](Self::from_categories)
/// builds one, so it has the same placeholder names and the same edges.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(try_from = "ClassesRepr", into = "ClassesRepr")]
pub struct Classes {
    /// The texts of the labels that are text, and maybe of other ids: a
    /// dataset's class list shares the dataset's.
    names: IdNames,
    classes: Vec<Class>,
    /// Label to position in `classes`.
    index: FxHashMap<u64, usize>,
    /// Name to the supercategories of every class of that name the list
    /// started with, in file order. Read for the hops above a class's first;
    /// the first hop reads the class's own record. Filtering never removes an
    /// entry.
    supercategories: Edges,
    /// Name to the parents added with `with_parents`, in the order they were
    /// added. Filtering never removes an entry.
    parents: Edges,
}

/// The same classes in the same order, with the same edges.
impl PartialEq for Classes {
    fn eq(&self, other: &Self) -> bool {
        self.classes == other.classes
            && self.supercategories == other.supercategories
            && self.parents == other.parents
    }
}

/// A relabeling: a label to its new label, or to `None` when it is dropped.
/// A label it does not hold stays.
pub(super) type LabelMap = FxHashMap<u64, Option<u64>>;

/// Name to the names of its direct parents.
type Edges = FxHashMap<String, Vec<String>>;

/// What is written for a [`Classes`]: the index is rebuilt on read.
#[derive(Serialize, Deserialize)]
struct ClassesRepr {
    /// The texts of the labels that are text: the records hold numbers.
    #[serde(default, skip_serializing_if = "IdNames::is_empty")]
    names: IdNames,
    classes: Vec<Class>,
    /// The edges added with `with_parents`.
    parents: BTreeMap<String, Vec<String>>,
    /// The supercategory edges by name, which include those of classes a
    /// filter removed. The edges of `classes` are read from the records, so a
    /// payload may leave this out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    supercategories: BTreeMap<String, Vec<String>>,
}

impl From<Classes> for ClassesRepr {
    fn from(classes: Classes) -> Self {
        Self {
            names: classes.names.only(classes.classes.iter().map(Class::id)),
            classes: classes.classes,
            parents: classes.parents.into_iter().collect(),
            supercategories: classes.supercategories.into_iter().collect(),
        }
    }
}

impl TryFrom<ClassesRepr> for Classes {
    type Error = Error;

    fn try_from(repr: ClassesRepr) -> Result<Self> {
        let records = repr.classes.into_iter().map(|class| class.record);
        Self::build(
            records.collect(),
            repr.names,
            edges_from(repr.supercategories),
            edges_from(repr.parents),
        )
    }
}

/// The edges of a payload, each added as `with_parents` adds one, so an edge
/// it would ignore is ignored here too.
fn edges_from(written: BTreeMap<String, Vec<String>>) -> Edges {
    let mut edges = Edges::default();
    for (child, parents) in &written {
        for parent in parents {
            add_edge(&mut edges, child, parent);
        }
    }
    edges
}

/// Label to position, refusing a label that appears twice.
fn index_by_id(classes: &[Class], names: &IdNames) -> Result<FxHashMap<u64, usize>> {
    let mut index = FxHashMap::with_capacity_and_hasher(classes.len(), rustc_hash::FxBuildHasher);
    for (at, class) in classes.iter().enumerate() {
        if index.insert(class.id(), at).is_some() {
            return Err(Error::InvalidInput(format!(
                "category id {} appears more than once; each class needs its own id",
                names.show(class.id())
            )));
        }
    }
    Ok(index)
}

/// Record that `parent` is a direct parent of `child`. A self-edge, a
/// repeated edge, and an edge with an empty name on either end change nothing.
fn add_edge(parents: &mut Edges, child: &str, parent: &str) {
    if child == parent || child.is_empty() || parent.is_empty() {
        return;
    }
    match parents.get_mut(child) {
        Some(list) => {
            if !list.iter().any(|p| p == parent) {
                list.push(parent.to_string());
            }
        }
        None => {
            parents.insert(child.to_string(), vec![parent.to_string()]);
        }
    }
}

/// A node of an Open Images hierarchy file.
#[derive(Deserialize)]
struct OidNode {
    #[serde(rename = "LabelName")]
    label: String,
    #[serde(rename = "Subcategory", default)]
    children: Vec<OidNode>,
}

/// An Open Images hierarchy file: the label of its outermost node, and a
/// `(child, parent)` pair of labels for every other node, in file order.
///
/// The outermost node only holds the classes together: "Entity", in the files
/// Open Images ships, which the class list lacks. What reads the edges leaves
/// out those to it unless it is a class.
pub(crate) struct OidTree {
    pub(crate) root: String,
    pub(crate) edges: Vec<(String, String)>,
}

impl OidTree {
    /// # Errors
    ///
    /// [`Error::Json`] if `json` is not nested `LabelName` and `Subcategory`
    /// fields.
    pub(crate) fn read(json: &str) -> Result<Self> {
        fn walk(node: OidNode, edges: &mut Vec<(String, String)>) {
            for child in node.children {
                edges.push((child.label.clone(), node.label.clone()));
                walk(child, edges);
            }
        }
        let root: OidNode = serde_json::from_str(json)?;
        let mut tree = OidTree {
            root: root.label.clone(),
            edges: Vec::new(),
        };
        walk(root, &mut tree.edges);
        Ok(tree)
    }
}

impl Classes {
    /// An empty class list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the class list from category records, keeping their order.
    ///
    /// A category with an empty name gets the placeholder `cat_{id}`. Each
    /// category's `supercategory` becomes its parent in the hierarchy; an
    /// empty `supercategory` is no parent.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`], naming the id, when two categories share one.
    pub fn from_categories(categories: Vec<Category>) -> Result<Self> {
        Self::from_named_categories(categories, IdNames::default())
    }

    /// [`from_categories`](Self::from_categories) of categories whose ids can
    /// be text: `names` has their texts. A category with an empty name and a
    /// text id is named by its id.
    ///
    /// # Errors
    ///
    /// Those of [`from_categories`](Self::from_categories), and
    /// [`Error::InvalidInput`] when some ids are numbers and others text.
    pub fn from_named_categories(categories: Vec<Category>, names: IdNames) -> Result<Self> {
        Self::build(categories, names, Edges::default(), Edges::default())
    }

    /// The one construction path: `from_categories` and deserialization both
    /// end here. `supercategories` and `parents` are the edges a payload
    /// carried, which come before the edges read from `categories`.
    fn build(
        categories: Vec<Category>,
        names: IdNames,
        mut supercategories: Edges,
        parents: Edges,
    ) -> Result<Self> {
        let classes: Vec<Class> = categories
            .into_iter()
            .map(|mut record| {
                if record.name.is_empty() {
                    record.name = names.placeholder(record.id);
                }
                Class { record }
            })
            .collect();
        let index = index_by_id(&classes, &names)?;
        names.check_one_kind("the category ids", classes.iter().map(Class::id))?;
        for class in &classes {
            if let Some(group) = class.group() {
                add_edge(&mut supercategories, class.name(), group);
            }
        }
        Ok(Self {
            names,
            classes,
            index,
            supercategories,
            parents,
        })
    }

    /// The texts of the labels that were written as text.
    pub fn id_names(&self) -> &IdNames {
        &self.names
    }

    /// The category records, in order, with their unknown keys kept. A WordNet
    /// entry set with [`with_synsets`](Self::with_synsets) is under the
    /// `synset` key. Edges added with [`with_parents`](Self::with_parents) are
    /// not part of a category record and are left out.
    pub fn to_categories(&self) -> Vec<Category> {
        self.classes.iter().map(|c| c.record.clone()).collect()
    }

    /// The number of classes.
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    /// Whether the list has no classes.
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The class with label `id`.
    pub fn get(&self, id: u64) -> Option<&Class> {
        self.index.get(&id).map(|&at| &self.classes[at])
    }

    /// Whether a class has label `id`.
    pub fn contains(&self, id: u64) -> bool {
        self.index.contains_key(&id)
    }

    /// The classes, in file order.
    pub fn iter(&self) -> std::slice::Iter<'_, Class> {
        self.classes.iter()
    }

    /// The labels, in file order.
    pub fn ids(&self) -> Vec<u64> {
        self.classes.iter().map(Class::id).collect()
    }

    /// The place of class `id` in file order, counting from zero, or `None`
    /// when no class has that label.
    pub fn position(&self, id: u64) -> Option<usize> {
        self.index.get(&id).copied()
    }

    /// The label of every class named exactly `name`, in file order. More
    /// than one when classes share the name, and empty when none has it.
    pub fn ids_named(&self, name: &str) -> Vec<u64> {
        let named = self.classes.iter().filter(|class| class.name() == name);
        named.map(Class::id).collect()
    }

    /// The class with label `id`, or the error that names it.
    fn class(&self, id: u64) -> Result<&Class> {
        self.get(id)
            .ok_or_else(|| Error::UnknownCategoryIds(vec![id]))
    }

    /// The direct parents of `class`: its own supercategory, then the edges
    /// added under its name. The supercategory of another class of the same
    /// name is not one of them.
    pub(crate) fn parents_of<'a>(&'a self, class: &'a Class) -> Vec<&'a str> {
        let mut out: Vec<&str> = Vec::new();
        let added = self.parents.get(class.name()).into_iter().flatten();
        for parent in class.group().into_iter().chain(added.map(String::as_str)) {
            if parent != class.name() && !out.contains(&parent) {
                out.push(parent);
            }
        }
        out
    }

    /// The direct parents of the name `name`: the supercategory of every
    /// class the list started with under that name, then the added edges.
    pub(crate) fn parents_of_name<'a>(&'a self, name: &str) -> impl Iterator<Item = &'a str> {
        let recorded = self.supercategories.get(name).into_iter().flatten();
        let added = self.parents.get(name).into_iter().flatten();
        recorded.chain(added).map(String::as_str)
    }

    /// Every name above `class`, nearest first, each once. The first hop is
    /// the class's own; the rest go by name. A name is visited once, so a
    /// cycle ends.
    fn ancestors_of<'a>(&'a self, class: &'a Class) -> Vec<&'a str> {
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        seen.insert(class.name());
        let mut queue: VecDeque<&str> = VecDeque::new();
        for parent in self.parents_of(class) {
            if seen.insert(parent) {
                queue.push_back(parent);
            }
        }
        let mut out = Vec::new();
        while let Some(name) = queue.pop_front() {
            out.push(name);
            for parent in self.parents_of_name(name) {
                if seen.insert(parent) {
                    queue.push_back(parent);
                }
            }
        }
        out
    }

    /// The direct parents of class `id`, by name: its own supercategory
    /// first, then the edges added for its name with
    /// [`with_parents`](Self::with_parents), each name once. An empty
    /// supercategory is not a parent, and neither is the supercategory of
    /// another class that shares the name.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`] when no class has label `id`.
    pub fn parents(&self, id: u64) -> Result<Vec<&str>> {
        Ok(self.parents_of(self.class(id)?))
    }

    /// Every name above class `id` in the hierarchy, nearest first, each
    /// once. The class's own name is not included, even when a cycle leads
    /// back to it. A chain that passes through a name two classes share
    /// continues through the supercategories of both.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`] when no class has label `id`.
    pub fn ancestors(&self, id: u64) -> Result<Vec<&str>> {
        Ok(self.ancestors_of(self.class(id)?))
    }

    /// Adds hierarchy edges, each a `(child name, parent name)` pair, and
    /// returns the new list.
    ///
    /// A name need not be a class: a group such as "mammal.n.01" can be a
    /// parent and can have parents of its own. An edge added for a name two
    /// classes share is a parent of both. An edge from a name to itself, an
    /// edge already present, and an edge whose child or parent is the empty
    /// string are ignored.
    #[must_use]
    pub fn with_parents<I, C, P>(&self, edges: I) -> Self
    where
        I: IntoIterator<Item = (C, P)>,
        C: Into<String>,
        P: Into<String>,
    {
        let mut out = self.clone();
        for (child, parent) in edges {
            add_edge(&mut out.parents, &child.into(), &parent.into());
        }
        out
    }

    /// Adds the edges of an Open Images hierarchy file, such as
    /// `bbox_labels_600_hierarchy.json`, and returns the new list.
    ///
    /// The file names a class by its MID, such as "/m/0jbk". A class whose id
    /// is that text is the one meant. For the rest, `names` gives a MID its
    /// name in this list, as
    /// [`convert::read_class_descriptions`](crate::convert::read_class_descriptions)
    /// reads it; a MID it lacks stands for itself. The file's outermost node,
    /// which only holds the classes together, is no parent unless this list
    /// has a class of its name.
    ///
    /// # Errors
    ///
    /// [`Error::Json`] if `json` is not nested `LabelName` and `Subcategory`
    /// fields, and [`Error::InvalidInput`] when the file names no class of the
    /// list: the two then name classes differently, and no box would have a
    /// parent.
    pub fn with_oid_hierarchy(&self, json: &str, names: &HashMap<String, String>) -> Result<Self> {
        let tree = OidTree::read(json)?;
        let name_of = |label: &str| {
            let id = IdNames::id_of(label);
            let by_id = self.get(id).filter(|_| self.names.text(id) == Some(label));
            let name = by_id.map(Class::name);
            let name = name.or_else(|| names.get(label).map(String::as_str));
            name.unwrap_or(label).to_string()
        };
        let known: FxHashSet<&str> = self.classes.iter().map(Class::name).collect();
        let root = name_of(&tree.root);
        let mut edges: Vec<(String, String)> = Vec::with_capacity(tree.edges.len());
        let mut found = known.contains(root.as_str());
        for (child, parent) in &tree.edges {
            let (child, parent) = (name_of(child), name_of(parent));
            found |= known.contains(child.as_str());
            if parent != root || known.contains(root.as_str()) {
                edges.push((child, parent));
            }
        }
        if !found && !self.is_empty() {
            let first = tree.edges.first().map_or(&tree.root, |(child, _)| child);
            return Err(Error::InvalidInput(format!(
                "the hierarchy file names none of the {} classes: it has {first:?} where the \
                 list has {:?}. Give the class descriptions the names came from",
                self.len(),
                self.classes[0].name(),
            )));
        }
        Ok(self.with_parents(edges))
    }

    /// Sets the WordNet entry of the given classes, each an `(id, entry)`
    /// pair, and returns the new list.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`], listing every id that is not in the
    /// list. Nothing is set when any id is unknown.
    pub fn with_synsets<I, S>(&self, synsets: I) -> Result<Self>
    where
        I: IntoIterator<Item = (u64, S)>,
        S: Into<String>,
    {
        let mut out = self.clone();
        let mut unknown: Vec<u64> = Vec::new();
        for (id, synset) in synsets {
            match out.index.get(&id) {
                Some(&at) => {
                    out.classes[at]
                        .record
                        .extra
                        .insert(SYNSET_KEY, serde_json::Value::String(synset.into()));
                }
                None => {
                    if !unknown.contains(&id) {
                        unknown.push(id);
                    }
                }
            }
        }
        if unknown.is_empty() {
            Ok(out)
        } else {
            Err(Error::UnknownCategoryIds(unknown))
        }
    }

    /// The class list relabeled by `map`, a list of `(from, to)`, and where
    /// each label of this list went.
    ///
    /// `None` drops the class `from`. `Some(to)` moves it: onto the class
    /// `to` when that class stays where it is, and otherwise to the label
    /// `to`, which the class takes with its name and its other facts. When
    /// several classes move to one new label, the first in list order is the
    /// class that is kept. A class `map` does not list stays, and every move
    /// is made at once, so `[(1, Some(2)), (2, Some(1))]` swaps two labels.
    /// When `from` is listed twice, the later entry is used. Every hierarchy
    /// edge is kept. `names` has the texts of the new labels.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownCategoryIds`], listing every `from` that is not in
    /// the list, and [`Error::InvalidInput`] when some labels are then
    /// numbers and others text.
    pub(super) fn map_labels(
        &self,
        map: &[(u64, Option<u64>)],
        names: &IdNames,
    ) -> Result<(Self, LabelMap)> {
        let mut unknown: Vec<u64> = Vec::new();
        for &(from, _) in map {
            if !self.contains(from) && !unknown.contains(&from) {
                unknown.push(from);
            }
        }
        if !unknown.is_empty() {
            return Err(Error::UnknownCategoryIds(unknown));
        }
        let map: LabelMap = map.iter().copied().collect();
        let target = |id: u64| map.get(&id).copied().unwrap_or(Some(id));
        // A class that stays holds its label against any class moved to it.
        let mut taken: FxHashSet<u64> = self
            .classes
            .iter()
            .map(Class::id)
            .filter(|&id| target(id) == Some(id))
            .collect();
        let mut classes: Vec<Class> = Vec::with_capacity(self.classes.len());
        for class in &self.classes {
            let Some(to) = target(class.id()) else {
                continue;
            };
            if to == class.id() {
                classes.push(class.clone());
            } else if taken.insert(to) {
                let mut moved = class.clone();
                moved.record.id = to;
                classes.push(moved);
            }
        }
        let mut names = names.clone();
        names.join(&self.names)?;
        let index = index_by_id(&classes, &names)?;
        names.check_one_kind("the labels", classes.iter().map(Class::id))?;
        let out = Self {
            names,
            classes,
            index,
            supercategories: self.supercategories.clone(),
            parents: self.parents.clone(),
        };
        Ok((out, map))
    }

    /// The classes that pass every condition set in `filter`, in file order.
    ///
    /// The result keeps every hierarchy edge of this list, so filtering it
    /// again by `parents` or `ancestors` gives the same answer as filtering
    /// this list would.
    #[must_use]
    pub fn filter(&self, filter: &ClassFilter) -> Self {
        let matcher = Matcher::new(filter);
        let classes: Vec<Class> = self
            .classes
            .iter()
            .filter(|class| matcher.accepts(self, class))
            .cloned()
            .collect();
        let index = classes
            .iter()
            .enumerate()
            .map(|(at, class)| (class.id(), at))
            .collect();
        Self {
            names: self.names.clone(),
            classes,
            index,
            supercategories: self.supercategories.clone(),
            parents: self.parents.clone(),
        }
    }
}

impl<'a> IntoIterator for &'a Classes {
    type Item = &'a Class;
    type IntoIter = std::slice::Iter<'a, Class>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The conditions a class must meet to pass [`Classes::filter`].
///
/// Every field is optional, and the ones that are set must all hold. A list
/// means "any of these", so an empty list matches no class. Names match
/// exactly, including case.
///
/// ```
/// use hotcoco::data::classes::ClassFilter;
///
/// let rare_animals = ClassFilter::new().ancestors(["animal"]).frequency(["r"]);
/// # let _ = rare_animals;
/// ```
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ClassFilter {
    /// Classes with one of these labels.
    pub ids: Option<Vec<u64>>,
    /// Classes with one of these names.
    pub names: Option<Vec<String>>,
    /// Classes whose `supercategory` is one of these.
    pub supercategory: Option<Vec<String>>,
    /// Classes whose LVIS frequency bucket is one of these: "r", "c", "f".
    pub frequency: Option<Vec<String>>,
    /// `true` for panoptic things, `false` for stuff. A class that does not
    /// say matches neither.
    pub isthing: Option<bool>,
    /// Classes whose WordNet entry is one of these.
    pub synset: Option<Vec<String>>,
    /// Classes with one of these names as a direct parent.
    pub parents: Option<Vec<String>>,
    /// Classes with one of these names anywhere above them, or named one of
    /// them.
    pub ancestors: Option<Vec<String>>,
}

fn strings<I, S>(values: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    values.into_iter().map(Into::into).collect()
}

impl ClassFilter {
    /// A filter with no conditions, which every class passes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps classes with one of these labels.
    #[must_use]
    pub fn ids(mut self, ids: impl IntoIterator<Item = u64>) -> Self {
        self.ids = Some(ids.into_iter().collect());
        self
    }

    /// Keeps classes with one of these names.
    #[must_use]
    pub fn names<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.names = Some(strings(names));
        self
    }

    /// Keeps classes whose `supercategory` is one of these.
    #[must_use]
    pub fn supercategory<I, S>(mut self, supercategories: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.supercategory = Some(strings(supercategories));
        self
    }

    /// Keeps classes whose LVIS frequency bucket is one of these.
    #[must_use]
    pub fn frequency<I, S>(mut self, frequencies: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.frequency = Some(strings(frequencies));
        self
    }

    /// Keeps panoptic things (`true`) or stuff (`false`).
    #[must_use]
    pub fn isthing(mut self, isthing: bool) -> Self {
        self.isthing = Some(isthing);
        self
    }

    /// Keeps classes whose WordNet entry is one of these.
    #[must_use]
    pub fn synset<I, S>(mut self, synsets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.synset = Some(strings(synsets));
        self
    }

    /// Keeps classes with one of these names as a direct parent.
    #[must_use]
    pub fn parents<I, S>(mut self, parents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.parents = Some(strings(parents));
        self
    }

    /// Keeps classes with one of these names anywhere above them, and classes
    /// named one of them.
    #[must_use]
    pub fn ancestors<I, S>(mut self, ancestors: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.ancestors = Some(strings(ancestors));
        self
    }
}

/// A [`ClassFilter`] with its lists turned into sets, built once per
/// [`Classes::filter`] call.
struct Matcher<'f> {
    ids: Option<FxHashSet<u64>>,
    names: Option<FxHashSet<&'f str>>,
    supercategory: Option<FxHashSet<&'f str>>,
    frequency: Option<FxHashSet<&'f str>>,
    isthing: Option<bool>,
    synset: Option<FxHashSet<&'f str>>,
    parents: Option<FxHashSet<&'f str>>,
    ancestors: Option<FxHashSet<&'f str>>,
}

fn name_set(names: Option<&Vec<String>>) -> Option<FxHashSet<&str>> {
    names.map(|list| list.iter().map(String::as_str).collect())
}

/// Whether an unset condition, or a set one that holds `value`.
fn holds(set: Option<&FxHashSet<&str>>, value: Option<&str>) -> bool {
    set.is_none_or(|set| value.is_some_and(|v| set.contains(v)))
}

impl<'f> Matcher<'f> {
    fn new(filter: &'f ClassFilter) -> Self {
        Self {
            ids: filter.ids.as_ref().map(|ids| ids.iter().copied().collect()),
            names: name_set(filter.names.as_ref()),
            supercategory: name_set(filter.supercategory.as_ref()),
            frequency: name_set(filter.frequency.as_ref()),
            isthing: filter.isthing,
            synset: name_set(filter.synset.as_ref()),
            parents: name_set(filter.parents.as_ref()),
            ancestors: name_set(filter.ancestors.as_ref()),
        }
    }

    fn accepts(&self, classes: &Classes, class: &Class) -> bool {
        self.ids
            .as_ref()
            .is_none_or(|ids| ids.contains(&class.id()))
            && holds(self.names.as_ref(), Some(class.name()))
            && holds(self.supercategory.as_ref(), class.supercategory())
            && holds(self.frequency.as_ref(), class.frequency())
            && self
                .isthing
                .is_none_or(|want| class.isthing() == Some(want))
            && holds(self.synset.as_ref(), class.synset())
            && self.parents.as_ref().is_none_or(|set| {
                classes
                    .parents_of(class)
                    .iter()
                    .any(|parent| set.contains(parent))
            })
            && self.ancestors.as_ref().is_none_or(|set| {
                set.contains(class.name())
                    || classes
                        .ancestors_of(class)
                        .iter()
                        .any(|ancestor| set.contains(ancestor))
            })
    }
}
