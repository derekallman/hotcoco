//! `data::classes::Classes`: the class list, its hierarchy, and its filter.

use hotcoco::Error;
use hotcoco::data::classes::{Class, ClassFilter, Classes};
use hotcoco::types::Category;
use serde_json::json;

const NO_NAMES: [&str; 0] = [];

fn cat(id: u64, name: &str, supercategory: Option<&str>) -> Category {
    Category {
        id,
        name: name.to_string(),
        supercategory: supercategory.map(str::to_string),
        ..Category::default()
    }
}

fn classes(categories: Vec<Category>) -> Classes {
    Classes::from_categories(categories).expect("valid categories")
}

/// COCO shape: supercategories name groups, never classes. Ids out of order.
fn coco() -> Classes {
    classes(vec![
        cat(18, "dog", Some("animal")),
        cat(3, "car", Some("vehicle")),
        cat(17, "cat", Some("animal")),
        cat(1, "person", Some("person")),
        cat(90, "toothbrush", None),
    ])
}

/// A three-level chain made only of supercategories, every level a class.
fn chain() -> Classes {
    classes(vec![
        cat(1, "animal", None),
        cat(2, "dog", Some("animal")),
        cat(3, "german_shepherd", Some("dog")),
        cat(4, "car", Some("vehicle")),
    ])
}

fn unknown_ids(err: Error) -> Vec<u64> {
    match err {
        Error::UnknownCategoryIds(ids) => ids,
        other => panic!("expected UnknownCategoryIds, got {other:?}"),
    }
}

fn as_json(categories: &[Category]) -> serde_json::Value {
    serde_json::to_value(categories).expect("categories serialize")
}

// ---------------------------------------------------------------------------
// The list itself
// ---------------------------------------------------------------------------

#[test]
fn empty_list() {
    let empty = Classes::new();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.ids(), [] as [u64; 0]);
    assert!(empty.get(1).is_none());
    assert!(empty.to_categories().is_empty());
    assert_eq!(empty, Classes::default());
}

#[test]
fn lookup_and_file_order() {
    let c = coco();
    assert_eq!(c.len(), 5);
    assert!(!c.is_empty());
    assert_eq!(c.ids(), [18, 3, 17, 1, 90]);
    let names: Vec<&str> = c.iter().map(Class::name).collect();
    assert_eq!(names, ["dog", "car", "cat", "person", "toothbrush"]);
    let via_ref: Vec<u64> = (&c).into_iter().map(Class::id).collect();
    assert_eq!(via_ref, c.ids());

    let dog = c.get(18).expect("dog is in the list");
    assert_eq!(dog.id(), 18);
    assert_eq!(dog.name(), "dog");
    assert_eq!(dog.supercategory(), Some("animal"));
    assert!(c.contains(17));
    assert!(!c.contains(2));
    assert!(c.get(2).is_none());
}

#[test]
fn accessors_read_the_record() {
    let record: Category = serde_json::from_value(json!({
        "id": 1,
        "name": "person",
        "supercategory": "person",
        "keypoints": ["nose", "left_eye"],
        "skeleton": [[1, 2]],
        "frequency": "f",
        "isthing": 1,
        "synset": "person.n.01",
        "color": [220, 20, 60],
    }))
    .expect("a category record");
    let c = classes(vec![record]);
    let person = c.get(1).expect("person");
    assert_eq!(person.frequency(), Some("f"));
    assert_eq!(person.isthing(), Some(true));
    assert_eq!(
        person.keypoints(),
        Some(&["nose".to_string(), "left_eye".to_string()][..])
    );
    assert_eq!(person.skeleton(), Some(&[[1, 2]][..]));
    assert_eq!(person.synset(), Some("person.n.01"));
    assert_eq!(person.extra().get("color"), Some(&json!([220, 20, 60])));
}

#[test]
fn a_synset_that_is_not_a_string_reads_as_none() {
    let record: Category =
        serde_json::from_value(json!({"id": 1, "name": "a", "synset": 7})).expect("a record");
    let c = classes(vec![record]);
    assert_eq!(c.get(1).expect("a").synset(), None);
}

#[test]
fn an_empty_name_gets_the_placeholder() {
    let c = classes(vec![cat(7, "", None)]);
    assert_eq!(c.get(7).expect("class 7").name(), "cat_7");
    assert_eq!(c.to_categories()[0].name, "cat_7");
}

#[test]
fn a_duplicate_id_is_invalid_input_naming_the_id() {
    let err = Classes::from_categories(vec![
        cat(1, "a", None),
        cat(42, "b", None),
        cat(42, "c", None),
    ])
    .expect_err("duplicate id");
    match err {
        Error::InvalidInput(message) => assert!(message.contains("42"), "{message}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn categories_round_trip_with_unknown_keys_in_unsorted_order() {
    let records: Vec<Category> = serde_json::from_value(json!([
        {"id": 30, "name": "zebra", "supercategory": "animal", "color": [1, 2, 3]},
        {"id": 2, "name": "sky", "supercategory": null, "isthing": 0, "note": {"a": 1}},
        {"id": 11, "name": "bus", "supercategory": "vehicle", "frequency": "r",
         "synset": "bus.n.01", "synonyms": ["bus", "coach"]},
    ]))
    .expect("category records");
    let before = as_json(&records);
    let after = classes(records).to_categories();
    assert_eq!(as_json(&after), before);
    let ids: Vec<u64> = after.iter().map(|c| c.id).collect();
    assert_eq!(ids, [30, 2, 11]);
}

#[test]
fn serde_round_trip_keeps_lookup_and_edges() {
    let c = chain()
        .with_parents([("animal", "entity")])
        .filter(&ClassFilter::new().ids([3, 4]));
    let text = serde_json::to_string(&c).expect("serializes");
    let back: Classes = serde_json::from_str(&text).expect("deserializes");
    assert_eq!(back, c);
    assert_eq!(back.get(3).expect("class 3").name(), "german_shepherd");
    assert_eq!(
        back.ancestors(3).expect("known id"),
        ["dog", "animal", "entity"]
    );
}

#[test]
fn deserializing_a_duplicate_id_fails() {
    let text = r#"{"classes":[{"id":1,"name":"a"},{"id":1,"name":"b"}],"parents":{}}"#;
    assert!(serde_json::from_str::<Classes>(text).is_err());
}

// ---------------------------------------------------------------------------
// Hierarchy
// ---------------------------------------------------------------------------

#[test]
fn coco_ancestors_and_supercategory_select_the_same_classes() {
    let c = coco();
    let by_fact = c.filter(&ClassFilter::new().supercategory(["animal"]));
    let by_chain = c.filter(&ClassFilter::new().ancestors(["animal"]));
    assert_eq!(by_fact.ids(), [18, 17]);
    assert_eq!(by_chain.ids(), by_fact.ids());
    assert_eq!(c.parents(18).expect("known id"), ["animal"]);
    assert_eq!(c.ancestors(18).expect("known id"), ["animal"]);
    assert_eq!(c.parents(90).expect("known id"), NO_NAMES);
    assert_eq!(c.ancestors(90).expect("known id"), NO_NAMES);
}

#[test]
fn a_supercategory_chain_resolves_to_any_depth() {
    let c = chain();
    assert_eq!(c.parents(3).expect("known id"), ["dog"]);
    assert_eq!(c.ancestors(3).expect("known id"), ["dog", "animal"]);
    assert_eq!(c.ancestors(2).expect("known id"), ["animal"]);
    assert_eq!(c.ancestors(1).expect("known id"), NO_NAMES);

    // One level: only the class whose direct parent is "animal".
    assert_eq!(c.filter(&ClassFilter::new().parents(["animal"])).ids(), [2]);
    // All levels, and "animal" itself because it is named.
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["animal"])).ids(),
        [1, 2, 3]
    );
}

#[test]
fn a_chain_continues_through_a_group_that_is_not_a_class() {
    // "dog" is a class; "animal" is only a group; "entity" is a group above it.
    let c = classes(vec![
        cat(2, "dog", Some("animal")),
        cat(3, "german_shepherd", Some("dog")),
    ])
    .with_parents([("animal", "entity")]);
    assert_eq!(
        c.ancestors(3).expect("known id"),
        ["dog", "animal", "entity"]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["entity"])).ids(),
        [2, 3]
    );
}

#[test]
fn a_class_named_in_ancestors_is_included() {
    let c = chain();
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["dog"])).ids(),
        [2, 3]
    );
    // `parents` does not include the named class.
    assert_eq!(c.filter(&ClassFilter::new().parents(["dog"])).ids(), [3]);
}

#[test]
fn parents_list_the_supercategory_first_then_added_edges_once() {
    let c = coco().with_parents([
        ("dog", "pet"),
        ("dog", "animal"),
        ("dog", "pet"),
        ("dog", "dog"),
        ("dog", "canine.n.02"),
    ]);
    assert_eq!(
        c.parents(18).expect("known id"),
        ["animal", "pet", "canine.n.02"]
    );
    // The receiver is unchanged.
    assert_eq!(coco().parents(18).expect("known id"), ["animal"]);
}

#[test]
fn two_parents_are_each_found_and_a_double_route_counts_once() {
    // dog -> pet -> animal and dog -> mammal -> animal: two routes to "animal".
    let c = classes(vec![
        cat(1, "dog", Some("pet")),
        cat(2, "goldfish", Some("pet")),
        cat(3, "whale", Some("mammal")),
    ])
    .with_parents([("dog", "mammal"), ("pet", "animal"), ("mammal", "animal")]);

    assert_eq!(c.parents(1).expect("known id"), ["pet", "mammal"]);
    assert_eq!(
        c.ancestors(1).expect("known id"),
        ["pet", "mammal", "animal"]
    );

    assert_eq!(c.filter(&ClassFilter::new().parents(["pet"])).ids(), [1, 2]);
    assert_eq!(
        c.filter(&ClassFilter::new().parents(["mammal"])).ids(),
        [1, 3]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["animal"])).ids(),
        [1, 2, 3]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["pet", "mammal"]))
            .ids(),
        [1, 2, 3]
    );
}

#[test]
fn a_cycle_of_added_edges_terminates() {
    let c = classes(vec![cat(1, "a", None), cat(2, "b", None)]).with_parents([
        ("a", "b"),
        ("b", "a"),
        ("b", "top"),
    ]);
    assert_eq!(c.ancestors(1).expect("known id"), ["b", "top"]);
    assert_eq!(c.ancestors(2).expect("known id"), ["a", "top"]);
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["top"])).ids(),
        [1, 2]
    );
}

#[test]
fn a_cycle_of_supercategories_terminates() {
    let c = classes(vec![
        cat(1, "a", Some("b")),
        cat(2, "b", Some("c")),
        cat(3, "c", Some("a")),
        cat(4, "self", Some("self")),
    ]);
    assert_eq!(c.ancestors(1).expect("known id"), ["b", "c"]);
    assert_eq!(c.ancestors(3).expect("known id"), ["a", "b"]);
    // A supercategory that names the class itself is not a parent.
    assert_eq!(c.parents(4).expect("known id"), NO_NAMES);
    assert_eq!(c.ancestors(4).expect("known id"), NO_NAMES);
}

#[test]
fn a_filtered_list_still_sees_the_original_edges() {
    // Drop "dog" and "animal"; german_shepherd's chain ran through both.
    let leaves = chain().filter(&ClassFilter::new().ids([3, 4]));
    assert_eq!(leaves.ids(), [3, 4]);
    assert_eq!(leaves.ancestors(3).expect("known id"), ["dog", "animal"]);
    assert_eq!(
        leaves
            .filter(&ClassFilter::new().ancestors(["animal"]))
            .ids(),
        [3]
    );
    // Added edges survive a filter too.
    let tagged = coco()
        .with_parents([("animal", "entity")])
        .filter(&ClassFilter::new().names(["cat", "car"]));
    assert_eq!(
        tagged
            .filter(&ClassFilter::new().ancestors(["entity"]))
            .ids(),
        [17]
    );
}

#[test]
fn parents_and_ancestors_of_an_unknown_id_name_it() {
    let c = coco();
    assert_eq!(unknown_ids(c.parents(999).expect_err("unknown id")), [999]);
    assert_eq!(
        unknown_ids(c.ancestors(999).expect_err("unknown id")),
        [999]
    );
    // An id that was filtered out is unknown to the filtered list.
    let animals = c.filter(&ClassFilter::new().supercategory(["animal"]));
    assert_eq!(
        unknown_ids(animals.parents(3).expect_err("filtered out")),
        [3]
    );
}

// ---------------------------------------------------------------------------
// Synsets
// ---------------------------------------------------------------------------

#[test]
fn with_synsets_sets_reads_back_and_writes_the_extra_key() {
    let c = coco()
        .with_synsets([(18, "dog.n.01"), (17, "cat.n.01")])
        .expect("known ids");
    assert_eq!(c.get(18).expect("dog").synset(), Some("dog.n.01"));
    assert_eq!(c.get(3).expect("car").synset(), None);

    let records = c.to_categories();
    assert_eq!(records[0].extra.get("synset"), Some(&json!("dog.n.01")));
    assert!(records[1].extra.get("synset").is_none());
    // And it comes back from the records.
    let again = classes(records);
    assert_eq!(again.get(17).expect("cat").synset(), Some("cat.n.01"));
}

#[test]
fn with_synsets_lists_every_unknown_id_and_changes_nothing() {
    let c = coco();
    let err = c
        .with_synsets([(18, "dog.n.01"), (500, "x.n.01"), (7, "y.n.01"), (500, "z")])
        .expect_err("unknown ids");
    assert_eq!(unknown_ids(err), [500, 7]);
    assert_eq!(c.get(18).expect("dog").synset(), None);
    assert_eq!(c, coco());
}

// ---------------------------------------------------------------------------
// Each filter field alone, then combined
// ---------------------------------------------------------------------------

/// LVIS and panoptic facts on one list.
fn mixed() -> Classes {
    let records: Vec<Category> = serde_json::from_value(json!([
        {"id": 5, "name": "aardvark", "supercategory": "animal", "frequency": "r",
         "isthing": 1, "synset": "aardvark.n.01"},
        {"id": 4, "name": "dog", "supercategory": "animal", "frequency": "f",
         "isthing": 1, "synset": "dog.n.01"},
        {"id": 9, "name": "sky", "supercategory": "outdoor", "frequency": "f", "isthing": 0},
        {"id": 2, "name": "abacus", "supercategory": "indoor", "frequency": "r"},
    ]))
    .expect("category records");
    classes(records)
}

#[test]
fn an_empty_filter_keeps_every_class() {
    let c = mixed();
    assert_eq!(c.filter(&ClassFilter::new()), c);
}

#[test]
fn filter_by_ids_keeps_file_order_and_skips_unknown_ids() {
    let got = mixed().filter(&ClassFilter::new().ids([2, 5, 777]));
    assert_eq!(got.ids(), [5, 2]);
    assert!(got.contains(2));
    assert!(!got.contains(4));
    assert_eq!(got.get(2).expect("abacus").name(), "abacus");
}

#[test]
fn filter_by_names_is_exact_and_case_sensitive() {
    let c = mixed();
    assert_eq!(
        c.filter(&ClassFilter::new().names(["sky", "dog"])).ids(),
        [4, 9]
    );
    assert!(c.filter(&ClassFilter::new().names(["Dog"])).is_empty());
    assert!(c.filter(&ClassFilter::new().names(["do"])).is_empty());
}

#[test]
fn filter_by_supercategory() {
    let c = mixed();
    assert_eq!(
        c.filter(&ClassFilter::new().supercategory(["animal"]))
            .ids(),
        [5, 4]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().supercategory(["indoor", "outdoor"]))
            .ids(),
        [9, 2]
    );
}

#[test]
fn filter_by_frequency() {
    let c = mixed();
    assert_eq!(c.filter(&ClassFilter::new().frequency(["r"])).ids(), [5, 2]);
    assert_eq!(c.filter(&ClassFilter::new().frequency(["r", "f"])).len(), 4);
    assert!(c.filter(&ClassFilter::new().frequency(["c"])).is_empty());
}

#[test]
fn filter_by_isthing_leaves_out_a_class_that_does_not_say() {
    let c = mixed();
    assert_eq!(c.filter(&ClassFilter::new().isthing(true)).ids(), [5, 4]);
    assert_eq!(c.filter(&ClassFilter::new().isthing(false)).ids(), [9]);
}

#[test]
fn filter_by_synset() {
    let c = mixed();
    assert_eq!(
        c.filter(&ClassFilter::new().synset(["dog.n.01"])).ids(),
        [4]
    );
    let set = c.with_synsets([(9, "sky.n.01")]).expect("known id");
    assert_eq!(
        set.filter(&ClassFilter::new().synset(["sky.n.01", "aardvark.n.01"]))
            .ids(),
        [5, 9]
    );
}

#[test]
fn filter_by_parents_and_by_ancestors() {
    let c = mixed().with_parents([("animal", "living"), ("outdoor", "scene")]);
    assert_eq!(
        c.filter(&ClassFilter::new().parents(["animal"])).ids(),
        [5, 4]
    );
    assert!(c.filter(&ClassFilter::new().parents(["living"])).is_empty());
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["living", "scene"]))
            .ids(),
        [5, 4, 9]
    );
}

#[test]
fn an_empty_list_matches_no_class() {
    let none: [&str; 0] = [];
    assert!(mixed().filter(&ClassFilter::new().names(none)).is_empty());
    assert!(mixed().filter(&ClassFilter::new().ids([])).is_empty());
}

#[test]
fn conditions_combine_with_and() {
    let c = mixed();
    // The rare animals.
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["animal"]).frequency(["r"]))
            .ids(),
        [5]
    );
    // Frequent things.
    assert_eq!(
        c.filter(&ClassFilter::new().frequency(["f"]).isthing(true))
            .ids(),
        [4]
    );
    // Three at once, one of which rules everything out.
    assert!(
        c.filter(
            &ClassFilter::new()
                .supercategory(["animal"])
                .isthing(true)
                .ids([9])
        )
        .is_empty()
    );
}

#[test]
fn filter_fields_are_public() {
    let mut filter = ClassFilter::new().isthing(true);
    filter.frequency = Some(vec!["f".to_string()]);
    assert_eq!(mixed().filter(&filter).ids(), [4]);
}

// ---------------------------------------------------------------------------
// Classes that share a name, empty names, and what a payload may hold
// ---------------------------------------------------------------------------

/// Two classes named "mouse", one an animal and one a device.
fn mice() -> Classes {
    classes(vec![
        cat(1, "mouse", Some("animal")),
        cat(2, "mouse", Some("electronic")),
        cat(3, "cat", Some("animal")),
    ])
}

/// What must hold of `mice()` however the list was made.
fn assert_each_mouse_has_its_own_parent(c: &Classes) {
    assert_eq!(c.parents(1).expect("known id"), ["animal"]);
    assert_eq!(c.parents(2).expect("known id"), ["electronic"]);
    assert_eq!(c.ancestors(1).expect("known id"), ["animal"]);
    assert_eq!(c.ancestors(2).expect("known id"), ["electronic"]);
    assert_eq!(
        c.filter(&ClassFilter::new().parents(["electronic"])).ids(),
        [2]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["electronic"]))
            .ids(),
        [2]
    );
    assert_eq!(
        c.filter(&ClassFilter::new().ancestors(["animal"])).ids(),
        [1, 3]
    );
}

#[test]
fn classes_that_share_a_name_keep_their_own_supercategory() {
    let c = mice();
    assert_each_mouse_has_its_own_parent(&c);
    assert_eq!(
        c.filter(&ClassFilter::new().names(["mouse"]).ancestors(["animal"]))
            .ids(),
        [1]
    );

    // Through a filter that keeps both, and one that keeps only the second.
    assert_each_mouse_has_its_own_parent(&c.filter(&ClassFilter::new()));
    let device = c.filter(&ClassFilter::new().ids([2]));
    assert_eq!(device.parents(2).expect("known id"), ["electronic"]);
    assert_eq!(device.ancestors(2).expect("known id"), ["electronic"]);
    assert!(
        device
            .filter(&ClassFilter::new().ancestors(["animal"]))
            .is_empty()
    );

    // Through a serde round trip, of the whole list and of the filtered one.
    for list in [c, device] {
        let text = serde_json::to_string(&list).expect("serializes");
        let back: Classes = serde_json::from_str(&text).expect("deserializes");
        assert_eq!(back, list);
        assert_eq!(back.parents(2).expect("known id"), ["electronic"]);
        assert_eq!(back.ancestors(2).expect("known id"), ["electronic"]);
        if back.contains(1) {
            assert_each_mouse_has_its_own_parent(&back);
        }
    }
}

#[test]
fn an_added_edge_for_a_shared_name_is_a_parent_of_each_class_with_it() {
    let c = mice().with_parents([("mouse", "small"), ("animal", "living")]);
    assert_eq!(c.parents(1).expect("known id"), ["animal", "small"]);
    assert_eq!(c.parents(2).expect("known id"), ["electronic", "small"]);
    assert_eq!(
        c.ancestors(1).expect("known id"),
        ["animal", "small", "living"]
    );
    assert_eq!(c.ancestors(2).expect("known id"), ["electronic", "small"]);
}

#[test]
fn a_chain_through_a_shared_name_continues_through_both_classes() {
    // "trackball" sits under the name "mouse", which two classes carry.
    let c = classes(vec![
        cat(1, "mouse", Some("animal")),
        cat(2, "mouse", Some("electronic")),
        cat(3, "trackball", Some("mouse")),
    ]);
    assert_eq!(c.parents(3).expect("known id"), ["mouse"]);
    assert_eq!(
        c.ancestors(3).expect("known id"),
        ["mouse", "animal", "electronic"]
    );
    // And still does once both classes are filtered out and written down.
    let leaf = c.filter(&ClassFilter::new().ids([3]));
    assert_eq!(
        leaf.ancestors(3).expect("known id"),
        ["mouse", "animal", "electronic"]
    );
    let text = serde_json::to_string(&leaf).expect("serializes");
    let back: Classes = serde_json::from_str(&text).expect("deserializes");
    assert_eq!(back, leaf);
    assert_eq!(
        back.ancestors(3).expect("known id"),
        ["mouse", "animal", "electronic"]
    );
}

#[test]
fn an_empty_supercategory_is_no_parent() {
    let c = classes(vec![cat(1, "a", Some("")), cat(2, "b", Some("a"))]);
    assert_eq!(c.parents(1).expect("known id"), NO_NAMES);
    assert_eq!(c.ancestors(1).expect("known id"), NO_NAMES);
    assert_eq!(c.ancestors(2).expect("known id"), ["a"]);
    assert!(c.filter(&ClassFilter::new().parents([""])).is_empty());
    assert!(c.filter(&ClassFilter::new().ancestors([""])).is_empty());
    // The record itself is unchanged.
    assert_eq!(c.to_categories()[0].supercategory.as_deref(), Some(""));
}

#[test]
fn with_parents_ignores_an_edge_with_an_empty_name() {
    let c = coco().with_parents([("dog", ""), ("", "pet"), ("", "")]);
    assert_eq!(c, coco());
    assert_eq!(c.parents(18).expect("known id"), ["animal"]);
    assert_eq!(c.ancestors(18).expect("known id"), ["animal"]);
    assert!(c.filter(&ClassFilter::new().ancestors(["pet"])).is_empty());
}

#[test]
fn deserializing_gives_what_from_categories_gives() {
    let text = r#"{"classes":[{"id":1,"name":""},{"id":2,"name":"dog","supercategory":"animal"},{"id":3,"name":"gsd","supercategory":"dog"}],"parents":{}}"#;
    let back: Classes = serde_json::from_str(text).expect("deserializes");
    assert_eq!(back.get(1).expect("class 1").name(), "cat_1");
    assert_eq!(back.parents(3).expect("known id"), ["dog"]);
    assert_eq!(back.ancestors(3).expect("known id"), ["dog", "animal"]);
    assert_eq!(
        back.filter(&ClassFilter::new().ancestors(["animal"])).ids(),
        [2, 3]
    );
    let built = classes(vec![
        cat(1, "", None),
        cat(2, "dog", Some("animal")),
        cat(3, "gsd", Some("dog")),
    ]);
    assert_eq!(back, built);

    // Edges in a payload obey the rules `with_parents` does.
    let text = r#"{"classes":[{"id":2,"name":"dog","supercategory":""}],"parents":{"dog":["","pet","dog","pet"],"":["x"]}}"#;
    let back: Classes = serde_json::from_str(text).expect("deserializes");
    assert_eq!(back.parents(2).expect("known id"), ["pet"]);
    assert_eq!(back.ancestors(2).expect("known id"), ["pet"]);
}

#[test]
fn position_is_the_place_in_file_order() {
    let c = coco();
    assert_eq!(c.position(18), Some(0));
    assert_eq!(c.position(17), Some(2));
    assert_eq!(c.position(90), Some(4));
    assert_eq!(c.position(2), None);
    for (at, id) in c.ids().into_iter().enumerate() {
        assert_eq!(c.position(id), Some(at));
    }
    // A filtered list counts its own classes.
    let animals = c.filter(&ClassFilter::new().supercategory(["animal"]));
    assert_eq!(animals.position(17), Some(1));
    assert_eq!(animals.position(3), None);
    assert_eq!(Classes::new().position(0), None);
}

#[test]
fn ids_named_lists_every_class_with_the_name_in_file_order() {
    let c = classes(vec![
        cat(9, "mouse", Some("electronic")),
        cat(3, "cat", Some("animal")),
        cat(1, "mouse", Some("animal")),
        cat(4, "", None),
    ]);
    assert_eq!(c.ids_named("mouse"), [9, 1]);
    assert_eq!(c.ids_named("cat"), [3]);
    assert_eq!(c.ids_named("cat_4"), [4]);
    assert_eq!(c.ids_named("Mouse"), [] as [u64; 0]);
    assert_eq!(c.ids_named(""), [] as [u64; 0]);
    assert_eq!(c.ids_named("animal"), [] as [u64; 0]);
    let one = c.filter(&ClassFilter::new().ids([1, 3]));
    assert_eq!(one.ids_named("mouse"), [1]);
}
