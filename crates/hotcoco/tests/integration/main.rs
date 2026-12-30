//! The integration tests, built as one binary.
//!
//! Every file beside this one is a module here, named for what it tests. One
//! binary links the crate once instead of once per file. A new test file
//! goes in this directory with a `mod` line below; `every_test_file_is_a_module`
//! fails until it has one.

mod accumulate_paths;
mod analysis;
mod architecture;
mod coco;
mod cocoeval;
mod convert;
mod data_classes;
mod data_dataset;
mod data_masks;
mod data_objects;
mod data_seam;
mod dataset_ops;
mod detection_columns;
mod detection_eval;
mod geometry;
mod lvis;
mod open_images;
mod panoptic;
mod predictions;
mod report;
mod run_state;
mod semantic;
mod streaming;
mod support;
mod tide;
mod tracking;

/// A file here without a `mod` line compiles into nothing, and its tests never
/// run: Cargo sees only `main.rs`. A file directly under `tests/` would build as
/// a binary of its own, linking the crate again.
#[test]
fn every_test_file_is_a_module() {
    use std::path::Path;

    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let declared: Vec<&str> = include_str!("main.rs")
        .lines()
        .filter_map(|l| l.strip_prefix("mod ")?.strip_suffix(';'))
        .collect();
    let rust_files = |dir: &Path| -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("readable test directory")
            .map(|e| e.expect("directory entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "rs"))
            .map(|p| {
                p.file_stem()
                    .expect("file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    };
    let undeclared: Vec<String> = rust_files(&tests.join("integration"))
        .into_iter()
        .filter(|f| f != "main" && !declared.contains(&f.as_str()))
        .collect();
    assert!(
        undeclared.is_empty(),
        "tests/integration/{{{}}}.rs: add a `mod` line to main.rs for each",
        undeclared.join(",")
    );
    let loose = rust_files(&tests);
    assert!(
        loose.is_empty(),
        "tests/{{{}}}.rs: move each into tests/integration/ and add a `mod` line to main.rs",
        loose.join(",")
    );
}
