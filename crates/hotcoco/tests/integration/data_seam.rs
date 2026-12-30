use std::fs;
use std::path::Path;
use std::sync::Arc;

use hotcoco::data::{
    Annotations, ChildTable, Classes, ColumnData, ColumnEntry, ColumnStore, ColumnTable, Dataset,
    GroupIndex, Masks, ObjectColumns, ObjectFilter, Predictions, Sequence, cols,
};
use hotcoco::error::Error;
use hotcoco::io::{load_mot, load_mot_predictions, load_mots, load_mots_predictions};
use hotcoco::types::Category;
use hotcoco::{BoxFormat, COCOeval, DetectionEval, EvalMode, IouType};

fn temp_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("hotcoco-seam-{name}-"))
        .tempdir()
        .expect("create temp dir")
}

fn encode_rle_leb128(counts: &[u32]) -> String {
    let mut out = String::new();
    for (i, &c) in counts.iter().enumerate() {
        let mut x = i64::from(c);
        if i > 2 {
            x -= i64::from(counts[i - 2]);
        }
        let mut more = true;
        while more {
            let mut byte = (x & 0x1f) as u8;
            x >>= 5;
            more = if (byte & 0x10) != 0 { x != -1 } else { x != 0 };
            if more {
                byte |= 0x20;
            }
            out.push((byte + 48) as char);
        }
    }
    out
}

#[test]
fn column_store_and_table_support_named_columns_missing_masks_and_child_tables() {
    let mut units = ColumnTable::new(2);
    units
        .insert_full(cols::FRAME_INDEX, ColumnData::U64(vec![1, 2]))
        .expect("insert frame_index");
    units
        .insert(
            cols::WIDTH,
            ColumnEntry::sparse(ColumnData::U32(vec![640, 0]), Some(vec![false, true])),
        )
        .expect("insert width");
    let mut store = ColumnStore::new(units);

    let mut obj = ColumnTable::new(3);
    obj.insert_full(cols::FRAME_ID, ColumnData::U64(vec![1, 1, 2]))
        .expect("insert frame_id");
    obj.insert_full(
        cols::SEQUENCE_NAME,
        ColumnData::Strings(vec!["s1".into(), "s1".into(), "s1".into()]),
    )
    .expect("insert sequence_name");
    let child = ChildTable::new(obj, Some(vec![0, 0, 1])).expect("child table");
    store.insert_child("objects", child);

    assert_eq!(store.units().len(), 2);
    assert_eq!(store.units().u64_col(cols::FRAME_INDEX), Some(&[1, 2][..]));
    assert_eq!(
        store.units().u32_entry(cols::WIDTH),
        Some((&[640u32, 0][..], Some(&[false, true][..])))
    );
    let objects = store.child("objects").expect("objects child");
    assert_eq!(objects.table().len(), 3);
    assert_eq!(objects.unit_idx(), Some(&[0, 0, 1][..]));

    let sub = objects.table().select(&[2, 0]).expect("select rows");
    assert_eq!(sub.u64_col(cols::FRAME_ID), Some(&[2, 1][..]));

    let mismatch = store
        .units_mut()
        .insert_full("bad", ColumnData::U64(vec![1]));
    assert!(matches!(mismatch, Err(Error::InvalidInput(_))));
}

#[test]
fn group_index_groups_stably_for_u64_pair_and_triple_keys() {
    let keys = [10u64, 5, 10, 5, 10];
    let idx = GroupIndex::build(keys.len(), |i| keys[i]);
    assert_eq!(idx.len(), 2);
    assert_eq!(idx.keys(), &[10, 5]);
    assert_eq!(idx.get(5), &[1, 3]);
    assert_eq!(idx.get(10), &[0, 2, 4]);
    assert_eq!(idx.get(99), [0usize; 0]);

    let filtered = GroupIndex::build_filtered(keys.len(), |i| (i != 2).then_some(keys[i]));
    assert_eq!(filtered.get(10), &[0, 4]);

    let pairs = [[1u64, 2], [1, 1], [1, 2], [2, 1]];
    let pair_idx = GroupIndex::build(pairs.len(), |i| pairs[i]);
    assert_eq!(pair_idx.keys(), &[[1, 2], [1, 1], [2, 1]]);
    assert_eq!(pair_idx.get([1, 2]), &[0, 2]);

    let triples = [[1u64, 2, 3], [1, 2, 1], [1, 2, 3]];
    let triple_idx = GroupIndex::build(triples.len(), |i| triples[i]);
    assert_eq!(triple_idx.get([1, 2, 3]), &[0, 2]);
}

#[test]
fn masks_from_rle_strings_validates_strictly_and_computes_bboxes() {
    // 4x4: empty mask (16 zeros) and 2x2 box at (x=1, y=1) => column-major runs [5, 2, 2, 2, 5]
    let empty_rle = encode_rle_leb128(&[16]);
    let box_rle = encode_rle_leb128(&[5, 2, 2, 2, 5]);
    let masks =
        Masks::from_rle_strings(&[&empty_rle, &box_rle], &[(4, 4), (4, 4)]).expect("valid RLEs");
    assert_eq!(masks.len(), 2);
    assert_eq!(masks.to_bboxes(), vec![[0.0; 4], [1.0, 1.0, 2.0, 2.0]]);

    // Short run sum (< h*w) and long run sum (> h*w) must be rejected.
    let short_rle = encode_rle_leb128(&[15]);
    assert!(matches!(
        Masks::from_rle_strings(&[&short_rle], &[(4, 4)]),
        Err(Error::InvalidInput(_))
    ));
    let long_rle = encode_rle_leb128(&[17]);
    assert!(matches!(
        Masks::from_rle_strings(&[&long_rle], &[(4, 4)]),
        Err(Error::InvalidInput(_))
    ));

    // Invalid LEB128 characters (< 48 or > 111) and length mismatches fail cleanly.
    assert!(matches!(
        Masks::from_rle_strings(&["abc!"], &[(4, 4)]),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        Masks::from_rle_strings(&["~~~"], &[(4, 4)]),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        Masks::from_rle_strings(&[&box_rle], &[]),
        Err(Error::InvalidInput(_))
    ));
    // Dimension overflow (h * w > u32::MAX).
    assert!(matches!(
        Masks::from_rle_strings(&[&box_rle], &[(100_000, 100_000)]),
        Err(Error::InvalidInput(_))
    ));

    // Exercise parallel path (> 1024 masks).
    let n = 1100;
    let rles: Vec<&str> = vec![box_rle.as_str(); n];
    let sizes: Vec<(u32, u32)> = vec![(4, 4); n];
    let many = Masks::from_rle_strings(&rles, &sizes).expect("parallel RLEs");
    let bboxes = many.to_bboxes();
    assert_eq!(bboxes.len(), n);
    assert!(bboxes.iter().all(|b| *b == [1.0, 1.0, 2.0, 2.0]));
}

#[test]
fn annotations_and_predictions_preserve_seam1_columns_through_ops_and_serde() {
    let cols_in = ObjectColumns::new(vec![1, 2, 1])
        .image_ids(vec![1, 1, 2])
        .boxes(
            vec![
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 1.0, 5.0, 5.0],
                [2.0, 2.0, 6.0, 6.0],
            ],
            BoxFormat::Xywh,
        )
        .track_ids(vec![100, 200, 100])
        .frame_ids(vec![1, 1, 2])
        .sequence_ids(vec![1, 1, 1])
        .sequence_names(vec!["seq_a".into(), "seq_a".into(), "seq_a".into()]);
    let anns = Annotations::from_columns(cols_in).expect("build annotations");
    assert_eq!(anns.track_ids(), Some(&[100, 200, 100][..]));
    assert_eq!(anns.frame_ids(), Some(&[1, 1, 2][..]));
    assert_eq!(anns.sequence_ids(), Some(&[1, 1, 1][..]));
    assert_eq!(
        anns.sequence_names().expect("sequence_names"),
        &[
            "seq_a".to_string(),
            "seq_a".to_string(),
            "seq_a".to_string()
        ]
    );
    assert!(matches!(
        anns.column(cols::TRACK_ID).map(|e| &e.data),
        Some(ColumnData::U64(_))
    ));

    let filtered = anns.filter(&ObjectFilter::new().labels([1]));
    assert_eq!(filtered.track_ids(), Some(&[100, 100][..]));
    assert_eq!(filtered.frame_ids(), Some(&[1, 2][..]));

    let mut table = filtered.table().clone();
    table
        .insert_full("custom_flag", ColumnData::Bool(vec![true, false]))
        .expect("insert custom_flag");
    assert_eq!(
        table.entry("custom_flag").expect("custom_flag").data,
        ColumnData::Bool(vec![true, false])
    );

    let json = serde_json::to_string(&filtered).expect("serialize annotations");
    let rt: Annotations = serde_json::from_str(&json).expect("deserialize annotations");
    assert_eq!(rt.track_ids(), Some(&[100, 100][..]));
    assert_eq!(rt.sequence_ids(), Some(&[1, 1][..]));
    assert_eq!(rt, filtered);

    let preds = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1])
            .boxes(
                vec![[0.0, 0.0, 5.0, 5.0], [1.0, 1.0, 4.0, 4.0]],
                BoxFormat::Xywh,
            )
            .scores(vec![0.9, 0.8])
            .frame_ids(vec![1, 2])
            .track_ids(vec![7, 8]),
    )
    .expect("build predictions");
    let rebound = preds
        .with_image_ids(vec![101, 102])
        .expect("with_image_ids");
    assert_eq!(rebound.image_ids(), Some(&[101, 102][..]));
    assert_eq!(rebound.frame_ids(), Some(&[1, 2][..]));
    assert_eq!(rebound.track_ids(), Some(&[7, 8][..]));

    let doubled = Predictions::concat(&[&rebound, &rebound]).expect("concat predictions");
    assert_eq!(doubled.len(), 4);
    assert_eq!(doubled.track_ids(), Some(&[7, 8, 7, 8][..]));
}

#[test]
fn sequence_validates_frames_and_supports_serde_roundtrip() {
    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "pedestrian".into(),
        ..Default::default()
    }])
    .expect("valid classes");

    let anns = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .frame_ids(vec![1])
            .track_ids(vec![42])
            .boxes(vec![[10.0, 20.0, 30.0, 40.0]], BoxFormat::Xywh),
    )
    .expect("build annotations");

    let seq = Sequence::new("MOT17-02", 3, anns)
        .expect("build sequence")
        .with_dims(Some(1920), Some(1080))
        .with_frame_rate(Some(30.0))
        .with_classes(classes);

    assert_eq!(seq.name(), "MOT17-02");
    assert_eq!(seq.num_frames(), 3);
    assert_eq!(seq.width(), Some(1920));
    assert_eq!(seq.height(), Some(1080));
    assert_eq!(seq.frame_rate(), Some(30.0));
    assert_eq!(seq.frames().len(), 3);
    assert_eq!(seq.len(), 3);
    assert!(!seq.is_empty());
    assert_eq!(seq.annotations().len(), 1);
    assert_eq!(seq.frame_index().get(1), &[0]);
    assert_eq!(seq.frame_index().get(2), [0usize; 0]);
    assert_eq!(seq.classes().len(), 1);
    assert_eq!(seq.store().units().len(), 3);
    assert_eq!(
        seq.store()
            .child("objects")
            .expect("objects child")
            .table()
            .len(),
        1
    );

    let empty = Sequence::new("empty", 2, Annotations::default()).expect("empty sequence");
    assert_eq!(empty.len(), 2);
    assert!(empty.annotations().is_empty());
    assert_eq!(empty.frames().len(), 2);

    // Crowd-only ignore rows require no track_id column at all.
    let crowd_only = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .frame_ids(vec![2])
            .crowd(vec![true])
            .boxes(vec![[0.0, 0.0, 10.0, 10.0]], BoxFormat::Xywh),
    )
    .expect("crowd annotations");
    let crowd_seq = Sequence::new("crowd", 2, crowd_only).expect("crowd sequence");
    assert_eq!(crowd_seq.frame_index().get(2), &[0]);

    // Validation errors: out-of-range frame_id and missing track_id on non-crowd row.
    let bad_frame = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .frame_ids(vec![4])
            .track_ids(vec![1]),
    )
    .expect("bad_frame annotations");
    assert!(matches!(
        Sequence::new("s", 3, bad_frame),
        Err(Error::InvalidInput(_))
    ));

    let missing_track = Annotations::from_columns(ObjectColumns::new(vec![1]).frame_ids(vec![1]))
        .expect("missing_track annotations");
    assert!(matches!(
        Sequence::new("s", 3, missing_track),
        Err(Error::InvalidInput(_))
    ));

    // Zero frames with non-empty annotations fails.
    let nonempty = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .frame_ids(vec![1])
            .track_ids(vec![1]),
    )
    .expect("nonempty annotations");
    assert!(matches!(
        Sequence::new("s", 0, nonempty),
        Err(Error::InvalidInput(_))
    ));

    let json = serde_json::to_string(&seq).expect("serialize sequence");
    let rt: Sequence = serde_json::from_str(&json).expect("deserialize sequence");
    assert_eq!(rt, seq);
}

#[test]
fn dataset_from_sequences_remaps_frames_and_matches_cocoeval_ap() {
    let classes = Classes::from_categories(vec![Category {
        id: 1,
        name: "pedestrian".into(),
        ..Default::default()
    }])
    .expect("valid classes");

    let seq1_anns = Annotations::from_columns(
        ObjectColumns::new(vec![1, 1])
            .frame_ids(vec![1, 2])
            .track_ids(vec![1, 2])
            .boxes(
                vec![[10.0, 10.0, 20.0, 20.0], [30.0, 30.0, 20.0, 20.0]],
                BoxFormat::Xywh,
            ),
    )
    .expect("seq1 annotations");
    let seq2_anns = Annotations::from_columns(
        ObjectColumns::new(vec![1])
            .frame_ids(vec![1])
            .track_ids(vec![3])
            .boxes(vec![[5.0, 5.0, 15.0, 15.0]], BoxFormat::Xywh),
    )
    .expect("seq2 annotations");

    let s1 = Sequence::new("seq-a", 2, seq1_anns)
        .expect("seq1")
        .with_dims(Some(100), Some(100));
    let s2 = Sequence::new("seq-b", 2, seq2_anns)
        .expect("seq2")
        .with_dims(Some(120), Some(120));

    // Duplicate sequence names must error.
    let dup = Dataset::from_sequences(classes.clone(), vec![s1.clone(), s1.clone()]);
    assert!(matches!(dup, Err(Error::InvalidInput(_))));

    let ds = Dataset::from_sequences(classes, vec![s1, s2]).expect("dataset from sequences");
    assert_eq!(ds.sequences().len(), 2);
    assert!(ds.sequence("seq-a").is_some());
    assert!(ds.sequence("seq-b").is_some());
    assert_eq!(ds.images().len(), 4);
    assert_eq!(ds.annotations().image_ids(), Some(&[1, 2, 3][..]));
    assert_eq!(ds.annotations().frame_ids(), Some(&[1, 2, 1][..]));
    assert_eq!(ds.annotations().sequence_ids(), Some(&[1, 1, 2][..]));
    assert_eq!(
        ds.annotations().sequence_names().expect("sequence_names"),
        &[
            "seq-a".to_string(),
            "seq-a".to_string(),
            "seq-b".to_string()
        ]
    );

    // Predictions aligned to dataset image IDs 1..=3.
    let preds = Predictions::from_columns(
        ObjectColumns::new(vec![1, 1, 1])
            .image_ids(vec![1, 2, 3])
            .scores(vec![0.95, 0.90, 0.85])
            .boxes(
                vec![
                    [10.0, 10.0, 20.0, 20.0],
                    [30.0, 30.0, 20.0, 20.0],
                    [5.0, 5.0, 15.0, 15.0],
                ],
                BoxFormat::Xywh,
            ),
    )
    .expect("build predictions");

    let cats = vec![Category {
        id: 1,
        name: "pedestrian".into(),
        ..Default::default()
    }];
    let ds = Arc::new(ds);
    let gt_cols = Arc::new(ds.ground_truth());
    let det_cols = preds.to_engine().expect("to_engine");
    let mut native = DetectionEval::new(
        EvalMode::Coco.default_params(IouType::Bbox),
        EvalMode::Coco,
        Some(cats),
    )
    .expect("DetectionEval::new");
    native
        .update_columns(&gt_cols, det_cols)
        .expect("update_columns");
    let native_report = native.compute().expect("compute");

    let legacy_gt = Arc::new(ds.to_coco());
    let legacy_dt = legacy_gt
        .load_res_anns(preds.to_records())
        .expect("load_res_anns");
    let mut legacy = COCOeval::new(legacy_gt, legacy_dt, IouType::Bbox);
    legacy.evaluate().expect("evaluate");
    legacy.accumulate();
    legacy.summarize();
    let legacy_report = legacy.report().expect("report");

    assert_eq!(
        serde_json::to_value(&native_report).expect("native json"),
        serde_json::to_value(&legacy_report).expect("legacy json")
    );

    // Dataset serde round-trip keeps sequences intact.
    let json = serde_json::to_string(ds.as_ref()).expect("serialize dataset");
    let rt: Dataset = serde_json::from_str(&json).expect("deserialize dataset");
    assert_eq!(rt.sequences().len(), 2);
    assert_eq!(rt, *ds);
}

fn write_mot_fixture(root: &Path) {
    let gt_dir = root.join("gt");
    let tracker_dir = root.join("tracker/data");
    fs::create_dir_all(gt_dir.join("seq1/gt")).expect("mkdir seq1");
    fs::create_dir_all(gt_dir.join("seq2/gt")).expect("mkdir seq2");
    fs::create_dir_all(&tracker_dir).expect("mkdir tracker");

    fs::write(
        gt_dir.join("seq1/seqinfo.ini"),
        "[Sequence]\nname=seq1\nimWidth=640\nimHeight=480\nframeRate=25\nseqLength=2\n",
    )
    .expect("write seq1 ini");
    fs::write(
        gt_dir.join("seq2/seqinfo.ini"),
        "[Sequence]\nname=seq2\nimWidth=320\nimHeight=240\nframeRate=30\nseqLength=2\n",
    )
    .expect("write seq2 ini");

    // seq1: 1 active pedestrian on frame 1 (conf=1), 1 conf=0 distractor on frame 2.
    fs::write(
        gt_dir.join("seq1/gt/gt.txt"),
        "1,10,10,20,30,40,1,1,1.0\n2,11,5,5,10,10,0,1,0.5\n",
    )
    .expect("write seq1 gt");
    // seq2: empty gt.txt is valid for MOT sequences with zero annotations.
    fs::write(gt_dir.join("seq2/gt/gt.txt"), "").expect("write seq2 gt");

    fs::write(
        tracker_dir.join("seq1.txt"),
        "1,100,10,20,30,40,0.95,-1,-1,-1\n",
    )
    .expect("write seq1 pred");
    fs::write(tracker_dir.join("seq2.txt"), "").expect("write seq2 pred");

    fs::write(gt_dir.join("seqmap.txt"), "name\nseq1\nseq2\n").expect("write seqmap");
}

#[test]
fn io_loads_mot_and_mots_sequences_and_validates_errors() {
    let dir = temp_dir("io");
    write_mot_fixture(dir.path());
    let gt_dir = dir.path().join("gt");
    let seqmap = gt_dir.join("seqmap.txt");

    let gt = load_mot(&gt_dir, Some(&seqmap)).expect("load_mot");
    assert_eq!(gt.sequences().len(), 2);
    assert_eq!(gt.sequence("seq1").expect("seq1").frame_rate(), Some(25.0));
    assert_eq!(gt.sequence("seq1").expect("seq1").annotations().len(), 2);
    assert_eq!(gt.sequence("seq2").expect("seq2").annotations().len(), 0);
    assert_eq!(gt.annotations().track_ids(), Some(&[10, 11][..]));

    let preds = load_mot_predictions(&dir.path().join("tracker/data"), None, Some(&gt))
        .expect("load_mot_predictions");
    assert_eq!(preds.len(), 1);
    assert_eq!(preds.image_ids(), Some(&[1][..]));
    assert_eq!(preds.track_ids(), Some(&[100][..]));
    assert_eq!(preds.scores(), Some(&[0.95][..]));

    // Missing path returns Error::Io.
    assert!(matches!(
        load_mot(&dir.path().join("missing"), None),
        Err(Error::Io { .. })
    ));

    // Unknown sequence in seqmap pointing to missing disk folder returns Error::Io.
    let missing_seqmap = dir.path().join("missing_seqmap.txt");
    fs::write(&missing_seqmap, "name\nseq1\ndoes-not-exist\n").expect("write missing_seqmap");
    assert!(matches!(
        load_mot(&gt_dir, Some(&missing_seqmap)),
        Err(Error::Io { .. })
    ));

    // Duplicate sequence name in seqmap returns Error::InvalidInput.
    let dup_seqmap = dir.path().join("dup_seqmap.txt");
    fs::write(&dup_seqmap, "name\nseq1\nseq1\n").expect("write dup_seqmap");
    assert!(matches!(
        load_mot(&gt_dir, Some(&dup_seqmap)),
        Err(Error::InvalidInput(_))
    ));

    // Non-UTF-8 file returns Error::InvalidInput.
    let bad_utf8_dir = temp_dir("bad-utf8");
    fs::create_dir_all(bad_utf8_dir.path().join("s1/gt")).expect("mkdir s1");
    fs::write(bad_utf8_dir.path().join("s1/seqinfo.ini"), b"\xff\xfe").expect("write bad utf8");
    fs::write(bad_utf8_dir.path().join("s1/gt/gt.txt"), "").expect("write empty gt");
    assert!(matches!(
        load_mot(bad_utf8_dir.path(), None),
        Err(Error::InvalidInput(_))
    ));

    // MOTS fixture: 6 columns (frame, track_id, class_id, h, w, rle) + ignore row id=-1 and 10000.
    let mots_dir = temp_dir("mots");
    fs::create_dir_all(mots_dir.path().join("gt/mots1/gt")).expect("mkdir mots1 gt");
    fs::create_dir_all(mots_dir.path().join("pred")).expect("mkdir mots pred");
    fs::write(
        mots_dir.path().join("gt/mots1/seqinfo.ini"),
        "[Sequence]\nname=mots1\nimWidth=4\nimHeight=4\nseqLength=2\n",
    )
    .expect("write mots1 ini");
    let rle_ped = encode_rle_leb128(&[5, 2, 2, 2, 5]);
    let rle_ign = encode_rle_leb128(&[0, 1, 15]);
    fs::write(
        mots_dir.path().join("gt/mots1/gt/gt.txt"),
        format!("1 2001 2 4 4 {rle_ped}\n1 -1 10 4 4 {rle_ign}\n2 10000 10 4 4 {rle_ign}\n"),
    )
    .expect("write mots1 gt");
    fs::write(
        mots_dir.path().join("pred/mots1.txt"),
        format!("1 7 2 4 4 {rle_ped}\n"),
    )
    .expect("write mots1 pred");

    let mots_gt = load_mots(&mots_dir.path().join("gt"), None).expect("load_mots");
    let seq = mots_gt.sequence("mots1").expect("mots1 seq");
    assert_eq!(seq.annotations().len(), 3);
    assert!(mots_gt.annotations().masks().is_some());
    assert_eq!(mots_gt.annotations().crowd(), &[false, true, true]);
    assert_eq!(
        mots_gt.annotations().masks().expect("masks").to_bboxes()[0],
        [1.0, 1.0, 2.0, 2.0]
    );
    // Ignore row with id=-1 has missing=true on track_id; class 10 with id=10000 preserves 10000 and sets crowd=true.
    let tid_entry = mots_gt
        .annotations()
        .column(cols::TRACK_ID)
        .expect("track_id column");
    assert_eq!(
        tid_entry.missing.as_deref(),
        Some(&[false, true, false][..])
    );
    assert_eq!(
        mots_gt.annotations().track_ids(),
        Some(&[2001, 0, 10000][..])
    );

    let mots_preds = load_mots_predictions(&mots_dir.path().join("pred"), None, Some(&mots_gt))
        .expect("load_mots_predictions");
    assert_eq!(mots_preds.len(), 1);
    assert!(mots_preds.masks().is_some());
    assert_eq!(mots_preds.image_ids(), Some(&[1][..]));

    // Non-ignore negative track_id fails cleanly.
    let bad_mots = temp_dir("bad-mots");
    fs::create_dir_all(bad_mots.path().join("m1/gt")).expect("mkdir bad-mots");
    fs::write(
        bad_mots.path().join("m1/seqinfo.ini"),
        "[Sequence]\nname=m1\nimWidth=4\nimHeight=4\nseqLength=1\n",
    )
    .expect("write bad-mots ini");
    fs::write(
        bad_mots.path().join("m1/gt/gt.txt"),
        format!("1 -1 2 4 4 {rle_ped}\n"),
    )
    .expect("write bad-mots gt");
    assert!(matches!(
        load_mots(bad_mots.path(), None),
        Err(Error::InvalidInput(_))
    ));

    // Short / invalid RLE fails cleanly.
    let short_rle = encode_rle_leb128(&[4]);
    fs::write(
        bad_mots.path().join("m1/gt/gt.txt"),
        format!("1 1 2 4 4 {short_rle}\n"),
    )
    .expect("write short rle gt");
    assert!(matches!(
        load_mots(bad_mots.path(), None),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn masks_from_rle_strings_rejects_truncated_leb128_varints() {
    for (bad, size) in [
        ("03Q", (2, 2)),
        ("04P", (2, 2)),
        ("P", (1, 1)),
        ("P", (2, 2)),
    ] {
        let err = Masks::from_rle_strings(&[bad], &[size])
            .expect_err(&format!("expected truncated LEB128 error for {bad:?}"));
        match err {
            Error::InvalidInput(msg) => {
                assert!(
                    msg.contains("mask 0: invalid RLE: truncated LEB128 varint"),
                    "unexpected error for {bad:?}: {msg}"
                );
            }
            other => panic!("expected InvalidInput for {bad:?}, got {other:?}"),
        }
    }
}

#[test]
fn sequence_merge_classes_deduplicates_and_rejects_conflicts() {
    assert!(
        Sequence::merge_classes(&[])
            .expect("empty sequences")
            .is_empty()
    );

    let cat = |id: u64, name: &str| Category {
        id,
        name: name.to_owned(),
        ..Default::default()
    };
    let c1 = Classes::from_categories(vec![cat(2, "pedestrian"), cat(1, "car")]).expect("c1");
    let c2 = Classes::from_categories(vec![cat(1, "car"), cat(3, "bicycle")]).expect("c2");
    let s1 = Sequence::new("s1", 1, Annotations::default())
        .expect("s1")
        .with_classes(c1.clone());
    let s2 = Sequence::new("s2", 1, Annotations::default())
        .expect("s2")
        .with_classes(c2);
    let s_empty = Sequence::new("s3", 1, Annotations::default()).expect("s3");

    let same = Sequence::merge_classes(&[s1.clone(), s_empty.clone(), s1.clone()])
        .expect("identical classes");
    assert_eq!(same, c1);

    let merged = Sequence::merge_classes(&[s1.clone(), s_empty, s2]).expect("merge compatible");
    assert_eq!(merged.ids(), vec![2, 1, 3]);
    assert_eq!(merged.get(1).expect("car").name(), "car");
    assert_eq!(merged.get(2).expect("ped").name(), "pedestrian");
    assert_eq!(merged.get(3).expect("bike").name(), "bicycle");

    let c_conflict = Classes::from_categories(vec![cat(1, "person")]).expect("conflict");
    let s_conflict = Sequence::new("s_bad", 1, Annotations::default())
        .expect("s_bad")
        .with_classes(c_conflict);
    assert!(matches!(
        Sequence::merge_classes(&[s1, s_conflict]),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn io_rejects_path_traversal_in_seqmap() {
    let dir = temp_dir("seqmap-traversal");
    write_mot_fixture(dir.path());
    let gt_dir = dir.path().join("gt");
    let pred_dir = dir.path().join("tracker/data");

    for bad_name in ["../escape", "/abs/path", "sub/dir", ".", ".."] {
        let bad_seqmap = dir.path().join("bad_seqmap.txt");
        fs::write(&bad_seqmap, format!("name\n{bad_name}\n")).expect("write bad seqmap");

        assert!(
            matches!(
                load_mot(&gt_dir, Some(&bad_seqmap)),
                Err(Error::InvalidInput(_))
            ),
            "load_mot should reject {bad_name:?}"
        );
        assert!(
            matches!(
                load_mots(&gt_dir, Some(&bad_seqmap)),
                Err(Error::InvalidInput(_))
            ),
            "load_mots should reject {bad_name:?}"
        );
        assert!(
            matches!(
                load_mot_predictions(&pred_dir, Some(&bad_seqmap), None),
                Err(Error::InvalidInput(_))
            ),
            "load_mot_predictions should reject {bad_name:?}"
        );
        assert!(
            matches!(
                load_mots_predictions(&pred_dir, Some(&bad_seqmap), None),
                Err(Error::InvalidInput(_))
            ),
            "load_mots_predictions should reject {bad_name:?}"
        );
    }
}

#[test]
fn io_loads_mot_and_mots_predictions_with_seqmap() {
    // MOT predictions with seqmap (gt = None and gt = Some).
    let mot_dir = temp_dir("mot-pred-seqmap");
    write_mot_fixture(mot_dir.path());
    let gt_dir = mot_dir.path().join("gt");
    let pred_dir = mot_dir.path().join("tracker/data");

    // Put an active row in seq2.txt and an extra.txt that should be ignored when seqmap is given.
    fs::write(
        pred_dir.join("seq2.txt"),
        "1,200,15,25,35,45,0.8,-1,-1,-1\n",
    )
    .expect("write seq2 pred");
    fs::write(
        pred_dir.join("extra.txt"),
        "not,even,valid,rows,if,parsed\n",
    )
    .expect("write extra pred");

    let gt = load_mot(&gt_dir, Some(&gt_dir.join("seqmap.txt"))).expect("load_mot");
    let seqmap_seq2 = mot_dir.path().join("seqmap_seq2.txt");
    fs::write(&seqmap_seq2, "name\nseq2\n").expect("write seqmap_seq2");

    let preds_no_gt = load_mot_predictions(&pred_dir, Some(&seqmap_seq2), None)
        .expect("load_mot_predictions seqmap without gt");
    assert_eq!(preds_no_gt.len(), 1);
    assert_eq!(preds_no_gt.image_ids(), None);
    assert_eq!(preds_no_gt.sequence_ids(), None);
    assert_eq!(preds_no_gt.sequence_names(), Some(&["seq2".to_owned()][..]));
    assert_eq!(preds_no_gt.track_ids(), Some(&[200][..]));

    let preds_with_gt = load_mot_predictions(&pred_dir, Some(&seqmap_seq2), Some(&gt))
        .expect("load_mot_predictions seqmap with gt");
    assert_eq!(preds_with_gt.len(), 1);
    // seq1 has 2 frames (ids 1..=2), so seq2 frame 1 has image_id 3 and sequence_id 2.
    assert_eq!(preds_with_gt.image_ids(), Some(&[3][..]));
    assert_eq!(preds_with_gt.sequence_ids(), Some(&[2][..]));

    // Seqmap naming a sequence absent from gt fails with Error::InvalidInput.
    let seqmap_unknown = mot_dir.path().join("seqmap_unknown.txt");
    fs::write(&seqmap_unknown, "name\nseq1\nunknown_seq\n").expect("write seqmap_unknown");
    assert!(matches!(
        load_mot_predictions(&pred_dir, Some(&seqmap_unknown), Some(&gt)),
        Err(Error::InvalidInput(_))
    ));

    // Seqmap naming a missing prediction file (gt = None) fails with Error::Io.
    assert!(matches!(
        load_mot_predictions(&pred_dir, Some(&seqmap_unknown), None),
        Err(Error::Io { .. })
    ));

    // MOTS predictions with seqmap (gt = None and gt = Some).
    let mots_dir = temp_dir("mots-pred-seqmap");
    fs::create_dir_all(mots_dir.path().join("gt/mots1/gt")).expect("mkdir mots1 gt");
    fs::create_dir_all(mots_dir.path().join("gt/mots2/gt")).expect("mkdir mots2 gt");
    fs::create_dir_all(mots_dir.path().join("pred")).expect("mkdir mots pred");
    fs::write(
        mots_dir.path().join("gt/mots1/seqinfo.ini"),
        "[Sequence]\nname=mots1\nimWidth=4\nimHeight=4\nseqLength=2\n",
    )
    .expect("write mots1 ini");
    fs::write(
        mots_dir.path().join("gt/mots2/seqinfo.ini"),
        "[Sequence]\nname=mots2\nimWidth=4\nimHeight=4\nseqLength=2\n",
    )
    .expect("write mots2 ini");

    let rle_ped = encode_rle_leb128(&[5, 2, 2, 2, 5]);
    fs::write(
        mots_dir.path().join("gt/mots1/gt/gt.txt"),
        format!("1 10 2 4 4 {rle_ped}\n"),
    )
    .expect("write mots1 gt");
    fs::write(
        mots_dir.path().join("gt/mots2/gt/gt.txt"),
        format!("1 20 2 4 4 {rle_ped}\n"),
    )
    .expect("write mots2 gt");

    let mots_pred_dir = mots_dir.path().join("pred");
    fs::write(
        mots_pred_dir.join("mots1.txt"),
        format!("1 7 2 4 4 {rle_ped}\n"),
    )
    .expect("write mots1 pred");
    fs::write(
        mots_pred_dir.join("mots2.txt"),
        format!("2 8 2 4 4 {rle_ped}\n"),
    )
    .expect("write mots2 pred");
    fs::write(mots_pred_dir.join("extra.txt"), "bad line\n").expect("write extra mots pred");

    let mots_gt = load_mots(&mots_dir.path().join("gt"), None).expect("load_mots");
    let mots_seqmap2 = mots_dir.path().join("seqmap_mots2.txt");
    fs::write(&mots_seqmap2, "name\nmots2\n").expect("write seqmap_mots2");

    let mots_no_gt = load_mots_predictions(&mots_pred_dir, Some(&mots_seqmap2), None)
        .expect("load_mots_predictions seqmap without gt");
    assert_eq!(mots_no_gt.len(), 1);
    assert_eq!(mots_no_gt.image_ids(), None);
    assert_eq!(mots_no_gt.sequence_ids(), None);
    assert_eq!(mots_no_gt.sequence_names(), Some(&["mots2".to_owned()][..]));
    assert_eq!(mots_no_gt.track_ids(), Some(&[8][..]));

    let mots_with_gt = load_mots_predictions(&mots_pred_dir, Some(&mots_seqmap2), Some(&mots_gt))
        .expect("load_mots_predictions seqmap with gt");
    assert_eq!(mots_with_gt.len(), 1);
    // mots1 has 2 frames (ids 1..=2), so mots2 frame 2 has image_id 4 and sequence_id 2.
    assert_eq!(mots_with_gt.image_ids(), Some(&[4][..]));
    assert_eq!(mots_with_gt.sequence_ids(), Some(&[2][..]));

    let mots_unknown = mots_dir.path().join("seqmap_unknown.txt");
    fs::write(&mots_unknown, "name\nmots1\nmissing_mots\n").expect("write mots unknown");
    assert!(matches!(
        load_mots_predictions(&mots_pred_dir, Some(&mots_unknown), Some(&mots_gt)),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_mots_predictions(&mots_pred_dir, Some(&mots_unknown), None),
        Err(Error::Io { .. })
    ));
}

#[test]
fn load_mot_handles_mixed_six_and_eight_column_sequences() {
    let dir = temp_dir("mixed-mot");
    fs::create_dir_all(dir.path().join("s1/gt")).expect("s1");
    fs::create_dir_all(dir.path().join("s2/gt")).expect("s2");
    fs::write(
        dir.path().join("s1/seqinfo.ini"),
        "[Sequence]\nseqLength=1\n",
    )
    .expect("ini1");
    fs::write(
        dir.path().join("s2/seqinfo.ini"),
        "[Sequence]\nseqLength=1\n",
    )
    .expect("ini2");
    fs::write(dir.path().join("s1/gt/gt.txt"), "1,1,0,0,10,10\n").expect("gt1");
    fs::write(dir.path().join("s2/gt/gt.txt"), "1,2,0,0,10,10,1,1,1\n").expect("gt2");
    let ds = load_mot(dir.path(), None).expect("load_mot mixed cols");
    assert_eq!(ds.sequences().len(), 2);
    assert_eq!(ds.annotations().len(), 2);
}

#[test]
fn loaders_reject_ids_above_i64_max() {
    let dir = temp_dir("big-id-mots");
    fs::create_dir_all(dir.path().join("s1/gt")).expect("s1");
    fs::write(
        dir.path().join("s1/seqinfo.ini"),
        "[Sequence]\nseqLength=1\n",
    )
    .expect("ini");
    let rle = encode_rle_leb128(&[4]);
    let big = (i64::MAX as u64) + 1;
    fs::write(
        dir.path().join("s1/gt/gt.txt"),
        format!("1 1 {big} 2 2 {rle}\n"),
    )
    .expect("gt");
    assert!(matches!(
        load_mots(dir.path(), None),
        Err(Error::InvalidInput(ref m)) if m.contains("i64::MAX")
    ));
}

#[test]
fn track_id_at_preserves_missing_ignore_row_and_deserializers_validate() {
    use hotcoco::data::{Dataset, Sequence};

    let dir = temp_dir("mots-missing-tid");
    fs::create_dir_all(dir.path().join("m1/gt")).expect("mkdir");
    fs::write(
        dir.path().join("m1/seqinfo.ini"),
        "[Sequence]\nname=m1\nimWidth=2\nimHeight=2\nseqLength=1\n",
    )
    .expect("ini");
    let rle_fg = encode_rle_leb128(&[0, 1, 3]);
    let rle_ign = encode_rle_leb128(&[3, 1]);
    fs::write(
        dir.path().join("m1/gt/gt.txt"),
        format!("1 7 2 2 2 {rle_fg}\n1 -1 10 2 2 {rle_ign}\n"),
    )
    .expect("gt");
    let ds = load_mots(dir.path(), None).expect("load_mots");
    let seq = ds.sequences()[0].clone();
    assert_eq!(seq.annotations().track_id_at(0), Some(7));
    assert_eq!(seq.annotations().track_id_at(1), None);

    // Deserializing Sequence with frame_id == 0 must fail cleanly instead of underflowing.
    let mut raw = serde_json::to_value(&seq).expect("serialize seq");
    raw["annotations"]["extra_columns"]["frame_id"]["data"]["U64"][0] = serde_json::json!(0);
    assert!(serde_json::from_value::<Sequence>(raw).is_err());

    // Deserializing Dataset with duplicate sequence names must fail cleanly.
    let mut ds_json = serde_json::to_value(&ds).expect("serialize ds");
    let dup = ds_json["sequences"][0].clone();
    ds_json["sequences"].as_array_mut().expect("seqs").push(dup);
    assert!(serde_json::from_value::<Dataset>(ds_json).is_err());
}
