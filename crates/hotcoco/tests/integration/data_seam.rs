use std::fs;
use std::path::Path;
use std::sync::Arc;

use hotcoco::data::{
    Annotations, ChildTable, Classes, ColumnData, ColumnEntry, ColumnStore, ColumnTable, Dataset,
    GroupIndex, Masks, ObjectColumns, ObjectFilter, Predictions, Sequence, cols,
};
use hotcoco::error::Error;
use hotcoco::io::{
    load_mot, load_mot_predictions, load_mots, load_mots_predictions, load_tao,
    load_tao_predictions,
};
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

#[test]
fn sequence_federated_metadata_round_trips_and_compares() {
    let anns = Annotations::default();
    let base = Sequence::new("vid-1", 2, anns.clone()).expect("seq");
    assert_eq!(base.neg_category_ids(), [0u64; 0]);
    assert_eq!(base.not_exhaustive_category_ids(), [0u64; 0]);

    let fed = base
        .clone()
        .with_neg_category_ids(vec![3, 7])
        .with_not_exhaustive_category_ids(vec![2]);
    assert_eq!(fed.neg_category_ids(), &[3, 7]);
    assert_eq!(fed.not_exhaustive_category_ids(), &[2]);
    assert_ne!(base, fed);

    // Serde round-trip preserves federated lists.
    let json = serde_json::to_value(&fed).expect("serialize fed seq");
    let back: Sequence = serde_json::from_value(json.clone()).expect("deserialize fed seq");
    assert_eq!(back, fed);
    assert_eq!(back.neg_category_ids(), &[3, 7]);
    assert_eq!(back.not_exhaustive_category_ids(), &[2]);

    // Older serialized JSON omitting federated keys defaults to empty vecs.
    let mut legacy = json;
    let obj = legacy.as_object_mut().expect("seq object");
    obj.remove("neg_category_ids");
    obj.remove("not_exhaustive_category_ids");
    let legacy_back: Sequence = serde_json::from_value(legacy).expect("deserialize legacy seq");
    assert_eq!(legacy_back.neg_category_ids(), [0u64; 0]);
    assert_eq!(legacy_back.not_exhaustive_category_ids(), [0u64; 0]);
}

#[test]
fn load_tao_box_preserves_ids_order_federated_meta_and_frequencies() {
    let dir = temp_dir("tao-box");
    let gt_path = dir.path().join("tao_gt.json");
    let payload = serde_json::json!({
        "videos": [
            {
                "id": 100,
                "name": "city/walk",
                "width": 640,
                "height": 480,
                "frame_rate": 10.0,
                "neg_category_ids": [3],
                "not_exhaustive_category_ids": [2]
            },
            {
                "id": 200,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [1]
            }
        ],
        "images": [
            // Out of frame_index order on purpose.
            {"id": 5002, "video_id": 100, "file_name": "f2.jpg", "width": 640, "height": 480, "frame_index": 5},
            {"id": 5001, "video_id": 100, "file_name": "f1.jpg", "width": 640, "height": 480, "frame_index": 1},
            // No frame_index: falls back to id order.
            {"id": 9002, "video_id": 200, "file_name": "g2.jpg", "width": 320, "height": 240},
            {"id": 9001, "video_id": 200, "file_name": "g1.jpg", "width": 320, "height": 240}
        ],
        "tracks": [
            {"id": 11, "video_id": 100, "category_id": 1},
            {"id": 22, "video_id": 200, "category_id": 2}
        ],
        "categories": [
            {"id": 1, "name": "person", "frequency": "f"},
            {"id": 2, "name": "cat", "frequency": "c"},
            {"id": 3, "name": "lynx", "frequency": "r"}
        ],
        "annotations": [
            {"id": 1, "image_id": 5001, "video_id": 100, "category_id": 1, "track_id": 11, "bbox": [10.0, 20.0, 30.0, 40.0], "area": 1200.0},
            {"id": 2, "image_id": 5002, "video_id": 100, "category_id": 1, "track_id": 11, "bbox": [12.0, 20.0, 30.0, 40.0]},
            // Whole float ID spelling accepted via id_from_f64.
            {"id": 3.0, "image_id": 9001.0, "category_id": 2.0, "track_id": 22.0, "bbox": [0.0, 0.0, 10.0, 10.0], "iscrowd": 0}
        ]
    });
    fs::write(&gt_path, serde_json::to_string(&payload).expect("json")).expect("write gt");

    let ds = load_tao(&gt_path).expect("load_tao box");
    assert_eq!(ds.sequences().len(), 2);
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.annotations().len(), 3);

    // Real video IDs and fallback video name.
    let s1 = &ds.sequences()[0];
    let s2 = &ds.sequences()[1];
    assert_eq!(s1.id(), 100);
    assert_eq!(s1.name(), "city/walk");
    assert_eq!(s1.neg_category_ids(), &[3]);
    assert_eq!(s1.not_exhaustive_category_ids(), &[2]);
    assert_eq!(s1.frame_rate(), Some(10.0));
    assert_eq!(
        s1.frames()
            .iter()
            .map(hotcoco::data::Image::id)
            .collect::<Vec<_>>(),
        vec![5001, 5002]
    );
    assert_eq!(s1.annotations().frame_ids(), Some(&[1u64, 2][..]));

    assert_eq!(s2.id(), 200);
    assert_eq!(s2.name(), "200");
    assert_eq!(s2.not_exhaustive_category_ids(), &[1]);
    assert_eq!(
        s2.frames()
            .iter()
            .map(hotcoco::data::Image::id)
            .collect::<Vec<_>>(),
        vec![9001, 9002]
    );
    assert_eq!(s2.annotations().frame_ids(), Some(&[1u64][..]));

    // Real image IDs preserved on Dataset annotations.
    assert_eq!(
        ds.annotations().image_ids(),
        Some(&[5001u64, 5002, 9001][..])
    );
    assert_eq!(
        ds.annotations().sequence_ids(),
        Some(&[100u64, 100, 200][..])
    );

    // Category frequency buckets preserved.
    assert_eq!(ds.classes().get(1).and_then(|c| c.frequency()), Some("f"));
    assert_eq!(ds.classes().get(2).and_then(|c| c.frequency()), Some("c"));
    assert_eq!(ds.classes().get(3).and_then(|c| c.frequency()), Some("r"));

    // Filter preserves sequence federated metadata.
    let filtered = ds.filter(&ObjectFilter::new().labels([2]));
    assert_eq!(
        filtered
            .sequence("city/walk")
            .expect("s1")
            .neg_category_ids(),
        &[3]
    );
    assert_eq!(
        filtered
            .sequence("200")
            .expect("s2")
            .not_exhaustive_category_ids(),
        &[1]
    );

    // Serde round-trip preserves real image IDs and sequence IDs.
    let round: Dataset =
        serde_json::from_value(serde_json::to_value(&ds).expect("ser")).expect("de");
    assert_eq!(round, ds);

    // Predictions with and without gt.
    let pred_path = dir.path().join("tao_pred.json");
    let preds_json = serde_json::json!([
        {"image_id": 5002, "video_id": 100, "category_id": 1, "track_id": 7, "score": 0.9, "bbox": [11.0, 20.0, 30.0, 40.0]},
        {"image_id": 9001, "category_id": 2, "track_id": 8, "score": 0.5, "bbox": [1.0, 1.0, 8.0, 8.0]}
    ]);
    fs::write(
        &pred_path,
        serde_json::to_string(&preds_json).expect("json"),
    )
    .expect("write pred");

    let p_no_gt = load_tao_predictions(&pred_path, None).expect("pred without gt");
    assert_eq!(p_no_gt.len(), 2);
    assert_eq!(p_no_gt.image_ids(), Some(&[5002u64, 9001][..]));
    assert_eq!(p_no_gt.sequence_ids(), None);
    assert_eq!(p_no_gt.frame_ids(), None);

    let p_with_gt = load_tao_predictions(&pred_path, Some(&ds)).expect("pred with gt");
    assert_eq!(p_with_gt.sequence_ids(), Some(&[100u64, 200][..]));
    assert_eq!(
        p_with_gt.sequence_names(),
        Some(&["city/walk".to_owned(), "200".to_owned()][..])
    );
    assert_eq!(p_with_gt.frame_ids(), Some(&[2u64, 1][..]));
    assert_eq!(p_with_gt.track_ids(), Some(&[7u64, 8][..]));

    // Mismatched video_id rejected.
    let bad_vid_path = dir.path().join("bad_vid.json");
    fs::write(
        &bad_vid_path,
        r#"[{"image_id": 5002, "video_id": 200, "category_id": 1, "track_id": 7, "score": 0.9, "bbox": [0, 0, 1, 1]}]"#,
    )
    .expect("write bad vid");
    assert!(matches!(
        load_tao_predictions(&bad_vid_path, Some(&ds)),
        Err(Error::InvalidInput(_))
    ));

    // Unknown image_id rejected.
    let bad_img_path = dir.path().join("bad_img.json");
    fs::write(
        &bad_img_path,
        r#"[{"image_id": 99999, "category_id": 1, "track_id": 7, "score": 0.9, "bbox": [0, 0, 1, 1]}]"#,
    )
    .expect("write bad img");
    assert!(matches!(
        load_tao_predictions(&bad_img_path, Some(&ds)),
        Err(Error::InvalidInput(_))
    ));

    // Empty predictions list works.
    let empty_path = dir.path().join("empty.json");
    fs::write(&empty_path, "[]").expect("write empty");
    let empty = load_tao_predictions(&empty_path, Some(&ds)).expect("empty preds");
    assert!(empty.is_empty());
}

#[test]
fn load_tao_burst_masks_rle_and_polygons_mixed_across_videos() {
    let dir = temp_dir("tao-burst");
    let rle_box = encode_rle_leb128(&[5, 2, 2, 2, 5]);
    let gt_path = dir.path().join("burst_gt.json");
    let payload = serde_json::json!({
        "videos": [
            {"id": 10, "name": "v1", "width": 4, "height": 4},
            {"id": 20, "name": "v2", "width": 4, "height": 4}
        ],
        "images": [
            {"id": 101, "video_id": 10, "file_name": "a.png", "width": 4, "height": 4},
            {"id": 201, "video_id": 20, "file_name": "b.png", "width": 4, "height": 4}
        ],
        "categories": [{"id": 1, "name": "cat", "frequency": "r"}],
        "annotations": [
            // Compressed RLE with bbox.
            {"id": 1, "image_id": 101, "category_id": 1, "track_id": 1, "bbox": [1.0, 1.0, 2.0, 2.0], "segmentation": {"size": [4, 4], "counts": rle_box}},
            // Uncompressed RLE without bbox, crowd without track_id.
            {"id": 2, "image_id": 101, "category_id": 1, "iscrowd": 1, "segmentation": {"size": [4, 4], "counts": [5, 2, 2, 2, 5]}},
            // Polygon in video 2, plus a bbox-only row in video 2.
            {"id": 3, "image_id": 201, "category_id": 1, "track_id": 2, "segmentation": [[1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0]]},
            {"id": 4, "image_id": 201, "category_id": 1, "track_id": 3, "bbox": [0.0, 0.0, 1.0, 1.0]}
        ]
    });
    fs::write(&gt_path, serde_json::to_string(&payload).expect("json")).expect("write burst gt");

    let ds = load_tao(&gt_path).expect("load_tao burst");
    assert_eq!(ds.annotations().len(), 4);
    let masks = ds.annotations().masks().expect("masks column");
    assert_eq!(masks.len(), 4);
    assert_eq!(
        ds.annotations().mask_missing(),
        Some(&[false, false, false, true][..])
    );
    assert_eq!(ds.annotations().track_id_at(0), Some(1));
    assert_eq!(ds.annotations().track_id_at(1), None);

    let pred_path = dir.path().join("burst_pred.json");
    let pred_json = serde_json::json!([
        {"image_id": 101, "category_id": 1, "track_id": 1, "score": 0.8, "segmentation": {"size": [4, 4], "counts": rle_box}},
        {"image_id": 201, "category_id": 1, "track_id": 2, "score": 0.7, "segmentation": [[1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0]]}
    ]);
    fs::write(&pred_path, serde_json::to_string(&pred_json).expect("json")).expect("write pred");
    let preds = load_tao_predictions(&pred_path, Some(&ds)).expect("burst preds");
    assert_eq!(preds.masks().expect("pred masks").len(), 2);
    assert_eq!(preds.sequence_ids(), Some(&[10u64, 20][..]));
}

#[test]
fn load_tao_validation_errors_preserve_error_kinds() {
    let dir = temp_dir("tao-errors");

    // Missing file -> Error::Io(NotFound).
    let missing = dir.path().join("does_not_exist.json");
    assert!(matches!(
        load_tao(&missing),
        Err(Error::Io(ref source)) if source.kind() == std::io::ErrorKind::NotFound
    ));
    assert!(matches!(
        load_tao_predictions(&missing, None),
        Err(Error::Io(ref source)) if source.kind() == std::io::ErrorKind::NotFound
    ));

    let write = |name: &str, content: &str| {
        let p = dir.path().join(name);
        fs::write(&p, content).expect("write fixture");
        p
    };

    // Malformed JSON -> Error::Json.
    assert!(matches!(
        load_tao(&write("bad.json", "{not json")),
        Err(Error::Json(_))
    ));

    // Missing required top-level key.
    assert!(matches!(
        load_tao(&write(
            "no_videos.json",
            r#"{"images":[],"annotations":[],"categories":[]}"#
        )),
        Err(Error::Json(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "no_cats.json",
            r#"{"videos":[],"images":[],"annotations":[]}"#
        )),
        Err(Error::Json(_))
    ));

    // Duplicate video / image / category / track IDs.
    assert!(matches!(
        load_tao(&write(
            "dup_vid.json",
            r#"{"videos":[{"id":1},{"id":1}],"images":[],"annotations":[],"categories":[]}"#
        )),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "dup_img.json",
            r#"{"videos":[{"id":1}],"images":[{"id":5,"video_id":1},{"id":5,"video_id":1}],"annotations":[],"categories":[]}"#
        )),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "dup_cat.json",
            r#"{"videos":[],"images":[],"annotations":[],"categories":[{"id":1,"name":"a"},{"id":1,"name":"b"}]}"#
        )),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "dup_track.json",
            r#"{"videos":[{"id":1}],"images":[],"tracks":[{"id":9},{"id":9}],"annotations":[],"categories":[]}"#
        )),
        Err(Error::InvalidInput(_))
    ));

    // Unknown references.
    assert!(matches!(
        load_tao(&write(
            "unk_vid.json",
            r#"{"videos":[{"id":1}],"images":[{"id":2,"video_id":99}],"annotations":[],"categories":[]}"#
        )),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "unk_img.json",
            r#"{"videos":[{"id":1}],"images":[{"id":2,"video_id":1}],"annotations":[{"image_id":99,"category_id":1,"track_id":1}],"categories":[{"id":1,"name":"a"}]}"#
        )),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        load_tao(&write(
            "unk_cat.json",
            r#"{"videos":[{"id":1}],"images":[{"id":2,"video_id":1}],"annotations":[{"image_id":2,"category_id":99,"track_id":1}],"categories":[{"id":1,"name":"a"}]}"#
        )),
        Err(Error::InvalidInput(_))
    ));

    // Invalid mask RLE size mismatch.
    let rle_4x4 = encode_rle_leb128(&[16]);
    assert!(matches!(
        load_tao(&write(
            "bad_mask.json",
            &format!(
                r#"{{"videos":[{{"id":1}}],"images":[{{"id":2,"video_id":1,"width":4,"height":4}}],"annotations":[{{"image_id":2,"category_id":1,"track_id":1,"segmentation":{{"size":[5,5],"counts":"{rle_4x4}"}}}}],"categories":[{{"id":1,"name":"a"}}]}}"#
            )
        )),
        Err(Error::InvalidInput(_))
    ));

    // Prediction missing both bbox and segmentation.
    assert!(matches!(
        load_tao_predictions(
            &write(
                "no_geom.json",
                r#"[{"image_id": 1, "category_id": 1, "track_id": 1, "score": 0.5}]"#
            ),
            None
        ),
        Err(Error::InvalidInput(_))
    ));

    // Duplicate image ID across sequences refused by Dataset::from_numbered_sequences.
    let s1 = Sequence::new("a", 2, Annotations::default()).expect("s1");
    let s2 = Sequence::new("b", 2, Annotations::default()).expect("s2");
    assert!(Dataset::from_sequences(Classes::default(), vec![s1.clone(), s2.clone()]).is_ok());
    // Verify via serde Deserialize (which calls from_numbered_sequences directly).
    let ds = Dataset::from_sequences(Classes::default(), vec![s1, s2]).expect("ds");
    let mut raw = serde_json::to_value(&ds).expect("ser");
    raw["sequences"][1]["frames"][0]["id"] = serde_json::json!(1);
    assert!(serde_json::from_value::<Dataset>(raw).is_err());

    // Duplicate sequence id across sequences with distinct names refused.
    let mut raw_sid = serde_json::to_value(&ds).expect("ser");
    raw_sid["sequences"][1]["id"] = serde_json::json!(1);
    assert!(serde_json::from_value::<Dataset>(raw_sid).is_err());

    // Polygon segmentation with dims only on video (omitted on images) uses
    // the video's positive dimensions in both load_tao and load_tao_predictions.
    let gt_poly = load_tao(&write(
        "tao_vid_dims_poly.json",
        r#"{
            "videos": [{"id": 10, "name": "v_poly", "width": 10, "height": 8}],
            "images": [{"id": 100, "video_id": 10, "frame_index": 0}],
            "annotations": [{
                "id": 1, "image_id": 100, "category_id": 1, "track_id": 1,
                "segmentation": [[1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]]
            }],
            "categories": [{"id": 1, "name": "cat"}]
        }"#,
    ))
    .expect("load_tao video-level dims");
    assert_eq!(
        gt_poly.annotations().masks().expect("gt masks").sizes(),
        vec![(8, 10)]
    );
    let pred_poly = load_tao_predictions(
        &write(
            "tao_vid_dims_poly_pred.json",
            r#"[{
                "image_id": 100, "category_id": 1, "track_id": 1, "score": 0.9,
                "segmentation": [[1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0]]
            }]"#,
        ),
        Some(&gt_poly),
    )
    .expect("load_tao_predictions video-level dims");
    assert_eq!(
        pred_poly.masks().expect("pred masks").sizes(),
        vec![(8, 10)]
    );
}
