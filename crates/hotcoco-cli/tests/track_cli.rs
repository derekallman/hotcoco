use std::path::{Path, PathBuf};
use std::process::Command;

use hotcoco::{EvalReport, Provenance, mask};

fn coco_eval_cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_coco-eval"))
}

fn write_mot_dirs(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let gt_dir = root.join("mot_gt");
    let pred_dir = root.join("mot_pred");
    std::fs::create_dir_all(gt_dir.join("seq1/gt")).expect("mkdir mot gt");
    std::fs::create_dir_all(&pred_dir).expect("mkdir mot pred");
    std::fs::write(
        gt_dir.join("seq1/seqinfo.ini"),
        "[Sequence]\nname=seq1\nseqLength=2\n",
    )
    .expect("write seqinfo");
    std::fs::write(
        gt_dir.join("seq1/gt/gt.txt"),
        "1,1,0,0,10,10,1,1,1\n2,1,0,0,10,10,1,1,1\n",
    )
    .expect("write gt");
    std::fs::write(
        pred_dir.join("seq1.txt"),
        "1,10,0,0,10,10,0.9\n2,10,0,0,10,10,0.8\n",
    )
    .expect("write pred");
    let seqmap = root.join("seqmap.txt");
    std::fs::write(&seqmap, "name\nseq1\n").expect("write seqmap");
    (gt_dir, pred_dir, seqmap)
}

fn write_mots_dirs(root: &Path) -> (PathBuf, PathBuf) {
    let mut pixels = vec![0u8; 8 * 8];
    for col in 1..5 {
        for row in 1..5 {
            pixels[col * 8 + row] = 1;
        }
    }
    let rle = mask::rle_to_string(&mask::encode(&pixels, 8, 8).expect("encode mask"));

    let gt_dir = root.join("mots_gt");
    let pred_dir = root.join("mots_pred");
    std::fs::create_dir_all(gt_dir.join("seq1/gt")).expect("mkdir mots gt");
    std::fs::create_dir_all(&pred_dir).expect("mkdir mots pred");
    std::fs::write(
        gt_dir.join("seq1/seqinfo.ini"),
        "[Sequence]\nname=seq1\nseqLength=1\n",
    )
    .expect("write seqinfo");
    std::fs::write(gt_dir.join("seq1/gt/gt.txt"), format!("1 1 2 8 8 {rle}\n")).expect("write gt");
    std::fs::write(pred_dir.join("seq1.txt"), format!("1 5 2 8 8 {rle}\n")).expect("write pred");
    (gt_dir, pred_dir)
}

fn write_tao_files(root: &Path) -> (PathBuf, PathBuf) {
    let gt = root.join("tao_gt.json");
    let pred = root.join("tao_pred.json");
    std::fs::write(
        &gt,
        r#"{
  "videos": [{"id": 1, "name": "v1", "neg_category_ids": [], "not_exhaustive_category_ids": []}],
  "images": [{"id": 11, "video_id": 1, "frame_index": 0, "width": 20, "height": 20}],
  "categories": [
    {"id": 1, "name": "car", "frequency": "r"},
    {"id": 2, "name": "bus", "frequency": "c"}
  ],
  "annotations": [
    {"id": 1, "image_id": 11, "video_id": 1, "category_id": 1, "track_id": 1, "bbox": [0, 0, 10, 10]},
    {"id": 2, "image_id": 11, "video_id": 1, "category_id": 2, "track_id": 2, "bbox": [10, 10, 8, 8]}
  ]
}"#,
    )
    .expect("write tao gt");
    std::fs::write(
        &pred,
        r#"[
  {"image_id": 11, "video_id": 1, "category_id": 1, "track_id": 5, "score": 0.9, "bbox": [0, 0, 10, 10]},
  {"image_id": 11, "video_id": 1, "category_id": 2, "track_id": 6, "score": 0.8, "bbox": [10, 10, 8, 8]}
]"#,
    )
    .expect("write tao pred");
    (gt, pred)
}

fn write_ytvis_files(root: &Path) -> (PathBuf, PathBuf) {
    let mut pixels = vec![0u8; 16 * 16];
    for col in 2..10 {
        for row in 2..10 {
            pixels[col * 16 + row] = 1;
        }
    }
    let rle = mask::rle_to_string(&mask::encode(&pixels, 16, 16).expect("encode ytvis mask"));

    let gt = root.join("ytvis_gt.json");
    let pred = root.join("ytvis_pred.json");
    std::fs::write(
        &gt,
        format!(
            r#"{{
  "videos": [{{"id": 1, "width": 16, "height": 16, "file_names": ["v1/0.jpg", "v1/1.jpg"]}}],
  "categories": [{{"id": 1, "name": "cat"}}],
  "annotations": [
    {{
      "id": 1,
      "video_id": 1,
      "category_id": 1,
      "iscrowd": 0,
      "bboxes": [[2, 2, 8, 8], [2, 2, 8, 8]],
      "areas": [64.0, 64.0],
      "segmentations": [
        {{"size": [16, 16], "counts": "{rle}"}},
        {{"size": [16, 16], "counts": "{rle}"}}
      ]
    }}
  ]
}}"#
        ),
    )
    .expect("write ytvis gt");
    std::fs::write(
        &pred,
        format!(
            r#"[
  {{
    "video_id": 1,
    "category_id": 1,
    "score": 0.95,
    "bboxes": [[2, 2, 8, 8], [2, 2, 8, 8]],
    "segmentations": [
      {{"size": [16, 16], "counts": "{rle}"}},
      {{"size": [16, 16], "counts": "{rle}"}}
    ]
  }}
]"#
        ),
    )
    .expect("write ytvis pred");
    (gt, pred)
}

#[test]
fn track_cli_mot_seqmap_and_output() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (gt_dir, pred_dir, seqmap) = write_mot_dirs(dir.path());
    let out_json = dir.path().join("mot_report.json");

    let output = coco_eval_cmd()
        .args(["track", "--benchmark", "MOT", "--gt"])
        .arg(&gt_dir)
        .arg("--pred")
        .arg(&pred_dir)
        .arg("--seqmap")
        .arg(&seqmap)
        .args([
            "--clear-threshold",
            "0.5",
            "--identity-threshold",
            "0.5",
            "-o",
        ])
        .arg(&out_json)
        .output()
        .expect("run coco-eval track MOT");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("HOTA"), "stdout missing HOTA: {stdout}");
    assert!(
        stdout.contains("stats: ["),
        "stdout missing stats: {stdout}"
    );

    let report = EvalReport::load(&out_json).expect("load mot report");
    assert_eq!(report.task, "tracking");
    assert_eq!(report.provenance, Provenance::ParityVerified);
    assert_eq!(report.params["benchmark"], "MOT17");
    assert_eq!(report.metric("HOTA"), Some(1.0));
}

#[test]
fn track_cli_mots_and_output() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (gt_dir, pred_dir) = write_mots_dirs(dir.path());
    let out_json = dir.path().join("mots_report.json");

    let output = coco_eval_cmd()
        .args(["track", "--benchmark", "mots", "--gt"])
        .arg(&gt_dir)
        .arg("--pred")
        .arg(&pred_dir)
        .args(["--geometry", "segm", "--output"])
        .arg(&out_json)
        .output()
        .expect("run coco-eval track MOTS");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("HOTA"), "stdout missing HOTA: {stdout}");
    assert!(
        stdout.contains("stats: ["),
        "stdout missing stats: {stdout}"
    );

    let report = EvalReport::load(&out_json).expect("load mots report");
    assert_eq!(report.task, "tracking");
    assert_eq!(report.provenance, Provenance::ParityVerified);
    assert_eq!(report.params["geometry"], "mask");
    assert_eq!(report.metric("HOTA"), Some(1.0));
}

#[test]
fn track_cli_tao_multiclass_and_output() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (gt, pred) = write_tao_files(dir.path());
    let out_json = dir.path().join("tao_report.json");

    let output = coco_eval_cmd()
        .args(["track", "--benchmark", "TAO", "--gt"])
        .arg(&gt)
        .arg("--pred")
        .arg(&pred)
        .args(["--geometry", "box", "-o"])
        .arg(&out_json)
        .output()
        .expect("run coco-eval track TAO");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("HOTA"), "stdout missing HOTA: {stdout}");
    assert!(
        stdout.contains("TrackAP"),
        "stdout missing TrackAP: {stdout}"
    );
    assert!(
        !stdout.contains("stats: ["),
        "multi-class TAO should omit single-class stats line: {stdout}"
    );

    let report = EvalReport::load(&out_json).expect("load tao report");
    assert_eq!(report.task, "tracking");
    assert_eq!(report.provenance, Provenance::ParityVerified);
    assert!((report.metric("TrackAP50").expect("TrackAP50") - 1.0).abs() < 1e-12);
    assert!(report.metrics.contains_key("TrackAPr"));
}

#[test]
fn track_cli_ytvis_mask_and_bbox_and_output() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (gt, pred) = write_ytvis_files(dir.path());
    let out_mask = dir.path().join("ytvis_mask.json");
    let out_box = dir.path().join("ytvis_box.json");

    // Default geometry (mask)
    let mask_out = coco_eval_cmd()
        .args(["track", "--benchmark", "YouTubeVIS", "--gt"])
        .arg(&gt)
        .arg("--pred")
        .arg(&pred)
        .arg("-o")
        .arg(&out_mask)
        .output()
        .expect("run coco-eval track YouTubeVIS mask");

    assert!(
        mask_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&mask_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&mask_out.stdout);
    assert!(
        stdout.contains("TrackAP"),
        "stdout missing TrackAP: {stdout}"
    );
    assert!(
        stdout.contains("TrackAR10"),
        "stdout missing TrackAR10: {stdout}"
    );
    assert!(
        stdout.contains("stats: ["),
        "stdout missing stats: {stdout}"
    );

    let report_mask = EvalReport::load(&out_mask).expect("load ytvis mask report");
    assert_eq!(report_mask.params["geometry"], "mask");
    assert!((report_mask.metric("TrackAP50").expect("TrackAP50") - 1.0).abs() < 1e-12);
    assert!(report_mask.metrics.contains_key("TrackAPs"));
    assert!(report_mask.metrics.contains_key("TrackAR1"));
    assert!(report_mask.metrics.contains_key("TrackAR10"));

    // Box geometry via `bbox` alias and custom thresholds
    let box_out = coco_eval_cmd()
        .args(["track", "--benchmark", "ytvis", "--gt"])
        .arg(&gt)
        .arg("--pred")
        .arg(&pred)
        .args([
            "--geometry",
            "bbox",
            "--clear-threshold",
            "0.6",
            "--identity-threshold",
            "0.6",
            "-o",
        ])
        .arg(&out_box)
        .output()
        .expect("run coco-eval track YouTubeVIS bbox");

    assert!(
        box_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&box_out.stderr)
    );
    let report_box = EvalReport::load(&out_box).expect("load ytvis box report");
    assert_eq!(report_box.params["geometry"], "box");
    assert_eq!(report_box.params["clear_threshold"], 0.6);
    assert_eq!(report_box.params["identity_threshold"], 0.6);
    assert!((report_box.metric("TrackAP50").expect("TrackAP50") - 1.0).abs() < 1e-12);
}

#[test]
fn track_cli_rejects_seqmap_on_tao_and_ytvis() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (tao_gt, tao_pred) = write_tao_files(dir.path());
    let (yt_gt, yt_pred) = write_ytvis_files(dir.path());
    let seqmap = dir.path().join("seqmap.txt");
    std::fs::write(&seqmap, "name\nv1\n").expect("write seqmap");

    for (benchmark, gt, pred) in [
        ("TAO", &tao_gt, &tao_pred),
        ("YouTubeVIS", &yt_gt, &yt_pred),
    ] {
        let out = coco_eval_cmd()
            .args(["track", "--benchmark", benchmark, "--gt"])
            .arg(gt)
            .arg("--pred")
            .arg(pred)
            .arg("--seqmap")
            .arg(&seqmap)
            .output()
            .expect("run coco-eval track with --seqmap");

        assert_eq!(out.status.code(), Some(1), "benchmark={benchmark}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:") && stderr.contains("--seqmap"),
            "unexpected stderr for {benchmark}: {stderr}"
        );
    }
}

#[test]
fn track_cli_error_exit_codes() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let (yt_gt, yt_pred) = write_ytvis_files(dir.path());
    let (mot_gt, mot_pred, _) = write_mot_dirs(dir.path());

    // 1. Invalid benchmark
    let out = coco_eval_cmd()
        .args(["track", "--benchmark", "unknown_bench", "--gt"])
        .arg(&yt_gt)
        .arg("--pred")
        .arg(&yt_pred)
        .output()
        .expect("run invalid benchmark");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));

    // 2. Invalid geometry
    let out = coco_eval_cmd()
        .args(["track", "--benchmark", "YouTubeVIS", "--gt"])
        .arg(&yt_gt)
        .arg("--pred")
        .arg(&yt_pred)
        .args(["--geometry", "obb"])
        .output()
        .expect("run invalid geometry");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));

    // 3. Incompatible geometry for MOT17 folder benchmark
    let out = coco_eval_cmd()
        .args(["track", "--benchmark", "MOT17", "--gt"])
        .arg(&mot_gt)
        .arg("--pred")
        .arg(&mot_pred)
        .args(["--geometry", "mask"])
        .output()
        .expect("run incompatible geometry");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));

    // 4. Out-of-range threshold
    let out = coco_eval_cmd()
        .args(["track", "--benchmark", "YouTubeVIS", "--gt"])
        .arg(&yt_gt)
        .arg("--pred")
        .arg(&yt_pred)
        .args(["--clear-threshold", "1.5"])
        .output()
        .expect("run bad threshold");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));

    // 5. Missing GT/pred files
    let out = coco_eval_cmd()
        .args([
            "track",
            "--benchmark",
            "YouTubeVIS",
            "--gt",
            "/nonexistent/ytvis_gt.json",
            "--pred",
            "/nonexistent/ytvis_pred.json",
        ])
        .output()
        .expect("run missing files");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
}
