use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use miko_cleaner::{compute_clean_state_hash_opts, CleanOptions, RustCleanerEngine};
use miko_core::{MaskStroke, TextBlock};
use miko_server::{build_router, folder_job::*, AppState};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use tower::ServiceExt;

struct Chapter {
    root: PathBuf,
    src: PathBuf,
    out: PathBuf,
    state: Arc<AppState>,
}
impl Drop for Chapter {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Chapter {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "miko_reliability_{}_{name}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let src = root.join("ch");
        let out = root.join("ch_EN");
        fs::create_dir(&src).unwrap();
        fs::create_dir(&out).unwrap();
        write_image(&src.join("1.png"), 160);
        let state = AppState::init_in_memory(root.clone()).unwrap();
        state.allowed_roots.register_root(&root).unwrap();
        Self {
            root,
            src,
            out,
            state,
        }
    }
    fn options(&self, reply: &str) -> BatchFolderOptions {
        BatchFolderOptions {
            source_dir: self.src.clone(),
            output_dir: self.out.clone(),
            images: collect_folder_images(&self.src),
            target_lang: "en".into(),
            model_override: None,
            detect_free_text: false,
            text_filter_mode: "dialogue_only".into(),
            skip_existing: true,
            force_retranslate: false,
            uppercase: false,
            min_font_size: 12,
            max_font_size: 28,
            mock_text: Some(reply.into()),
        }
    }
    async fn run(&self, reply: &str) -> BatchFolderReport {
        process_chapter_folder_sync(self.state.clone(), self.options(reply))
            .await
            .unwrap()
    }
    fn inspect(&self) -> Value {
        inspect_folder_pages_json(&self.state, &self.src, "en")["pages"][0].clone()
    }
    fn edit(&self, rev: u64, text: &str) -> Value {
        let b = TextBlock {
            translated_text: text.into(),
            ..block()
        };
        json!({"source_path":self.src.join("1.png"),"dest_path":self.out.join("1.png"),"target_lang":"en","expected_revision":rev,"blocks":[b]})
    }
    async fn request(&self, path: &str, body: Value) -> (u16, Value) {
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header("host", "127.0.0.1:8000")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let res = build_router(self.state.clone()).oneshot(req).await.unwrap();
        (
            res.status().as_u16(),
            serde_json::from_slice(&to_bytes(res.into_body(), 1024 * 1024).await.unwrap()).unwrap(),
        )
    }
    async fn api(&self, path: &str, body: Value) -> Value {
        let (status, r) = self.request(path, body).await;
        assert_eq!(status, 200, "{r}");
        r
    }
}
fn write_image(p: &Path, width: u32) {
    image::RgbImage::from_pixel(width, 160, image::Rgb([255; 3]))
        .save(p)
        .unwrap();
}
fn block() -> TextBlock {
    TextBlock {
        id: 1,
        bbox: [10, 10, 145, 145],
        original_text: "はい".into(),
        translated_text: "Yes".into(),
        ..Default::default()
    }
}
fn man() -> Value {
    json!({"pages":{"1.png":{"blocks":[block()]}}})
}
#[test]
fn mask_order() {
    let e = RustCleanerEngine::new_cv_only(std::env::temp_dir());
    let img = image::RgbImage::from_pixel(160, 160, image::Rgb([255; 3]));
    let stroke = |m: &str| MaskStroke {
        x: 80,
        y: 80,
        r: 6,
        mode: m.into(),
    };
    let mut a = block();
    a.custom_mask_strokes = Some(vec![stroke("add"), stroke("erase")]);
    let mut b = a.clone();
    b.custom_mask_strokes.as_mut().unwrap().reverse();
    let key = |x: &TextBlock| {
        compute_clean_state_hash_opts(
            std::slice::from_ref(x),
            "img",
            0,
            9,
            "same",
            "balanced",
            true,
        )
    };
    assert_ne!(key(&a), key(&b));
    let center = |x: &TextBlock| {
        e.build_text_mask(
            &img,
            std::slice::from_ref(x),
            None,
            &CleanOptions::default(),
        )[80 * 160 + 80]
    };
    assert_eq!((center(&a), center(&b)), (0, 255));
    let mut a = block();
    a.bubble_polygon = Some(vec![[10, 10], [145, 10], [145, 145], [10, 145]]);
    let mut b = a.clone();
    b.bubble_polygon.as_mut().unwrap()[1] = [76, 76];
    assert_ne!(key(&a), key(&b));
    b = a.clone();
    b.text_bbox = Some([40, 40, 90, 90]);
    assert_ne!(key(&a), key(&b));
}

#[tokio::test]
async fn edit_rejects_stale_writer_and_restores_previous_revision() {
    let c = Chapter::new("restore");
    let path = "/save_edited_page";
    let first = c.api(path, c.edit(0, "First")).await;
    assert_eq!(first["version"]["revision"], 1);
    let second = c.api(path, c.edit(1, "Second")).await;
    assert_eq!(second["version"]["history"][0]["revision"], 1);
    let bytes = fs::read(c.out.join("1.png")).unwrap();
    assert_eq!(c.request(path, c.edit(1, "Stale")).await.0, 409);
    assert_eq!(fs::read(c.out.join("1.png")).unwrap(), bytes);
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "Second");
    let mut restore = c.edit(2, "Ignored");
    restore["restore_revision"] = json!(1);
    let r = c.api(path, restore).await;
    assert_eq!(r["version"]["revision"], 3);
    assert_eq!(r["blocks"][0]["translated_text"], "First");
    assert_eq!(r["version"]["history"][0]["revision"], 2);
    let backup: Value =
        serde_json::from_slice(&fs::read(c.out.join(".translation_state.json.bak")).unwrap())
            .unwrap();
    assert_eq!(
        backup["pages"]["1.png"]["blocks"][0]["translated_text"],
        "Second"
    );
}
#[tokio::test]
async fn refuses_broken_manifest_and_original_overwrite() {
    let c = Chapter::new("broken");
    let path = "/save_edited_page";
    let mut edit = c.edit(0, "New");
    let src = c.src.join("1.png");
    let bytes = fs::read(&src).unwrap();
    edit["dest_path"] = json!(src);
    assert!(c.request(path, edit).await.0 >= 400);
    assert_eq!(fs::read(src).unwrap(), bytes);
    fs::write(manifest_path(&c.out), b"{").unwrap();
    assert!(c.request(path, c.edit(0, "New")).await.0 >= 400);
    assert!(
        process_chapter_folder_sync(c.state.clone(), c.options("Ok"))
            .await
            .is_err()
    );
    assert_eq!(fs::read(manifest_path(&c.out)).unwrap(), b"{");
    assert!(!c.out.join("1.png").exists());
}
#[tokio::test]
async fn bounded_history_and_stale_book() {
    let c = Chapter::new("book");
    save_manifest(&c.out, &man()).unwrap();
    let mut old = load_manifest(&c.out);
    for i in 0..12 {
        let mut m = load_manifest(&c.out);
        m["pages"]["1.png"]["blocks"][0]["translated_text"] = json!(format!("edit{i}"));
        save_manifest(&c.out, &m).unwrap();
    }
    old["pages"]["2.png"] = json!({"blocks":[]});
    assert!(save_manifest(&c.out, &old).is_err());
    assert_eq!(
        c.inspect()["version"]["history"].as_array().unwrap().len(),
        8
    );
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "edit11");
}
#[tokio::test]
async fn missing_image_resumes_without_retranslation_and_changed_source_invalidates_cache() {
    let c = Chapter::new("resume");
    assert_eq!(c.run("First").await.status, "completed");
    assert_eq!(c.inspect()["is_translated"], true);
    assert_eq!(c.run("Wrong").await.skipped, 1);
    fs::remove_file(c.out.join("1.png")).unwrap();
    assert_eq!(c.inspect()["is_translated"], false);
    assert_eq!(c.run("Wrong").await.processed, 1);
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "First");
    write_image(&c.src.join("1.png"), 360);
    assert_eq!(c.inspect()["source_changed"], true);
    assert_eq!(c.run("New").await.processed, 1);
    assert_eq!(
        image::image_dimensions(c.out.join("1.png")).unwrap(),
        (360, 160)
    );
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "New");
}
#[tokio::test]
async fn reports_unreadable_input_and_partial_result() {
    let c = Chapter::new("bad");
    fs::write(c.src.join("1.png"), b"bad image").unwrap();
    let r = c.run("Hi").await;
    assert_eq!(r.status, "error");
    assert_eq!(r.failed_files, ["1.png"]);
    assert_eq!(r.processed, 0);
    write_image(&c.src.join("2.png"), 180);
    let r = c.run("Hi").await;
    assert_eq!(r.status, "partial");
    assert_eq!(c.state.folder_job.read().unwrap().done, 1);
    assert!(fs::read_to_string(c.out.join("TRANSLATION_REPORT.txt"))
        .unwrap()
        .contains("Failed files:\n1.png"));
}
#[tokio::test]
async fn only_missing_lines_are_retried_and_noise_cleanup_preserves_them() {
    let c = Chapter::new("retry");
    let mut m = man();
    let mut pending = block();
    pending.translated_text.clear();
    pending.id = 2;
    pending.is_free_text = true;
    let deleted = TextBlock {
        id: 3,
        is_deleted: true,
        ..pending.clone()
    };
    let sign = TextBlock {
        id: 4,
        original_text: "OPEN".into(),
        ..pending.clone()
    };
    m["pages"]["1.png"]["blocks"] = json!([block(), pending, deleted, sign]);
    save_manifest(&c.out, &m).unwrap();
    let r = c.run("").await;
    assert_eq!(r.status, "partial");
    assert_eq!(r.missing_blocks, 1);
    assert_eq!(r.incomplete_files, ["1.png"]);
    let v = c
        .api(
            "/folder_clean_noise",
            json!({"source_dir":c.src,"target_lang":"en","remove_empty":true}),
        )
        .await;
    assert_eq!(v["removed_blocks"], 0);
    assert_eq!(c.inspect()["blocks"][1]["is_deleted"], false);
    let q = c
        .api(
            "/chapter_qa_check",
            json!({"folder_path":c.src,"target_lang":"en","tiny_threshold_px":26}),
        )
        .await;
    assert!(q["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["kind"] == "missing_translation"));
    let r = c.run("Missing").await;
    assert_eq!(r.status, "completed");
    let saved = c.inspect();
    let b = &saved["blocks"];
    assert_eq!(b[0]["translated_text"], "Yes");
    assert_eq!(b[1]["translated_text"], "Missing");
    assert_eq!(b[2]["is_deleted"], true);
    assert_eq!(b[3]["translated_text"], "");
}
#[tokio::test]
async fn page_blocks_does_not_reuse_language_less_sqlite_rows() {
    let c = Chapter::new("lang");
    let src = c.src.join("1.png");
    c.state
        .db
        .save_page_state(&src.to_string_lossy(), "en-hash", &[block()])
        .unwrap();
    let (_, r) = c
        .request(
            "/page_blocks",
            json!({"source_path":src,"target_lang":"ru"}),
        )
        .await;
    assert_ne!(r["blocks"][0]["translated_text"], "Yes");
    assert_ne!(r["cached"], true);
}
#[tokio::test]
async fn failure_before_manifest_replacement_keeps_both_files() {
    let c = Chapter::new("backup");
    c.api("/save_edited_page", c.edit(0, "Previous")).await;
    let before = fs::read(c.out.join("1.png")).unwrap();
    fs::create_dir(c.out.join(".translation_state.json.bak")).unwrap();
    let (status, _) = c.request("/save_edited_page", c.edit(1, "Next")).await;
    assert!(status >= 400);
    assert_eq!(fs::read(c.out.join("1.png")).unwrap(), before);
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "Previous");
}

#[tokio::test]
async fn image_publish_failure_resumes_from_checkpoint() {
    let c = Chapter::new("rename");
    fs::create_dir(c.out.join("1.png")).unwrap();
    let r = c.run("Retain").await;
    assert_eq!(r.status, "error");
    assert_eq!(c.inspect()["is_translated"], false);
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "Retain");
    fs::remove_dir(c.out.join("1.png")).unwrap();
    let r = c.run("Wrong").await;
    assert_eq!(r.status, "completed");
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "Retain");
}
#[tokio::test]
async fn reserved_slot_rejects_a_second_job() {
    let c = Chapter::new("slot");
    let _slot = c.state.folder_slot.clone().try_lock_owned().unwrap();
    let (status, _) = c
        .request(
            "/translate_folder",
            json!({"folder_path":c.src,"target_lang":"en"}),
        )
        .await;
    assert_eq!(status, 409);
    assert!(
        process_chapter_folder_sync(c.state.clone(), c.options("No"))
            .await
            .is_err()
    );
}
#[tokio::test]
async fn parallel_edits_to_different_pages_survive() {
    let c = Chapter::new("parallel");
    write_image(&c.src.join("2.png"), 200);
    let first = c.edit(0, "One");
    let mut second = c.edit(0, "Two");
    second["source_path"] = json!(c.src.join("2.png"));
    second["dest_path"] = json!(c.out.join("2.png"));
    let (a, b) = tokio::join!(
        c.api("/save_edited_page", first),
        c.api("/save_edited_page", second)
    );
    assert_eq!(a["version"]["revision"], 1);
    assert_eq!(b["version"]["revision"], 1);
    let m = load_manifest(&c.out);
    assert_eq!(m["pages"]["1.png"]["blocks"][0]["translated_text"], "One");
    assert_eq!(m["pages"]["2.png"]["blocks"][0]["translated_text"], "Two");
}

#[tokio::test]
async fn orphan_output_is_preserved_until_explicit_retranslation() {
    let c = Chapter::new("orphan");
    let orphan = c.out.join("1.png");
    write_image(&orphan, 185);
    assert_eq!(c.inspect()["unverified"], true);
    assert_eq!(c.run("Do not replace").await.status, "error");
    assert_eq!(image::image_dimensions(&orphan).unwrap(), (185, 160));
    let mut opts = c.options("Replace");
    opts.force_retranslate = true;
    let r = process_chapter_folder_sync(c.state.clone(), opts)
        .await
        .unwrap();
    assert_eq!(r.status, "completed");
    assert_eq!(image::image_dimensions(orphan).unwrap(), (160, 160));
}
#[tokio::test]
async fn wrong_language_or_replaced_source_cannot_receive_stale_edit() {
    let c = Chapter::new("wrong");
    let path = "/save_edited_page";
    c.api(path, c.edit(0, "Previous")).await;
    let mut edit = c.edit(1, "Other");
    edit["target_lang"] = json!("ru");
    assert_eq!(c.request(path, edit).await.0, 409);
    write_image(&c.src.join("1.png"), 380);
    assert_eq!(c.request(path, c.edit(1, "Changed")).await.0, 409);
    assert_eq!(
        load_manifest(&c.out)["pages"]["1.png"]["blocks"][0]["translated_text"],
        "Previous"
    );
}

#[tokio::test]
async fn immediate_stop_survives_worker_startup() {
    let c = Chapter::new("stop");
    fs::write(c.src.join("1.png"), b"invalid image").unwrap();
    let r = c
        .api(
            "/translate_folder",
            json!({"folder_path":c.src,"target_lang":"en"}),
        )
        .await;
    assert!(r["run_id"].is_string());
    c.api("/folder_stop", Value::Null).await;
    let _finished = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        c.state.folder_slot.lock(),
    )
    .await
    .unwrap();
    let job = c.state.folder_job.read().unwrap();
    assert_eq!(job.status, "stopped");
    assert_eq!(job.live["run_id"], r["run_id"]);
    assert!(job.failed_files.is_empty());
    assert_eq!(job.done, 0);
}
