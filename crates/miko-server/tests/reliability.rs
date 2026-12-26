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

#[path = "reliability/ma00.rs"]
mod ma00;

#[tokio::test]
async fn verification_rejects_damaged_models_and_cannot_overlap_a_chapter() {
    let c = Chapter::new("setup");
    fs::create_dir_all(c.root.join("models/onnx")).unwrap();
    for spec in miko_server::bootstrap::REQUIRED_ONNX_MODELS {
        fs::write(
            c.root.join("models/onnx").join(spec.filename),
            vec![0; 1_000_001],
        )
        .unwrap();
    }
    let args = json!({"verify_only":true,"profile":"cpu"});
    let slot = c.state.folder_slot.lock().await;
    assert_eq!(c.request("/setup/install", args.clone()).await.0, 409);
    drop(slot);
    let start = c.api("/setup/install", args).await;
    assert_eq!(start["status"], "started");
    let _done = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        c.state.folder_slot.lock(),
    )
    .await
    .unwrap();
    let (code, st) = c.send("GET", "/setup/status", Value::Null).await;
    assert_eq!(code, 200);
    assert_eq!(st["models_present_count"], 6);
    assert_eq!(st["models_ready_count"], 0);
    assert_eq!(st["needs_setup"], true);
    assert_eq!(st["progress"]["status"], "error");
    assert_eq!(st["models"][0]["checksum_ok"], false);
    assert!(st["models"][0]["inference_ok"].is_null());
    assert!(!st["cleaner_warnings"].as_array().unwrap().is_empty());
    let (_, health) = c.send("GET", "/health", Value::Null).await;
    assert_eq!(health["engines_ready"], false);
    assert_eq!(health["gpu"]["onnx_ready_count"], 0);
}

struct Chapter {
    root: PathBuf,
    src: PathBuf,
    out: PathBuf,
    state: Arc<AppState>,
    keep: bool,
}
impl Drop for Chapter {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}
impl Chapter {
    fn new(name: &str) -> Self {
        let c = Self::empty(name, "ch", "en");
        write_image(&c.src.join("1.png"), 160);
        c
    }
    fn empty(name: &str, chapter: &str, lang: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Two tests can start within one Windows clock tick. Reserve each root exclusively.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = loop {
            let path = std::env::temp_dir().join(format!(
                "miko_reliability_{}_{name}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("Cannot create test directory: {e}"),
            }
        };
        let src = root.join(chapter);
        let out = output_dir_for_folder(&src, lang);
        fs::create_dir_all(&src).unwrap();
        fs::create_dir(&out).unwrap();
        let state = AppState::init_in_memory(root.clone()).unwrap();
        state.allowed_roots.register_root(&root).unwrap();
        Self {
            root,
            src,
            out,
            state,
            keep: false,
        }
    }
    fn options(&self, reply: &str) -> BatchFolderOptions {
        BatchFolderOptions {
            ocr: Default::default(),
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
        self.send("POST", path, body).await
    }
    async fn send(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let req = Request::builder()
            .method(method)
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
    async fn get(&self, endpoint: &str) -> Value {
        let path = url::form_urlencoded::byte_serialize(self.src.to_string_lossy().as_bytes())
            .collect::<String>();
        let (code, data) = self
            .send(
                "GET",
                &format!("/{endpoint}?folder_path={path}&target_lang=en&save_files=true"),
                Value::Null,
            )
            .await;
        assert_eq!(code, 200, "{data}");
        data
    }
}

#[tokio::test]
async fn chapter_overview_loads_one_saved_page_and_stream_matches_poll() {
    use futures_util::StreamExt;
    let c = Chapter::new("overview");
    assert_eq!(c.run("First").await.status, "completed");
    let overview = c
        .api(
            "/folder_inspect",
            json!({"folder_path":c.src,"target_lang":"en","summary_only":true}),
        )
        .await;
    let page = &overview["pages"][0];
    assert!(page.get("blocks").is_none());
    assert_eq!(page["has_saved_blocks"], true);
    let mut request = json!({"source_path":c.src.join("1.png"),"source_dir":c.src,"target_lang":"en","saved_only":true});
    let detail = c.api("/page_blocks", request.clone()).await;
    assert_eq!(detail["version"], page["version"]);
    assert_eq!(detail["cached"], true);
    assert_eq!(detail["applied"], page["applied"]);
    assert_eq!(detail["blocks"], c.inspect()["blocks"]);
    assert_eq!(detail["blocks"][0]["translated_text"], "First");
    let (status, snapshot) = c.send("GET", "/folder_status", Value::Null).await;
    assert_eq!(status, 200);
    assert!(snapshot["sequence"].as_u64().unwrap() > 0);
    assert!(snapshot["live"]["run_id"].is_string());
    assert_eq!(snapshot["published"][0]["filename"], "1.png");
    assert_eq!(
        snapshot["published"][0]["revision"],
        detail["version"]["revision"]
    );
    let stream = build_router(c.state.clone())
        .oneshot(
            Request::builder()
                .uri("/folder_stream")
                .header("host", "127.0.0.1:8000")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stream.status(), 200);
    let mut frames = stream.into_body().into_data_stream();
    let first = frames.next().await.unwrap().unwrap();
    let frame = std::str::from_utf8(&first).unwrap();
    assert!(frame.contains("event: status"));
    let event = frame
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(event).unwrap(), snapshot);
    write_image(&c.src.join("2.png"), 165);
    request["source_path"] = json!(c.src.join("2.png"));
    assert_eq!(c.request("/page_blocks", request).await.0, 409);
}

#[tokio::test]
async fn chapter_book_roundtrip_renders_only_two_edited_pages() {
    let c = Chapter::new("roundtrip");
    let mut m = man();
    for n in 1..=3 {
        let name = format!("{n}.png");
        write_image(&c.src.join(&name), 160);
        let b = TextBlock {
            original_text: "はい ||\n「同じ」".into(),
            translated_text: format!("Line {n} ||\nsecond"),
            ..block()
        };
        m["pages"][name] = json!({"blocks":[b]});
    }
    save_manifest(&c.out, &m).unwrap();
    let book = c.get("chapter_book").await;
    assert_eq!(book["bilingual_json"]["total_blocks"], 3);
    for field in ["book_md", "bilingual_txt", "bilingual_json"] {
        let path = book[format!("{field}_path")].as_str().unwrap();
        assert!(Path::new(path).is_file());
    }
    let text = book["bilingual_txt"]
        .as_str()
        .unwrap()
        .replace("Line 1", "First")
        .replace("Line 3", "Last");
    let mut body = json!({"folder_path":c.src,"target_lang":"en","book_text":text,"dry_run":true});
    let preview = c.api("/chapter_book/import", body.clone()).await;
    assert_eq!(preview["matches_count"], 2);
    assert!(!c.out.join("1.png").exists());
    body["dry_run"] = json!(false);
    let result = c.api("/chapter_book/import", body.clone()).await;
    assert_eq!(result["updated_blocks_count"], 2);
    assert_eq!(result["rerendered_pages_count"], 2);
    assert!(c.out.join("1.png").exists() && c.out.join("3.png").exists());
    assert!(!c.out.join("2.png").exists());
    assert_eq!(c.request("/chapter_book/import", body).await.0, 409);
    let reopened = AppState::init_in_memory(c.root.clone()).unwrap();
    let pages = inspect_folder_pages_json(&reopened, &c.src, "en");
    assert_eq!(
        pages["pages"][0]["blocks"][0]["translated_text"],
        "First ||\nsecond"
    );
    assert_eq!(
        pages["pages"][1]["blocks"][0]["translated_text"],
        "Line 2 ||\nsecond"
    );
    assert_eq!(
        pages["pages"][2]["blocks"][0]["translated_text"],
        "Last ||\nsecond"
    );
    let book = c.get("chapter_book").await;
    let noop = c
        .api(
            "/chapter_book/import",
            json!({"folder_path":c.src,"target_lang":"en","book_text":book["book_md"]}),
        )
        .await;
    assert_eq!(noop["updated_blocks_count"], 0);
    let rejected = c
        .request(
            "/chapter_book/proofread",
            json!({"folder_path":c.src,"target_lang":"en","ollama_model":"cloud::demo"}),
        )
        .await;
    assert_eq!(rejected.0, 400);
}

#[tokio::test]
async fn literal_replace_checks_the_preview_and_reports_real_files() {
    let c = Chapter::new("replace");
    write_image(&c.src.join("0.png"), 160);
    save_manifest(&c.out, &man()).unwrap();
    let mut q = json!({"folder_path":c.src,"target_lang":"en","find_text":"yes","replace_text":"$50","dry_run":true});
    let preview = c.api("/folder_find_replace", q.clone()).await;
    assert_eq!(preview["matches"][0]["after_text"], "$50");
    assert_eq!(preview["matches"][0]["page_rel_path"], "1.png");
    assert_eq!(preview["affected_pages_count"], 1);
    assert_eq!(preview["matches"][0]["page_index"], 2);
    fs::remove_file(c.src.join("0.png")).unwrap();
    q["dry_run"] = json!(false);
    q["preview_id"] = preview["preview_id"].clone();
    assert_eq!(c.request("/folder_find_replace", q.clone()).await.0, 409);
    let preview = c
        .api(
            "/folder_find_replace",
            json!({"folder_path":c.src,"target_lang":"en","find_text":"yes","replace_text":"$50"}),
        )
        .await;
    q["preview_id"] = preview["preview_id"].clone();
    let mut changed = q.clone();
    changed["replace_text"] = json!("other");
    assert_eq!(c.request("/folder_find_replace", changed).await.0, 409);
    let done = c.api("/folder_find_replace", q.clone()).await;
    assert_eq!(preview["matches"], done["matches"]);
    assert_eq!(c.inspect()["blocks"][0]["translated_text"], "$50");
    assert_eq!(c.request("/folder_find_replace", q).await.0, 409);
    assert!(c.get("folder_report").await["report_path"].is_null());
    fs::write(c.out.join("TRANSLATION_REPORT.txt"), "Real run").unwrap();
    assert_eq!(c.get("folder_report").await["report_text"], "Real run");
}
#[tokio::test]
async fn book_proofreading_is_local_chunked_and_needs_explicit_import() {
    let mut c = Chapter::new("local-review");
    let mut chapter = man();
    let blocks: Vec<_> = (1..=13).map(|id| TextBlock { id, ..block() }).collect();
    chapter["pages"]["1.png"]["blocks"] = json!(blocks);
    save_manifest(&c.out, &chapter).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route(
        "/api/chat",
        axum::routing::post(|axum::Json(req): axum::Json<Value>| async move {
            if req["model"] == "invalid" {
                return axum::Json(json!({"message":{"content":"invalid"}}));
            }
            axum::Json(json!({"message":{"content":"{\"0\":\"Local sentence.\"}"}}))
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Arc::get_mut(&mut c.state).unwrap().translator = Arc::new(
        miko_translator::RustTranslator::with_base_dir(Some(url), Some(c.root.clone())),
    );
    let book = c.get("chapter_book").await;
    let mut q = json!({"folder_path":c.src,"target_lang":"en","ollama_model":"ollama::local-test","book_text":book["book_md"]});
    let mut invalid = q.clone();
    invalid["ollama_model"] = json!("ollama::invalid");
    assert_eq!(c.request("/chapter_book/proofread", invalid).await.0, 502);
    let review = c.api("/chapter_book/proofread", q.clone()).await;
    assert_eq!(review["checked_count"], 13);
    assert_eq!(review["suggested_count"], 2);
    assert_eq!(c.get("chapter_book").await["book_md"], book["book_md"]);
    q["book_text"] = review["book_md"].clone();
    q["reviewed"] = json!(true);
    q["dry_run"] = json!(false);
    let applied = c.api("/chapter_book/import", q).await;
    assert_eq!(applied["updated_blocks_count"], 2);
    assert_eq!(c.inspect()["blocks"][0]["translation_local"], true);
    server.abort();
}

#[tokio::test]
async fn partial_import_and_diagnostics_are_truthful() {
    let c = Chapter::new("partial-import");
    let mut m = man();
    fs::write(c.src.join("2.png"), b"damaged").unwrap();
    m["pages"]["2.png"] = m["pages"]["1.png"].clone();
    save_manifest(&c.out, &m).unwrap();
    let book = c.get("chapter_book").await;
    let text = book["book_md"].as_str().unwrap();
    for invalid in [
        text.replace("[1]", "[9]"),
        format!("{text}\n[1] \"extra\""),
        text.replace("[1] \"Yes\"", ""),
    ] {
        assert_eq!(
            c.request(
                "/chapter_book/import",
                json!({"folder_path":c.src,"target_lang":"en","book_text":invalid,"dry_run":false})
            )
            .await
            .0,
            400
        );
    }
    let data=c.api("/chapter_book/import",json!({"folder_path":c.src,"target_lang":"en","book_text":text.replace("Yes","Sure"),"dry_run":false})).await;
    assert_eq!(data["status"], "partial");
    assert_eq!(data["updated_blocks_count"], 1);
    assert_eq!(data["failed_pages"][0]["page"], "2.png");
    assert_eq!(
        load_manifest(&c.out)["pages"]["2.png"]["blocks"][0]["translated_text"],
        "Yes"
    );
    fs::create_dir_all(c.root.join("logs")).unwrap();
    fs::write(
        c.root.join("logs/miko_studio.log"),
        "private dialogue and fake authorization",
    )
    .unwrap();
    let report = c.send("GET", "/diagnostics/report", Value::Null).await.1;
    let safe = report["anonymous_text"].as_str().unwrap();
    assert!(
        !safe.is_empty()
            && !safe.contains("private")
            && !safe.contains("authorization")
            && !safe.contains("partial-import")
    );
    assert_eq!(
        c.send("GET", "/ux_telemetry/report", Value::Null).await.0,
        501
    );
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
    c.state.config.write().unwrap().auto_export_chapter_book = true;
    assert_eq!(c.run("First").await.status, "completed");
    assert!(fs::read_to_string(c.out.join(".miko/_chapter_book.md"))
        .unwrap()
        .contains("First"));
    assert!(c.get("folder_report").await["report_text"]
        .as_str()
        .unwrap()
        .contains("Run: "));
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
#[ignore = "requires installed ONNX models, runtime and Japanese font"]
async fn onnx_vertical_dialogue_across_strip_overlap() {
    use ab_glyph::{point, Font, FontVec};
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let font_path = std::env::var_os("MIKO_JA_TEST_FONT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:/Windows/Fonts/msgothic.ttc"));
    let font = FontVec::try_from_vec(fs::read(font_path).unwrap()).unwrap();
    let mut page = image::RgbImage::from_pixel(768, 2400, image::Rgb([170; 3]));
    for (cx, line) in [(180, "ありがとう"), (580, "こんにちは")] {
        for y in 1164..1525 {
            for x in cx - 113..cx + 114 {
                let d =
                    ((x as f32 - cx as f32) / 110.).powi(2) + ((y as f32 - 1344.) / 172.).powi(2);
                if d <= 1.0 {
                    page.put_pixel(x, y, image::Rgb([if d > 0.94 { 0 } else { 255 }; 3]));
                }
            }
        }
        for (i, ch) in line.chars().enumerate() {
            let glyph = font
                .glyph_id(ch)
                .with_scale_and_position(44., point(cx as f32 - 22., 1268. + i as f32 * 46.));
            let outline = font.outline_glyph(glyph).unwrap();
            let bounds = outline.px_bounds();
            outline.draw(|x, y, alpha| {
                page.put_pixel(
                    x + bounds.min.x as u32,
                    y + bounds.min.y as u32,
                    image::Rgb([((1. - alpha) * 255.) as u8; 3]),
                )
            });
        }
    }
    let mut engine = miko_ocr::RustOcrEngine::load(&base, false).unwrap();
    for rtl in [true, false] {
        let result = engine
            .process_rgb_image(
                &page,
                &miko_ocr::OcrOptions {
                    rtl,
                    ..Default::default()
                },
            )
            .unwrap();
        let rows: Vec<_> = result
            .blocks
            .iter()
            .map(|b| b.original_text.as_str())
            .collect();
        assert_eq!(
            rows,
            if rtl {
                ["こんにちは", "ありがとう"]
            } else {
                ["ありがとう", "こんにちは"]
            }
        );
    }
}

#[tokio::test]
#[ignore = "requires installed ONNX OCR models and runtime"]
async fn onnx_folder_and_single_page_queue_without_disrupting_each_other() {
    let c = Chapter::new("onnx-queue");
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    *c.state.ocr_engine.lock().unwrap() =
        Some(miko_ocr::RustOcrEngine::load(&base, false).unwrap());
    *c.state.cleaner_engine.lock().unwrap() =
        Some(RustCleanerEngine::new_cv_only(c.root.join("cache")));
    let page = c.root.join("single.png");
    write_image(&page, 160);
    let manager = c.state.translator.llamacpp();
    let current = manager.acquire_device("Контрольная пауза").await;
    let single = c.request(
        "/translate_page_file",
        json!({"target_lang":"en","source_path":page}),
    );
    let folder = c.run("Parallel");
    let wait_for_both = async {
        let queued = tokio::time::timeout(std::time::Duration::from_secs(15), async {
            loop {
                let queue = manager.device_status().queued;
                if queue.iter().any(|s| s.contains("Глава"))
                    && queue.iter().any(|s| s.contains("Страница"))
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await;
        drop(current);
        queued.unwrap();
    };
    let (report, (status, body), _) = tokio::join!(folder, single, wait_for_both);
    assert_eq!(status, 200, "{body}");
    assert_eq!(report.processed, 1);
    assert!(report.failed_files.is_empty());
    assert!(manager.device_status().queued.is_empty());
    assert!(manager.device_status().owner.is_none());
}

#[tokio::test]
#[ignore = "requires installed ONNX OCR models and runtime"]
async fn onnx_page_cli_and_extension_apply_the_same_settings() {
    let c = Chapter::new("page-parity");
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    *c.state.ocr_engine.lock().unwrap() =
        Some(miko_ocr::RustOcrEngine::load(&base, false).unwrap());
    *c.state.cleaner_engine.lock().unwrap() =
        Some(RustCleanerEngine::new_cv_only(c.root.join("cache")));
    {
        let mut cfg = c.state.config.write().unwrap();
        cfg.selected_model = "ollama::local-test".into();
        cfg.translation_profile = "local_only".into();
        cfg.pipeline_mode = "ultra".into();
        cfg.use_image_context = true;
    }
    let glossary = |name: &str| miko_core::GlossaryEntry {
        src: name.into(),
        dst: name.into(),
        note: String::new(),
    };
    c.state
        .db
        .replace_glossary("global", &[glossary("Global")])
        .unwrap();
    let path = c.src.join("1.png");
    let rgb = image::open(&path).unwrap().to_rgb8();
    let image = miko_server::studio::encode_rgb_to_data_url(&rgb, "png").unwrap();
    let (cli, rendered, _) = miko_server::studio::translate_cli(
        c.state.clone(),
        &path,
        "en".into(),
        None,
        false,
        Default::default(),
    )
    .await
    .unwrap();
    let web = c
        .api(
            "/translate",
            json!({"target_lang":"en","image":image,"return_image":false}),
        )
        .await;
    let file = c
        .api(
            "/translate_page_file",
            json!({"target_lang":"en","source_path":path}),
        )
        .await;
    assert_eq!(rendered, rgb);
    assert_eq!(cli["ocr"], file["ocr"]);
    assert_eq!(cli["ocr"], web["ocr"]);
    assert_eq!(cli["applied"], file["applied"]);
    assert_eq!(cli["applied"], web["applied"]);
    assert_eq!(cli["applied"]["glossary_count"], 1);
    assert_eq!(cli["applied"]["image_used"], false);
    let scope = format!("folder:{}", c.src.to_string_lossy().to_ascii_lowercase());
    c.state
        .db
        .replace_glossary(&scope, &[glossary("Chapter")])
        .unwrap();
    let file = c.api("/translate_page_file",json!({"target_lang":"en","source_path":path,"pipeline_mode":"balanced","use_image_context":false})).await;
    assert_eq!(file["applied"]["glossary_count"], 2);
    assert_eq!(file["applied"]["pipeline_mode"], "balanced");
    assert_eq!(file["applied"]["image_requested"], false);
    assert_eq!(c.state.config.read().unwrap().pipeline_mode, "ultra");
    let page=c.api("/page_blocks",json!({"source_path":path,"source_dir":c.src,"force_rescan":true,"lang":"zh","target_lang":"en","reading_direction":"rtl"})).await;
    assert_eq!(page["ocr"]["lang"], "zh");
    assert_eq!(page["ocr"]["reading_direction"], "rtl");
    assert!(page["ocr"]["warning"].is_string());
}

#[tokio::test]
async fn binary_upload_limits_job_identity_and_legacy_json() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let c = Chapter::new("binary");
    let app = build_router(c.state.clone());
    let call = |method: &str, path: &str, bytes: Vec<u8>| {
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header("host", "127.0.0.1:8000")
            .header(
                "content-type",
                if path == "/translate" {
                    "application/json"
                } else {
                    "application/octet-stream"
                },
            )
            .body(Body::from(bytes))
            .unwrap();
        let router = app.clone();
        async move {
            let res = router.oneshot(req).await.unwrap();
            let code = res.status().as_u16();
            let body = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
            (
                code,
                serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null),
            )
        }
    };
    let mut img = image::RgbImage::new(900, 900);
    let mut seed = 17u32;
    for byte in img.as_mut() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *byte = (seed >> 24) as u8;
    }
    let mut png = std::io::Cursor::new(vec![]);
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let png = png.into_inner();
    assert!(png.len() > 2 * 1024 * 1024);
    let json = json!({"image":STANDARD.encode(&png)}).to_string();
    let (code, reply) = call("POST", "/translate", json.into_bytes()).await;
    // No models installed in this temporary studio. Both routes must reach
    // the same pipeline, beyond extraction and decoding.
    assert!(matches!(code, 200 | 500), "{code} {reply}");
    let path = "/translate/jobs?id=test-binary-000001";
    let mut packet = b"\x02\0\0\0{}".to_vec();
    packet.extend_from_slice(&png);
    assert_eq!(call("POST", path, packet.clone()).await.0, 202);
    let result = tokio::time::timeout(std::time::Duration::from_secs(15), async {
        loop {
            let res = call("GET", path, vec![]).await;
            if res.0 != 202 {
                break res;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(result.0, code);
    assert_eq!(call("POST", path, packet.clone()).await, result);
    packet.push(0);
    assert_eq!(call("POST", path, packet.clone()).await.0, 409);
    assert_eq!(call("DELETE", path, vec![]).await.0, 204);
    assert_eq!(call("GET", path, vec![]).await.0, 410);
    packet.resize(25 * 1024 * 1024 + 7, 0);
    assert_eq!(call("POST", path, packet).await.0, 413);
}

#[test]
fn bmp_decodes_and_extreme_dimensions_are_rejected() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use miko_server::studio::decode_base64_rgb;
    let mut bmp = std::io::Cursor::new(vec![]);
    image::RgbImage::new(1, 1)
        .write_to(&mut bmp, image::ImageFormat::Bmp)
        .unwrap();
    let mut bytes = bmp.into_inner();
    assert_eq!(
        decode_base64_rgb(&STANDARD.encode(&bytes))
            .unwrap()
            .dimensions(),
        (1, 1)
    );
    bytes[18..22].copy_from_slice(&10000i32.to_le_bytes());
    bytes[22..26].copy_from_slice(&5000i32.to_le_bytes());
    assert!(decode_base64_rgb(&STANDARD.encode(bytes))
        .unwrap_err()
        .contains("40 Мпикс"));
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
async fn legacy_romaji_with_kanji_is_resumed_and_glossary_can_finish_it_offline() {
    let c = Chapter::new("old-romaji");
    let mut opts = c.options("");
    opts.target_lang = "romaji".into();
    opts.output_dir = output_dir_for_folder(&c.src, "romaji");
    opts.mock_text = None;
    opts.model_override = Some("ollama::no-requests".into());
    let out = opts.output_dir.clone();
    fs::create_dir_all(&out).unwrap();
    fs::copy(c.src.join("1.png"), out.join("1.png")).unwrap();
    let mut m = man();
    m["target_lang"] = json!("romaji");
    m["pages"]["1.png"]["blocks"][0]["original_text"] = json!("東京");
    m["pages"]["1.png"]["blocks"][0]["translated_text"] = json!("東京");
    save_manifest(&out, &m).unwrap();
    let p = &inspect_folder_pages_json(&c.state, &c.src, "romaji")["pages"][0];
    assert_eq!(p["is_translated"], false);
    assert_eq!(p["version"]["missing_blocks"], 1);
    c.state
        .db
        .replace_glossary(
            "global",
            &[miko_core::GlossaryEntry {
                src: "東京".into(),
                dst: "Токио".into(),
                note: "romaji=Toukyou".into(),
            }],
        )
        .unwrap();
    let report = process_chapter_folder_sync(c.state.clone(), opts)
        .await
        .unwrap();
    assert_eq!(report.status, "completed");
    assert_eq!(report.skipped, 0);
    let done = &load_manifest(&out)["pages"]["1.png"]["blocks"][0];
    assert_eq!(done["translated_text"], "Toukyou");
    assert_eq!(done["romaji_source"], "glossary");
}

#[tokio::test]
async fn one_run_does_not_change_saved_settings() {
    let c = Chapter::new("one-run");
    let saved = c
        .api(
            "/settings",
            json!({"batch_pages":200,"pipeline_mode":"balanced"}),
        )
        .await;
    assert_eq!(saved["batch_pages"], 100);
    let r = c
        .api(
            "/translate_folder",
            json!({"folder_path":c.src,"target_lang":"en","batch_pages":99,
        "lang":"ko","pipeline_mode":"ultra","default_font":"once.ttf","use_image_context":true}),
        )
        .await;
    c.api("/folder_stop", Value::Null).await;
    let _finished = c.state.folder_slot.lock().await;
    assert_eq!(r["batch_pages"], 99);
    assert_eq!(r["ocr"]["reading_direction"], "ltr");
    assert!(r["ocr"]["warning"].is_string());
    let cfg = c.state.config.read().unwrap();
    assert_eq!(cfg.batch_pages, 100);
    assert_eq!(cfg.pipeline_mode, "balanced");
    assert_ne!(cfg.default_font, "once.ttf");
    assert!(!cfg.use_image_context);
}

#[tokio::test]
async fn render_only_keeps_missing_blocks_and_their_pixels() {
    let c = Chapter::new("only-render");
    let mut img = image::RgbImage::from_pixel(320, 160, image::Rgb([255; 3]));
    for y in 56..82 {
        for x in 207..233 {
            img.put_pixel(x, y, image::Rgb([14; 3]));
        }
    }
    img.save(c.src.join("1.png")).unwrap();
    let mut m = man();
    let empty = TextBlock {
        id: 2,
        bbox: [170, 10, 300, 145],
        translated_text: String::new(),
        ..block()
    };
    m["pages"]["1.png"]["blocks"] = json!([block(), empty]);
    save_manifest(&c.out, &m).unwrap();
    write_image(&c.src.join("2.png"), 160);
    let data = c
        .api(
            "/folder_render",
            json!({"folder_path":c.src,"target_lang":"en","font_scale_pct":125}),
        )
        .await;
    assert_eq!(data["rerendered_pages_count"], 1);
    assert_eq!(data["skipped_pages_count"], 1);
    assert!(!c.out.join("2.png").exists());
    let m = load_manifest(&c.out);
    assert_eq!(m["pages"]["1.png"]["font_scale_pct"], 125);
    assert_eq!(m["pages"]["1.png"]["blocks"][1]["translated_text"], "");
    assert_eq!(
        image::open(c.out.join("1.png"))
            .unwrap()
            .to_rgb8()
            .get_pixel(215, 70)[0],
        14
    );
}
#[tokio::test]
async fn stopped_review_resumes_after_batch_resize_without_retranslating() {
    let mut c = Chapter::new("review-resume");
    let mut chapter = man();
    let fresh = TextBlock {
        original_text: "おはようございます".into(),
        translated_text: String::new(),
        ..block()
    };
    let edited = TextBlock {
        id: 2,
        translated_text: "Hand edit".into(),
        ..block()
    };
    chapter["pages"]["1.png"]["blocks"] = json!([fresh, edited]);
    save_manifest(&c.out, &chapter).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let started = Arc::new(tokio::sync::Notify::new());
    let signal = started.clone();
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = calls.clone();
    let app = axum::Router::new().route(
        "/api/chat",
        axum::routing::post(move |axum::Json(req): axum::Json<Value>| {
            let review = req.to_string().contains("Review these turns");
            let signal = signal.clone();
            let mut requests = log.lock().unwrap();
            requests.push(review);
            let block_first_review = review && requests.iter().filter(|&&flag| flag).count() == 1;
            async move {
                if block_first_review {
                    signal.notify_one();
                    std::future::pending::<()>().await;
                }
                let answer = if review { "Good morning." } else { "Hello." };
                axum::Json(json!({"message":{"content":json!({"0":answer}).to_string()}}))
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Arc::get_mut(&mut c.state).unwrap().translator = Arc::new(
        miko_translator::RustTranslator::with_base_dir(Some(url), Some(c.root.clone())),
    );
    {
        let mut cfg = c.state.config.write().unwrap();
        cfg.pipeline_mode = "ultra".into();
        cfg.ultra_proofread_mode = "full".into();
        cfg.fast_dict_enabled = false;
        cfg.batch_pages = 1;
    }
    let options = || {
        let mut opts = c.options("");
        opts.mock_text = None;
        opts.model_override = Some("ollama::local-test".into());
        opts
    };
    let job = tokio::spawn(process_chapter_folder_sync(c.state.clone(), options()));
    let wait = std::time::Duration::from_secs(8);
    tokio::time::timeout(wait, started.notified())
        .await
        .expect("review did not start");
    assert_eq!(
        c.state.folder_job.read().unwrap().live["activity"],
        "awaiting_response"
    );
    c.api("/folder_stop", Value::Null).await;
    let stopped = tokio::time::timeout(wait, job)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(stopped.status, "stopped");
    let draft = &load_manifest(&c.out)["pages"]["1.png"];
    assert_eq!(draft["pending_review_ids"], json!([1]));
    assert_eq!(draft["blocks"][0]["translated_text"], "Hello.");
    assert!(!c.out.join("1.png").exists());
    c.state.config.write().unwrap().batch_pages = 7;
    let report = process_chapter_folder_sync(c.state.clone(), options())
        .await
        .unwrap();
    assert_eq!(report.status, "completed");
    let done = &load_manifest(&c.out)["pages"]["1.png"];
    assert!(!done["pending_review_ids"]
        .as_array()
        .is_some_and(|v| !v.is_empty()));
    assert_eq!(done["blocks"][0]["translated_text"], "Good morning.");
    assert_eq!(done["blocks"][1]["translated_text"], "Hand edit");
    assert_eq!(
        process_chapter_folder_sync(c.state.clone(), options())
            .await
            .unwrap()
            .skipped,
        1
    );
    assert_eq!(*calls.lock().unwrap(), vec![false, true, true]);
    server.abort();
}

#[test]
fn cli_resume_and_force_are_distinct() {
    let c = Chapter::new("cli");
    let run = |mode: &str, reply: &str| {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_miko-studio-rs"))
            .arg("--base-dir")
            .arg(&c.root)
            .arg("--translate-folder")
            .arg(&c.src)
            .args(["--target-lang", "en", "--mock-text", reply, mode])
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        load_manifest(&c.out)["pages"]["1.png"]["blocks"][0]["translated_text"].clone()
    };
    assert_eq!(run("--resume", "First"), "First");
    assert_eq!(run("--resume", "Second"), "First");
    assert_eq!(run("--force-retranslate", "Second"), "Second");
}

#[tokio::test]
async fn missing_vision_model_returns_error_without_modifying_page() {
    let c = Chapter::new("vlm");
    c.state
        .config
        .write()
        .unwrap()
        .local_fallback_model_multilang = "ollama::no-vision".into();
    let (status, r) = c
        .request(
            "/translate_manual_region",
            json!({"source_path":c.src.join("1.png"),"bbox":[1,2,50,60],
        "use_vlm_ocr":true,"target_lang":"en","ollama_model":"ollama::local-test"}),
        )
        .await;
    assert_eq!(status, 502, "{r}");
    assert!(r["detail"].as_str().unwrap().contains("mmproj"));
    assert!(!c.out.join("1.png").exists());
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
    let recovery = c.state.db.folder_recovery().unwrap().unwrap();
    assert_eq!(recovery["run_id"], r["run_id"]);
    assert_eq!(recovery["request"]["selected_files"], json!(["1.png"]));
    let restored: TranslateFolderPayload =
        serde_json::from_value(recovery["request"].clone()).unwrap();
    assert_eq!(restored.target_lang.as_deref(), Some("en"));
    c.api("/folder_stop", Value::Null).await;
    let _finished = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        c.state.folder_slot.lock(),
    )
    .await
    .unwrap();
    let job = c.state.folder_job.read().unwrap();
    assert!(c.state.db.folder_recovery().unwrap().is_none());
    assert_eq!(job.status, "stopped");
    assert_eq!(job.live["run_id"], r["run_id"]);
    assert!(job.failed_files.is_empty());
    assert_eq!(job.done, 0);
}

#[tokio::test]
async fn gpu_reserve_is_saved_without_interrupting_the_device_queue() {
    let c = Chapter::new("reserve");
    let manager = c.state.translator.llamacpp();
    assert_eq!(manager.reserve_mib(), 2048);
    let _lease = manager.acquire_device("Контрольный запрос").await;
    for (input, expected) in [
        (4096, 4096),
        (3072, 3072),
        (512, 1024),
        (9500, 8192),
        (2048, 2048),
    ] {
        let result = c
            .api("/settings", json!({"llamacpp_reserve_mib":input}))
            .await;
        assert_eq!(result["llamacpp_reserve_mib"], expected);
        assert_eq!(manager.reserve_mib(), expected);
        assert_eq!(
            manager.device_status().owner.as_deref(),
            Some("Контрольный запрос")
        );
        let cfg = c.state.config.read().unwrap().clone();
        cfg.save_to_config_json(&c.root).unwrap();
        assert_eq!(
            miko_core::AppConfig::load_defaults_from_config_json(&c.root).llamacpp_reserve_mib,
            expected
        );
    }
}

#[tokio::test]
async fn recovery_survives_restart_and_ignores_stale_tabs() {
    let mut c = Chapter::new("recovery");
    let request = json!({"folder_path":c.src,"selected_files":["1.png"],"target_lang":"en","translation_profile":"local_only"});
    {
        let state = AppState::init(c.root.clone()).unwrap();
        state.db.begin_folder("a", &request, 1).unwrap();
        state.db.update_folder_progress("a", 1).unwrap();
        state.db.update_folder_progress("a", 0).unwrap();
    }
    c.state = AppState::init(c.root.clone()).unwrap();
    let (_, info) = c.send("GET", "/folder_recovery", Value::Null).await;
    assert_eq!(info["request"], request);
    assert_eq!(info["done"], 1);
    let slot = c.state.folder_slot.lock().await;
    assert_eq!(
        c.request("/folder_recovery", json!({"run_id":"a"})).await.0,
        409
    );
    drop(slot);
    c.state.db.begin_folder("b", &request, 1).unwrap();
    c.api("/folder_recovery", json!({"run_id":"a"})).await;
    assert_eq!(
        c.request(
            "/translate_folder",
            json!({"folder_path":c.src,"recovery_id":"a"})
        )
        .await
        .0,
        409
    );
    assert_eq!(
        c.state.db.folder_recovery().unwrap().unwrap()["run_id"],
        "b"
    );
    c.api("/folder_recovery", json!({"run_id":"b"})).await;
    assert!(c.state.db.folder_recovery().unwrap().is_none());
}
