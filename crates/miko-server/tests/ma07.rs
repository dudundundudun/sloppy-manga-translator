//! MA-07 Vision verification, incompatible/mismatched projector detection,
//! attachment limits/metadata stripping/inverse mapping, X02/X03/X16/X18, and
//! `--no-ai-vision` fallback tests.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use base64::Engine;
use miko_core::TextBlock;
use miko_server::{build_router, AppState};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::UNIX_EPOCH,
};
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8137";
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct Bench {
    root: PathBuf,
    folder: String,
    out_dir: PathBuf,
    state: Arc<AppState>,
    tab: &'static str,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn sha256_file(path: &Path) -> String {
    hex::encode(Sha256::digest(fs::read(path).expect("read file")))
}

fn file_stamp_json(path: &Path) -> Value {
    let meta = fs::metadata(path).expect("metadata");
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    json!(format!("{}-{mtime}", meta.len()))
}

fn make_png(w: u32, h: u32, fill: [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(w, h, image::Rgb(fill));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode png");
    out
}

/// Inserts a valid PNG tEXt chunk carrying a metadata marker before IEND to prove
/// that attachment re-encoding strips all metadata.
fn make_png_with_text_chunk(w: u32, h: u32, marker: &str) -> Vec<u8> {
    let base = make_png(w, h, [240, 240, 240]);
    // Insert right before the 12-byte IEND chunk
    let split = base.len() - 12;
    let mut data = b"Comment\0".to_vec();
    data.extend_from_slice(marker.as_bytes());
    let len = (data.len() as u32).to_be_bytes();
    let chunk_type = *b"tEXt";
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&chunk_type);
    crc_input.extend_from_slice(&data);
    let mut crc: u32 = 0xffff_ffff;
    for byte in crc_input {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    crc ^= 0xffff_ffff;

    let mut out = Vec::with_capacity(base.len() + 12 + data.len());
    out.extend_from_slice(&base[..split]);
    out.extend_from_slice(&len);
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(&data);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&base[split..]);
    out
}

impl Bench {
    fn new(tab: &'static str, model_file: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("miko-ma07-test-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("models/gguf")).unwrap();
        fs::create_dir_all(root.join("tools/llama_cpp")).unwrap();
        fs::create_dir_all(root.join("fonts")).unwrap();
        fs::File::create(root.join("models/gguf").join(model_file))
            .unwrap()
            .set_len(51 << 20)
            .unwrap();
        fs::write(root.join("tools/llama_cpp/llama-server.exe"), b"stub").unwrap();

        let book = root.join("book");
        let out_dir = root.join("book_RU");
        fs::create_dir_all(&book).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        let p1 = book.join("1.png");
        let p2 = book.join("2.png");
        let png1 = make_png_with_text_chunk(200, 300, "EXIF_MARKER_SECRET_MA07");
        let png2 = make_png(200, 300, [220, 230, 240]);
        fs::write(&p1, &png1).unwrap();
        fs::write(&p2, &png2).unwrap();
        fs::write(out_dir.join("1.png"), make_png(200, 300, [250, 250, 250])).unwrap();
        fs::write(out_dir.join("2.png"), &png2).unwrap();

        let state = AppState::init_in_memory(root.clone()).unwrap();
        {
            let mut cfg = state.config.write().unwrap();
            cfg.selected_model = format!("llamacpp::{model_file}");
            cfg.local_num_ctx = 4096;
        }
        state.allowed_roots.register_root(&book).unwrap();
        state.allowed_roots.register_root(&out_dir).unwrap();

        let b1 = TextBlock {
            id: 1,
            bbox: [10, 10, 180, 90],
            original_text: "誰が言ったの？".into(),
            translated_text: "Кто это сказал?".into(),
            ..Default::default()
        };
        let manifest = json!({
            "source_dir": book,
            "target_lang": "ru",
            "pages": {
                "1.png": {
                    "revision": 1,
                    "source_stamp": file_stamp_json(&p1),
                    "target_lang": "ru",
                    "blocks": [b1],
                    "history": []
                },
                "2.png": {
                    "revision": 1,
                    "source_stamp": file_stamp_json(&p2),
                    "target_lang": "ru",
                    "blocks": [],
                    "history": []
                }
            }
        });
        fs::write(
            out_dir.join(".translation_state.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        Self {
            root,
            folder: book.to_string_lossy().to_string(),
            out_dir,
            state,
            tab,
        }
    }

    async fn call(&self, path: &str, secret: &str, body: Value, expected: u16) -> Value {
        let mut req = Request::post(format!("/ai/{path}"))
            .header("host", "127.0.0.1:8137")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/"))
            .header("sec-fetch-site", "same-origin")
            .header("x-miko-tab", self.tab);
        if !secret.is_empty() {
            req = req.header("x-miko-session", secret);
        }
        let body_bytes = if body.is_null() {
            Body::empty()
        } else {
            req = req.header("content-type", "application/json");
            Body::from(body.to_string())
        };
        let response = build_router(self.state.clone())
            .oneshot(req.body(body_bytes).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(
            status,
            expected,
            "/ai/{path} expected {expected} got {status}: {}",
            String::from_utf8_lossy(&bytes)
        );
        if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        }
    }

    async fn session(&self) -> (String, String, Value) {
        let resp = build_router(self.state.clone())
            .oneshot(
                Request::post("/ai/session")
                    .header("host", "127.0.0.1:8137")
                    .header("origin", ORIGIN)
                    .header("referer", format!("{ORIGIN}/"))
                    .header("sec-fetch-site", "same-origin")
                    .header("x-miko-tab", self.tab)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), 204);
        let secret = resp.headers()["x-miko-session"]
            .to_str()
            .unwrap()
            .to_owned();
        let cap = self.call("capabilities", &secret, Value::Null, 200).await;
        let conv = cap["conversation_id"].as_str().unwrap().to_owned();
        (secret, conv, cap)
    }

    async fn open_scope(&self, secret: &str, conv: &str, through: Option<&str>) -> Value {
        let mut payload = json!({
            "conversation_id": conv,
            "folder_path": self.folder,
            "target_lang": "ru",
            "exclude": []
        });
        if let Some(t) = through {
            payload["through"] = json!(t);
        }
        self.call("story/open", secret, payload, 200).await
    }
}

#[tokio::test]
async fn ma07_vision_pair_states_mismatched_projector_and_x02_invalidation() {
    let model = "gemma-4-26B-A4B-it-test.Q6_K.gguf";
    let b = Bench::new("0102030405060708090a0b0c0d0e0f71", model);

    // 1. No mmproj -> Incompatible ("Несовместимо")
    let (secret, conv, cap0) = b.session().await;
    assert_eq!(cap0["vision"]["state"], "incompatible");
    assert_eq!(cap0["vision"]["label"], "Несовместимо");
    assert_eq!(cap0["features"]["vision"], false);

    // 2. Add mismatched 31B mmproj alongside 26B model -> STILL Incompatible + reported in mismatched_projectors!
    fs::write(
        b.root.join("models/gguf/gemma-4-31b-it.mmproj-Q8_0.gguf"),
        b"wrong-proj",
    )
    .unwrap();
    let cap_mismatch = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap_mismatch["vision"]["state"], "incompatible");
    assert!(cap_mismatch["vision"]["mismatched_projectors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v.as_str() == Some("gemma-4-31b-it.mmproj-Q8_0.gguf")));

    // 3. Add compatible 26B mmproj -> NotLoaded ("Не загружено"), unverified -> /ai/vision/ask returns 412!
    let good_proj = b
        .root
        .join("models/gguf/gemma-4-26B-A4B-it-test.mmproj-Q8_0.gguf");
    fs::write(&good_proj, b"good-26b-proj").unwrap();
    let cap_not_loaded = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap_not_loaded["vision"]["state"], "not_loaded");
    assert_eq!(cap_not_loaded["vision"]["label"], "Не загружено");
    assert_eq!(cap_not_loaded["features"]["vision"], false);

    b.open_scope(&secret, &conv, None).await;
    let att = b
        .call(
            "vision/attach",
            &secret,
            json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
            200,
        )
        .await;
    let att_id = att["attachment"]["attachment_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let unverified_ask = b
        .call(
            "vision/ask",
            &secret,
            json!({"conversation_id": conv, "intent": "who_speaks", "attachment_ids": [att_id]}),
            412,
        )
        .await;
    assert!(unverified_ask["detail"]
        .as_str()
        .unwrap()
        .contains("Текстовый режим продолжает работу"));

    // 4. Record verified probe -> Available ("Доступно"), features.vision = true
    b.state
        .translator
        .llamacpp()
        .record_vision_probe(&format!("llamacpp::{model}"), true, None);
    let cap_avail = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap_avail["vision"]["state"], "available");
    assert_eq!(cap_avail["vision"]["label"], "Доступно");
    assert_eq!(cap_avail["features"]["vision"], true);

    // 5. X02: Changing mmproj file bytes invalidates cached verification back to NotLoaded!
    fs::write(&good_proj, b"good-26b-proj-modified-version").unwrap();
    let cap_after_change = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap_after_change["vision"]["state"], "not_loaded");
    assert_eq!(cap_after_change["features"]["vision"], false);
}

#[tokio::test]
async fn ma07_attachments_original_result_crop_metadata_strip_remove_and_scope_clear() {
    let model = "gemma-4-26B-A4B-it-test.Q6_K.gguf";
    let b = Bench::new("0102030405060708090a0b0c0d0e0f72", model);
    let (secret, conv, _) = b.session().await;
    b.open_scope(&secret, &conv, None).await;

    let src1 = PathBuf::from(&b.folder).join("1.png");
    let orig_sha_before = sha256_file(&src1);
    assert!(
        fs::read(&src1)
            .unwrap()
            .windows(b"EXIF_MARKER_SECRET_MA07".len())
            .any(|w| w == b"EXIF_MARKER_SECRET_MA07"),
        "source PNG contains metadata marker"
    );

    // 1. Attach original, result (rev 1), and crop [40, 50, 140, 170]
    let a_orig = b
        .call(
            "vision/attach",
            &secret,
            json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
            200,
        )
        .await;
    let a_res = b
        .call(
            "vision/attach",
            &secret,
            json!({"conversation_id": conv, "page": "1.png", "basis": "result", "expected_revision": 1}),
            200,
        )
        .await;
    let a_crop = b
        .call(
            "vision/attach",
            &secret,
            json!({"conversation_id": conv, "page": "1.png", "basis": "original", "crop": [40, 50, 140, 170]}),
            200,
        )
        .await;

    // Thumbnail does NOT alter original file on disk, and strips EXIF/tEXt metadata!
    assert_eq!(sha256_file(&src1), orig_sha_before);
    let thumb_url = a_orig["attachment"]["thumbnail_data_url"].as_str().unwrap();
    let thumb_b64 = thumb_url.strip_prefix("data:image/jpeg;base64,").unwrap();
    let thumb_bytes = base64::engine::general_purpose::STANDARD
        .decode(thumb_b64)
        .unwrap();
    assert!(
        !thumb_bytes
            .windows(b"EXIF_MARKER_SECRET_MA07".len())
            .any(|w| w == b"EXIF_MARKER_SECRET_MA07"),
        "metadata marker must be stripped from re-encoded thumbnail"
    );

    assert_eq!(
        a_crop["attachment"]["transform"]["crop"],
        json!([40, 50, 140, 170])
    );
    assert_eq!(a_crop["attachment"]["transform"]["orig_width"], 200);
    assert_eq!(a_crop["attachment"]["transform"]["orig_height"], 300);
    assert_eq!(a_res["attachment"]["basis"], "result");

    // 2. List -> 3 attachments; remove 1 -> 2 attachments
    let list3 = b
        .call(
            "vision/list",
            &secret,
            json!({"conversation_id": conv}),
            200,
        )
        .await;
    assert_eq!(list3["attachments"].as_array().unwrap().len(), 3);

    let remove_id = a_res["attachment"]["attachment_id"].as_str().unwrap();
    let rm = b
        .call(
            "vision/remove",
            &secret,
            json!({"conversation_id": conv, "attachment_id": remove_id}),
            200,
        )
        .await;
    assert_eq!(rm["removed"], 1);
    let list2 = b
        .call(
            "vision/list",
            &secret,
            json!({"conversation_id": conv}),
            200,
        )
        .await;
    assert_eq!(list2["attachments"].as_array().unwrap().len(), 2);

    // 3. Re-opening scope clears ALL attachments automatically!
    b.open_scope(&secret, &conv, Some("1.png")).await;
    let list0 = b
        .call(
            "vision/list",
            &secret,
            json!({"conversation_id": conv}),
            200,
        )
        .await;
    assert_eq!(list0["attachments"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn ma07_x03_source_change_x18_scope_limits_and_mime_guards() {
    let model = "gemma-4-26B-A4B-it-test.Q6_K.gguf";
    let b = Bench::new("0102030405060708090a0b0c0d0e0f73", model);
    fs::write(
        b.root
            .join("models/gguf/gemma-4-26B-A4B-it-test.mmproj-Q8_0.gguf"),
        b"good-proj",
    )
    .unwrap();
    b.state
        .translator
        .llamacpp()
        .record_vision_probe(&format!("llamacpp::{model}"), true, None);

    let (secret, conv, _) = b.session().await;
    // Narrow scope to 1.png ONLY!
    b.open_scope(&secret, &conv, Some("1.png")).await;

    // X18: attaching 2.png outside narrowed scope -> 403; path traversal -> 400
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "2.png", "basis": "original"}),
        403,
    )
    .await;
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "../1.png", "basis": "original"}),
        400,
    )
    .await;

    // Invalid crop & wrong expected_revision -> 400 / 409
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "1.png", "basis": "original", "crop": [10, 10, 9999, 9999]}),
        400,
    )
    .await;
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "1.png", "basis": "result", "expected_revision": 99}),
        409,
    )
    .await;

    // Attach 4 times (limit=4), 5th rejected with 429!
    let mut first_id = String::new();
    for i in 0..4 {
        let r = b
            .call(
                "vision/attach",
                &secret,
                json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
                200,
            )
            .await;
        if i == 0 {
            first_id = r["attachment"]["attachment_id"]
                .as_str()
                .unwrap()
                .to_owned();
        }
    }
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
        429,
    )
    .await;

    // X03: Modifying 1.png bytes invalidates existing attachment on /ai/vision/ask -> 409!
    fs::write(
        PathBuf::from(&b.folder).join("1.png"),
        make_png(200, 300, [100, 100, 100]),
    )
    .unwrap();
    b.call(
        "vision/ask",
        &secret,
        json!({"conversation_id": conv, "intent": "what_is_written", "attachment_ids": [first_id]}),
        409,
    )
    .await;

    // Non-image MIME file rejected with 415
    b.call(
        "vision/remove",
        &secret,
        json!({"conversation_id": conv}),
        200,
    )
    .await;
    fs::write(
        PathBuf::from(&b.folder).join("1.png"),
        b"not a real image at all",
    )
    .unwrap();
    let manifest_p = b.out_dir.join(".translation_state.json");
    let mut m: Value = serde_json::from_slice(&fs::read(&manifest_p).unwrap()).unwrap();
    m["pages"]["1.png"]["source_stamp"] = file_stamp_json(&PathBuf::from(&b.folder).join("1.png"));
    fs::write(&manifest_p, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
        415,
    )
    .await;
}

#[tokio::test]
async fn ma07_x16_budget_and_no_ai_vision_kill_switch_preserves_text_mode() {
    let model = "gemma-4-26B-A4B-it-test.Q6_K.gguf";
    let b = Bench::new("0102030405060708090a0b0c0d0e0f74", model);
    fs::write(
        b.root
            .join("models/gguf/gemma-4-26B-A4B-it-test.mmproj-Q8_0.gguf"),
        b"good-proj",
    )
    .unwrap();
    let (secret, conv, _) = b.session().await;
    b.open_scope(&secret, &conv, None).await;

    // 1. Unverified story_observe -> 412 with explicit text_only_mode fallback
    let obs_unv = b
        .call(
            "vision/story_observe",
            &secret,
            json!({"conversation_id": conv, "pages": ["1.png", "2.png"]}),
            412,
        )
        .await;
    assert_eq!(obs_unv["data"]["text_only_mode"], true);

    // 2. --no-ai-vision kill switch disables all Vision routes (503) while keeping reading, actions & editorial!
    b.state.disable_vision();
    let cap = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap["features"]["vision"], false);
    assert_eq!(cap["vision"]["enabled"], false);
    assert_eq!(cap["features"]["reading"], true);
    assert_eq!(cap["features"]["actions"], true);
    assert_eq!(cap["features"]["editorial"], true);

    b.call(
        "vision/verify",
        &secret,
        json!({"conversation_id": conv}),
        503,
    )
    .await;
    b.call(
        "vision/attach",
        &secret,
        json!({"conversation_id": conv, "page": "1.png", "basis": "original"}),
        503,
    )
    .await;
    b.call(
        "vision/story_observe",
        &secret,
        json!({"conversation_id": conv, "pages": ["1.png"]}),
        503,
    )
    .await;
    let ro = b
        .call(
            "actions/read",
            &secret,
            json!({"conversation_id": conv, "intent_source": "user_ui", "action": "read_status", "args": {}}),
            200,
        )
        .await;
    assert_eq!(ro["action"], "read_status");
}
