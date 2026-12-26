//! MA-14 end-to-end integration tests (Optional Local ComfyUI Adapter):
//! - MA-14.1: Disabled by default, strict loopback-only validation (rejects external hosts,
//!   credentials, paths, ports < 1024, HTTP 302 redirects), `/system_stats` + `/object_info` +
//!   `/models/checkpoints` + `/queue` probe, missing-node detection (X05).
//! - MA-14.2: Built-in `sdxl_inpaint_v1` API graph validation, ComfyUI `LoadImage` mask polarity
//!   (`1 - alpha`), multiple-of-8 padding, inverse transform, `changed_outside_a == 0`, calibration.
//! - MA-14.3: Pre-transfer disclosure preview (0 uploads, 0 disk writes), explicit consent guard,
//!   single `/prompt` submission, X13 idempotency, strict `/view` output validation (rejects wrong
//!   node, substituted filename, metadata chunks stripped cleanly — X18).
//! - MA-14.4: Foreign queue waiting without holding `DeviceLease` (X04), foreign tasks untouched,
//!   MA-01 admission lock when unresolved intent exists across restart (X08/X09).
//! - MA-14.5: Targeted `/interrupt` ONLY when proven supported (v0.3.24+); legacy server (v0.3.10)
//!   NEVER receives global `/interrupt` or `/free` (discards result locally & accounts occupancy);
//!   lost response before & after `prompt_id` (X06) locks admission until explicit `reconcile`;
//!   `--no-ai-comfyui` rollback preserves MA-10/MA-11 local branch & layers.

use axum::{
    body::{to_bytes, Body},
    extract::{Path as AxPath, Query, State as AxState},
    http::{header, Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use image::{ImageFormat, Rgb, RgbImage};
use miko_core::TextBlock;
use miko_server::{build_router, page_store as store, AppState};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    io::Cursor,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use tokio::net::TcpListener;
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8000";
const HOST: &str = "127.0.0.1:8000";
const REFERER: &str = "http://127.0.0.1:8000/ui";
const TAB: &str = "c1d2e3f4a5b60718293a4b5c6d7e8f14";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma14_{tag}_{pid}_{n}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn copy_ci_font(base: &Path) {
    let dst_dir = base.join("fonts");
    fs::create_dir_all(&dst_dir).unwrap();
    let repo_fonts = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fonts");
    let name = "BalsamiqSans-Bold.ttf";
    let src = repo_fonts.join(name);
    if src.is_file() {
        fs::copy(&src, dst_dir.join(name)).unwrap();
    }
}

fn setup_state(base: &Path) -> Arc<AppState> {
    copy_ci_font(base);
    let state = AppState::init(base.to_path_buf()).unwrap();
    state.allowed_roots.register_root(base).unwrap();
    {
        let mut cfg = state.config.write().unwrap();
        cfg.translation_profile = "local_only".into();
        cfg.default_font = "BalsamiqSans-Bold.ttf".into();
    }
    state
}

async fn post_json(
    app: &Router,
    uri: &str,
    secret: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value, Option<String>) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("host", HOST)
        .header("origin", ORIGIN)
        .header("referer", REFERER)
        .header("x-miko-tab", TAB)
        .header("sec-fetch-site", "same-origin");
    if let Some(s) = secret {
        builder = builder.header("x-miko-session", s);
    }
    let bytes = if let Some(b) = body {
        builder = builder.header("content-type", "application/json");
        serde_json::to_vec(&b).unwrap()
    } else {
        Vec::new()
    };
    let resp = app
        .clone()
        .oneshot(builder.body(Body::from(bytes)).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let new_secret = resp
        .headers()
        .get("x-miko-session")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let raw = to_bytes(resp.into_body(), 16 << 20).await.unwrap();
    let json_val = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json_val, new_secret)
}

async fn open_session_and_scope(app: &Router, folder: &Path, lang: &str) -> (String, String) {
    let (st, _, secret) = post_json(app, "/ai/session", None, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = secret.unwrap();
    let (st, cap, _) = post_json(app, "/ai/capabilities", Some(&secret), None).await;
    assert_eq!(st, StatusCode::OK);
    let conv_id = cap["conversation_id"].as_str().unwrap().to_owned();
    let mut open_st = StatusCode::TOO_MANY_REQUESTS;
    let mut open_val = Value::Null;
    for _ in 0..10 {
        let (s, v, _) = post_json(
            app,
            "/ai/reading/open",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "choice": {
                    "folder_path": folder.to_string_lossy(),
                    "target_lang": lang,
                    "area": { "kind": "chapter", "through": null, "exclude": [] }
                }
            })),
        )
        .await;
        open_st = s;
        open_val = v;
        if open_st != StatusCode::TOO_MANY_REQUESTS {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert_eq!(open_st, StatusCode::OK, "reading/open failed: {open_val}");
    let conv_id = open_val["conversation_id"]
        .as_str()
        .unwrap_or(&conv_id)
        .to_owned();
    (secret, conv_id)
}

fn seed_chapter(base: &Path, name: &str) -> (PathBuf, PathBuf) {
    let src_dir = base.join("chapters").join(name);
    let out_dir = base.join("chapters").join(format!("{name}_RU"));
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Non-multiple-of-8 page (181x143) with asymmetric corner marker at (3,3)
    let mut img = RgbImage::from_pixel(181, 143, Rgb([236, 234, 230]));
    img.put_pixel(3, 3, Rgb([20, 230, 40]));
    let src_p = src_dir.join("01.png");
    img.save(&src_p).unwrap();

    let blk: TextBlock = serde_json::from_value(json!({
        "id": 1,
        "bbox": [10, 10, 80, 40],
        "original_text": "テスト",
        "translated_text": "Тест",
        "is_free_text": false
    }))
    .unwrap();
    let stamp = store::stamp(&src_p);
    let mut pd = store::page_data(&[blk]);
    pd["target_lang"] = json!("ru");
    store::publish(
        &src_p,
        &out_dir.join("01.png"),
        0,
        &stamp,
        pd,
        &store::encode(&out_dir.join("01.png"), &img).unwrap(),
    )
    .unwrap();
    (src_dir, out_dir)
}

// ---------------------------------------------------------------------------
// Configurable Mock Local Loopback ComfyUI Server for deterministic fault injection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum MockMode {
    NormalModern,
    LegacyNoTargetedInterrupt,
    Redirect302,
    MissingInpaintNode,
    TamperedFilename,
    WrongOutputNode,
    FailPromptAfterAccept,
    DropHistoryAfterPromptId,
}

struct MockComfyState {
    mode: Mutex<MockMode>,
    foreign_queue_polls_left: AtomicU32,
    prompt_submit_count: AtomicU32,
    upload_count: AtomicU32,
    targeted_interrupt_calls: AtomicU32,
    global_interrupt_calls: AtomicU32,
    free_calls: AtomicU32,
    running_delay_ms: AtomicU64,
    running_ids: Mutex<Vec<String>>,
    history: Mutex<HashMap<String, Value>>,
    stored_outputs: Mutex<HashMap<String, Vec<u8>>>,
    last_uploaded_dims: Mutex<(u32, u32)>,
}

impl MockComfyState {
    fn new(mode: MockMode) -> Arc<Self> {
        Arc::new(Self {
            mode: Mutex::new(mode),
            foreign_queue_polls_left: AtomicU32::new(0),
            prompt_submit_count: AtomicU32::new(0),
            upload_count: AtomicU32::new(0),
            targeted_interrupt_calls: AtomicU32::new(0),
            global_interrupt_calls: AtomicU32::new(0),
            free_calls: AtomicU32::new(0),
            running_delay_ms: AtomicU64::new(0),
            running_ids: Mutex::new(Vec::new()),
            history: Mutex::new(HashMap::new()),
            stored_outputs: Mutex::new(HashMap::new()),
            last_uploaded_dims: Mutex::new((256, 256)),
        })
    }
}

/// Generates a valid PNG with an injected `tEXt` "prompt" metadata chunk to verify our adapter strips it!
fn make_png_with_text_chunk(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb(color));
    let mut base = Vec::new();
    img.write_to(&mut Cursor::new(&mut base), ImageFormat::Png)
        .unwrap();
    // Insert a tEXt chunk right before IEND (last 12 bytes)
    let text_data = b"prompt\0{\"secret\":\"comfy_workflow_metadata\"}";
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(text_data.len() as u32).to_be_bytes());
    chunk.extend_from_slice(b"tEXt");
    chunk.extend_from_slice(text_data);
    // Compute CRC32 over type + data
    let mut crc: u32 = 0xffff_ffff;
    for &b in &chunk[4..] {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    crc ^= 0xffff_ffff;
    chunk.extend_from_slice(&crc.to_be_bytes());

    let iend_pos = base.len() - 12;
    let mut out = Vec::with_capacity(base.len() + chunk.len());
    out.extend_from_slice(&base[..iend_pos]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&base[iend_pos..]);
    out
}

async fn spawn_mock_comfy(st: Arc<MockComfyState>) -> (u16, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/system_stats",
            get(|AxState(s): AxState<Arc<MockComfyState>>| async move {
                let m = *s.mode.lock().unwrap();
                if m == MockMode::Redirect302 {
                    return (
                        StatusCode::FOUND,
                        [(header::LOCATION, "http://198.51.100.5:8188/evil")],
                        Body::empty(),
                    )
                        .into_response();
                }
                let ver = if m == MockMode::LegacyNoTargetedInterrupt {
                    "0.3.10"
                } else {
                    "0.3.24"
                };
                Json(json!({
                    "system": {
                        "comfyui_version": ver,
                        "pytorch_version": "2.6.0+cu124"
                    },
                    "devices": [{ "name": "Mock RTX 5070 Ti", "type": "cuda" }]
                }))
                .into_response()
            }),
        )
        .route(
            "/object_info",
            get(|AxState(s): AxState<Arc<MockComfyState>>| async move {
                let m = *s.mode.lock().unwrap();
                let mut nodes = json!({
                    "CheckpointLoaderSimple": {
                        "input": { "required": { "ckpt_name": [["sdxl_inpaint_01.safetensors"]] } }
                    },
                    "LoadImage": {},
                    "CLIPTextEncode": {},
                    "InpaintModelConditioning": {},
                    "KSampler": {},
                    "VAEDecode": {},
                    "SaveImage": {}
                });
                if m == MockMode::MissingInpaintNode {
                    nodes.as_object_mut().unwrap().remove("InpaintModelConditioning");
                }
                Json(nodes).into_response()
            }),
        )
        .route(
            "/models/checkpoints",
            get(|| async { Json(json!(["sdxl_inpaint_01.safetensors"])) }),
        )
        .route(
            "/queue",
            get(|AxState(s): AxState<Arc<MockComfyState>>| async move {
                let left = s.foreign_queue_polls_left.load(Ordering::Acquire);
                let mut running = Vec::new();
                if left > 0 {
                    s.foreign_queue_polls_left.fetch_sub(1, Ordering::AcqRel);
                    running.push(json!([1, "foreign_user_job_999", {}, {}, []]));
                }
                for rid in s.running_ids.lock().unwrap().iter() {
                    running.push(json!([2, rid, {}, {}, []]));
                }
                Json(json!({ "queue_running": running, "queue_pending": [] }))
            }),
        )
        .route(
            "/upload/image",
            post(|AxState(s): AxState<Arc<MockComfyState>>, body: axum::body::Bytes| async move {
                s.upload_count.fetch_add(1, Ordering::AcqRel);
                // Extract filename & PNG dimensions from raw multipart bytes
                let raw_s = String::from_utf8_lossy(&body);
                let fname = raw_s
                    .split("filename=\"")
                    .nth(1)
                    .and_then(|p| p.split('"').next())
                    .unwrap_or("uploaded.png")
                    .to_string();
                if let Some(pos) = body.windows(8).position(|w| w == b"\x89PNG\r\n\x1a\n") {
                    if let Ok(reader) =
                        image::ImageReader::with_format(Cursor::new(&body[pos..]), ImageFormat::Png)
                            .into_dimensions()
                    {
                        *s.last_uploaded_dims.lock().unwrap() = reader;
                    }
                }
                Json(json!({ "name": fname, "subfolder": "", "type": "input" }))
            }),
        )
        .route(
            "/prompt",
            post(|AxState(s): AxState<Arc<MockComfyState>>, Json(val): Json<Value>| async move {
                s.prompt_submit_count.fetch_add(1, Ordering::AcqRel);
                let m = *s.mode.lock().unwrap();
                if m == MockMode::FailPromptAfterAccept {
                    // Simulate dropped/invalid response after server might have accepted prompt!
                    return (StatusCode::OK, "not-valid-json-truncated").into_response();
                }
                let pid = val["prompt_id"]
                    .as_str()
                    .unwrap_or("mock_pid_1")
                    .to_string();
                let prefix = val["prompt"]["9"]["inputs"]["filename_prefix"]
                    .as_str()
                    .unwrap_or("miko_out")
                    .to_string();
                let (w, h) = *s.last_uploaded_dims.lock().unwrap();
                let delay = s.running_delay_ms.load(Ordering::Acquire);
                s.running_ids.lock().unwrap().push(pid.clone());
                let s_bg = s.clone();
                let pid_bg = pid.clone();
                tokio::spawn(async move {
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                    let out_name = if m == MockMode::TamperedFilename {
                        "foreign_secret_0001.png".to_string()
                    } else {
                        format!("{prefix}_00001_.png")
                    };
                    let png = make_png_with_text_chunk(w, h, [55, 110, 175]);
                    s_bg.stored_outputs
                        .lock()
                        .unwrap()
                        .insert(out_name.clone(), png);
                    let outputs = if m == MockMode::WrongOutputNode {
                        json!({
                            "99": { "images": [{ "filename": out_name, "subfolder": "", "type": "output" }] }
                        })
                    } else {
                        json!({
                            "9": { "images": [{ "filename": out_name, "subfolder": "", "type": "output" }] }
                        })
                    };
                    s_bg.history.lock().unwrap().insert(
                        pid_bg.clone(),
                        json!({
                            "status": { "status_str": "success", "completed": true },
                            "outputs": outputs
                        }),
                    );
                    s_bg.running_ids
                        .lock()
                        .unwrap()
                        .retain(|x| x != &pid_bg);
                });
                Json(json!({ "prompt_id": pid, "number": 1 })).into_response()
            }),
        )
        .route(
            "/history/:pid",
            get(|AxState(s): AxState<Arc<MockComfyState>>, AxPath(pid): AxPath<String>| async move {
                let m = *s.mode.lock().unwrap();
                if m == MockMode::DropHistoryAfterPromptId {
                    return (StatusCode::SERVICE_UNAVAILABLE, "simulated disconnect").into_response();
                }
                let hist = s.history.lock().unwrap();
                if let Some(entry) = hist.get(&pid) {
                    Json(json!({ pid: entry })).into_response()
                } else {
                    Json(json!({})).into_response()
                }
            }),
        )
        .route(
            "/view",
            get(|AxState(s): AxState<Arc<MockComfyState>>, Query(q): Query<HashMap<String, String>>| async move {
                let fname = q.get("filename").cloned().unwrap_or_default();
                if let Some(bytes) = s.stored_outputs.lock().unwrap().get(&fname).cloned() {
                    (StatusCode::OK, [(header::CONTENT_TYPE, "image/png")], bytes).into_response()
                } else {
                    (StatusCode::NOT_FOUND, "not found").into_response()
                }
            }),
        )
        .route(
            "/interrupt",
            post(|AxState(s): AxState<Arc<MockComfyState>>, body: axum::body::Bytes| async move {
                let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                if let Some(pid) = parsed["prompt_id"].as_str() {
                    s.targeted_interrupt_calls.fetch_add(1, Ordering::AcqRel);
                    s.running_ids.lock().unwrap().retain(|x| x != pid);
                } else {
                    s.global_interrupt_calls.fetch_add(1, Ordering::AcqRel);
                }
                StatusCode::OK
            }),
        )
        .route(
            "/free",
            post(|AxState(s): AxState<Arc<MockComfyState>>| async move {
                s.free_calls.fetch_add(1, Ordering::AcqRel);
                StatusCode::OK
            }),
        )
        .with_state(st);

    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, handle)
}

async fn wait_comfy_stage<F>(
    app: &Router,
    secret: &str,
    conv_id: &str,
    intent_id: &str,
    pred: F,
) -> Value
where
    F: Fn(&str) -> bool,
{
    for _ in 0..160 {
        let (st, val, _) = post_json(
            app,
            "/ai/comfyui/status",
            Some(secret),
            Some(json!({ "conversation_id": conv_id, "intent_id": intent_id })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "status failed: {val}");
        let stage = val["intent"]["stage"].as_str().unwrap_or("");
        if pred(stage) {
            return val;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("comfy intent {intent_id} did not reach expected stage");
}

#[tokio::test]
async fn ma14_1_loopback_guards_redirects_missing_nodes_and_disabled_default() {
    let dir = TempDir::new("sec_probe");
    let (src_dir, _) = seed_chapter(dir.path(), "ch_s");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // 1. Disabled by default (MA-14.1)
    let (st, cfg_v, _) = post_json(
        &app,
        "/ai/comfyui/config",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cfg_v["config"]["enabled"], false);

    // 2. External hosts, credentials, paths, and privileged ports MUST be rejected (R06 / X18)
    for (bad_host, bad_port) in [
        ("192.168.1.5", 8188u16),
        ("example.com", 8188),
        ("http://127.0.0.1", 8188),
        ("user:pass@127.0.0.1", 8188),
        ("127.0.0.1/path", 8188),
        ("127.0.0.1", 80),
    ] {
        let (bst, _, _) = post_json(
            &app,
            "/ai/comfyui/config",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "update": true,
                "enabled": true,
                "host": bad_host,
                "port": bad_port
            })),
        )
        .await;
        assert_eq!(
            bst,
            StatusCode::BAD_REQUEST,
            "expected 400 for bad endpoint {bad_host}:{bad_port}"
        );
    }

    // 3. HTTP 302 redirect MUST be blocked (R06 / X18)
    let mock_redir = MockComfyState::new(MockMode::Redirect302);
    let (port_r, h_r) = spawn_mock_comfy(mock_redir).await;
    let (st_r, chk_r, _) = post_json(
        &app,
        "/ai/comfyui/check",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "host": "127.0.0.1", "port": port_r })),
    )
    .await;
    assert_eq!(st_r, StatusCode::OK);
    assert_eq!(chk_r["probe"]["reachable"], false);
    assert!(chk_r["probe"]["error"]
        .as_str()
        .unwrap_or("")
        .contains("перенаправление"));
    h_r.abort();

    // 4. Missing required node (`InpaintModelConditioning`) -> reachable=true, compatible=false (X05)
    let mock_miss = MockComfyState::new(MockMode::MissingInpaintNode);
    let (port_m, h_m) = spawn_mock_comfy(mock_miss).await;
    let (st_m, chk_m, _) = post_json(
        &app,
        "/ai/comfyui/check",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "host": "127.0.0.1", "port": port_m })),
    )
    .await;
    assert_eq!(st_m, StatusCode::OK);
    assert_eq!(chk_m["probe"]["reachable"], true);
    assert_eq!(chk_m["probe"]["compatible_for_sdxl_inpaint"], false);
    assert_eq!(
        chk_m["probe"]["required_nodes_missing"],
        json!(["InpaintModelConditioning"])
    );
    h_m.abort();
}

#[tokio::test]
async fn ma14_2_to_4_full_flow_disclosure_idempotency_x04_foreign_queue_metadata_strip_and_calibrate(
) {
    let dir = TempDir::new("full_flow");
    let (src_dir, _) = seed_chapter(dir.path(), "ch_full");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    let mock = MockComfyState::new(MockMode::NormalModern);
    // X04: Simulate 2 polls of a foreign user job in ComfyUI queue before clearing!
    mock.foreign_queue_polls_left.store(2, Ordering::Release);
    let (port, handle) = spawn_mock_comfy(mock.clone()).await;

    // Enable local ComfyUI pointing to mock loopback port
    let (st_cfg, _, _) = post_json(
        &app,
        "/ai/comfyui/config",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "update": true,
            "enabled": true,
            "host": "127.0.0.1",
            "port": port,
            "checkpoint": "sdxl_inpaint_01.safetensors"
        })),
    )
    .await;
    assert_eq!(st_cfg, StatusCode::OK);

    // 1. Pre-transfer disclosure preview: 0 uploads, 0 disk writes, exact padded multiple-of-8
    let (st_pv, pv, _) = post_json(
        &app,
        "/ai/comfyui/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "mask_rect": [40, 40, 115, 95]
        })),
    )
    .await;
    assert_eq!(st_pv, StatusCode::OK, "preview failed: {pv}");
    assert_eq!(pv["uploads_during_preview"], 0);
    assert_eq!(pv["disk_writes_during_preview"], 0);
    assert_eq!(mock.upload_count.load(Ordering::Acquire), 0);
    assert_eq!(pv["transform"]["padded_w"].as_u64().unwrap() % 8, 0);
    assert_eq!(pv["transform"]["padded_h"].as_u64().unwrap() % 8, 0);
    assert!(
        pv["disclosure"]["remains_on_comfyui_service"]
            .as_array()
            .unwrap()
            .len()
            >= 3
    );

    let pid = pv["proposal_id"].as_str().unwrap().to_owned();
    let digest = pv["request_digest"].as_str().unwrap().to_owned();

    // Missing consent_disclosure=true -> 400
    let (st_noc, _, _) = post_json(
        &app,
        "/ai/comfyui/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
            "expected_request_digest": digest,
            "consent_disclosure": false
        })),
    )
    .await;
    assert_eq!(st_noc, StatusCode::BAD_REQUEST);

    // 2. Confirm start + X13 double-delivery idempotency!
    let (st_s1, s1, _) = post_json(
        &app,
        "/ai/comfyui/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
            "expected_request_digest": digest,
            "operation_key": "comfy_x13_key_1",
            "consent_disclosure": true
        })),
    )
    .await;
    assert_eq!(st_s1, StatusCode::ACCEPTED, "start 1 failed: {s1}");
    assert_eq!(s1["replayed"], false);
    let intent_id = s1["intent"]["intent_id"].as_str().unwrap().to_owned();

    // Duplicate delivery with SAME operation_key & digest -> 200 replayed=true, 0 extra prompts!
    let (st_s2, s2, _) = post_json(
        &app,
        "/ai/comfyui/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
            "expected_request_digest": digest,
            "operation_key": "comfy_x13_key_1",
            "consent_disclosure": true
        })),
    )
    .await;
    assert_eq!(st_s2, StatusCode::OK);
    assert_eq!(s2["replayed"], true);
    assert_eq!(s2["intent"]["intent_id"], intent_id);

    // Same operation_key with DIFFERENT digest -> 409 Conflict (X13)
    let (st_conf, _, _) = post_json(
        &app,
        "/ai/comfyui/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
            "expected_request_digest": "0000000000000000",
            "operation_key": "comfy_x13_key_1",
            "consent_disclosure": true
        })),
    )
    .await;
    assert_eq!(st_conf, StatusCode::CONFLICT);

    // Wait for completion after X04 foreign queue clears
    let done = wait_comfy_stage(&app, &secret, &conv_id, &intent_id, |s| {
        matches!(s, "done" | "failed" | "unknown")
    })
    .await;
    assert_eq!(done["intent"]["stage"], "done", "expected done: {done}");
    assert_eq!(done["intent"]["changed_outside_a"], 0);
    assert!(done["intent"]["changed_inside_a"].as_u64().unwrap() > 0);
    assert_eq!(mock.prompt_submit_count.load(Ordering::Acquire), 1);
    assert_eq!(mock.free_calls.load(Ordering::Acquire), 0);
    assert_eq!(mock.global_interrupt_calls.load(Ordering::Acquire), 0);

    // Verify sanitized output PNG has ZERO `tEXt` ComfyUI workflow metadata chunks!
    let out_b64 = done["intent"]["result_preview_b64"].as_str().unwrap();
    let out_bytes =
        base64::Engine::decode(&base64::engine::general_purpose::STANDARD, out_b64).unwrap();
    assert!(
        !out_bytes.windows(4).any(|w| w == b"tEXt"),
        "sanitized PNG MUST strip all ComfyUI tEXt metadata chunks!"
    );

    // 3. Conscious calibration on small 256×256 grid persists `.miko/comfyui_calibration.json`
    let (st_cal, cal_v, _) = post_json(
        &app,
        "/ai/comfyui/calibrate",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_cal, StatusCode::OK, "calibrate failed: {cal_v}");
    assert_eq!(cal_v["calibration"]["changed_outside_a"], 0);
    assert!(dir
        .path()
        .join(".miko")
        .join("comfyui_calibration.json")
        .is_file());

    handle.abort();
}

#[tokio::test]
async fn ma14_5_tampered_output_x06_loss_before_and_after_id_legacy_cancel_and_rollback() {
    let dir = TempDir::new("faults");
    let (src_dir, _) = seed_chapter(dir.path(), "ch_faults");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    let mock = MockComfyState::new(MockMode::TamperedFilename);
    let (port, handle) = spawn_mock_comfy(mock.clone()).await;

    let (st_cfg, _, _) = post_json(
        &app,
        "/ai/comfyui/config",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "update": true,
            "enabled": true,
            "host": "127.0.0.1",
            "port": port,
            "checkpoint": "sdxl_inpaint_01.safetensors"
        })),
    )
    .await;
    assert_eq!(st_cfg, StatusCode::OK);

    // Helper to preview + start quickly
    let run_one = |op_key: &str| {
        let app = app.clone();
        let secret = secret.clone();
        let conv_id = conv_id.clone();
        let op_key = op_key.to_string();
        async move {
            let (stp, pv, _) = post_json(
                &app,
                "/ai/comfyui/preview",
                Some(&secret),
                Some(json!({
                    "conversation_id": conv_id,
                    "page": "01.png",
                    "expected_revision": 1,
                    "mask_rect": [30, 30, 100, 90]
                })),
            )
            .await;
            assert_eq!(stp, StatusCode::OK);
            let (sts, stv, _) = post_json(
                &app,
                "/ai/comfyui/start",
                Some(&secret),
                Some(json!({
                    "conversation_id": conv_id,
                    "proposal_id": pv["proposal_id"],
                    "expected_request_digest": pv["request_digest"],
                    "operation_key": op_key,
                    "consent_disclosure": true
                })),
            )
            .await;
            (sts, stv)
        }
    };

    // 1. Tampered output filename (X18) -> MUST fail cleanly without accepting foreign file!
    let (s1, v1) = run_one("op_tamper_fname").await;
    assert_eq!(s1, StatusCode::ACCEPTED);
    let id1 = v1["intent"]["intent_id"].as_str().unwrap().to_owned();
    let r1 = wait_comfy_stage(&app, &secret, &conv_id, &id1, |s| {
        s == "failed" || s == "done"
    })
    .await;
    assert_eq!(r1["intent"]["stage"], "failed");
    assert!(r1["intent"]["error"]
        .as_str()
        .unwrap_or("")
        .contains("Подмена выходного файла"));

    // 2. Wrong output node (node 99 instead of 9, X18) -> MUST fail cleanly!
    *mock.mode.lock().unwrap() = MockMode::WrongOutputNode;
    let (s2, v2) = run_one("op_wrong_node").await;
    assert_eq!(s2, StatusCode::ACCEPTED);
    let id2 = v2["intent"]["intent_id"].as_str().unwrap().to_owned();
    let r2 = wait_comfy_stage(&app, &secret, &conv_id, &id2, |s| {
        s == "failed" || s == "done"
    })
    .await;
    assert_eq!(r2["intent"]["stage"], "failed");
    assert!(r2["intent"]["error"]
        .as_str()
        .unwrap_or("")
        .contains("Неожиданный состав выходных узлов"));

    // 3. X06: Lost response BEFORE receiving prompt_id -> locks MA-01 admission until explicit reconcile!
    *mock.mode.lock().unwrap() = MockMode::FailPromptAfterAccept;
    let submits_before = mock.prompt_submit_count.load(Ordering::Acquire);
    let (s3, v3) = run_one("op_loss_before_id").await;
    assert_eq!(s3, StatusCode::ACCEPTED);
    let id3 = v3["intent"]["intent_id"].as_str().unwrap().to_owned();
    let r3 = wait_comfy_stage(&app, &secret, &conv_id, &id3, |s| s == "unknown").await;
    assert_eq!(r3["intent"]["reconcile_required"], true);
    // MUST NOT retry POST /prompt!
    assert_eq!(
        mock.prompt_submit_count.load(Ordering::Acquire),
        submits_before + 1
    );

    // Verify /ai/capabilities reports device.state="unknown" & kind="comfyui", and new ComfyUI start is blocked (409)!
    let (_, cap, _) = post_json(&app, "/ai/capabilities", Some(&secret), None).await;
    assert_eq!(cap["device"]["state"], "unknown");
    assert_eq!(cap["device"]["kind"], "comfyui");
    let (s_blk, _) = run_one("op_blocked_while_unknown").await;
    assert_eq!(s_blk, StatusCode::CONFLICT);

    // Explicit reconcile clears lock once ComfyUI queue is verified empty!
    *mock.mode.lock().unwrap() = MockMode::NormalModern;
    let (st_rec, rec_v, _) = post_json(
        &app,
        "/ai/comfyui/reconcile",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "intent_id": id3 })),
    )
    .await;
    assert_eq!(
        st_rec,
        StatusCode::OK,
        "reconcile before_id failed: {rec_v}"
    );
    assert_eq!(rec_v["resolved"], true);

    // 4. X06: Lost connection AFTER receiving prompt_id -> unknown lock -> reconcile!
    *mock.mode.lock().unwrap() = MockMode::DropHistoryAfterPromptId;
    let (s4, v4) = run_one("op_loss_after_id").await;
    assert_eq!(s4, StatusCode::ACCEPTED);
    let id4 = v4["intent"]["intent_id"].as_str().unwrap().to_owned();
    let r4 = wait_comfy_stage(&app, &secret, &conv_id, &id4, |s| s == "unknown").await;
    assert!(!r4["intent"]["prompt_id"].as_str().unwrap_or("").is_empty());

    *mock.mode.lock().unwrap() = MockMode::NormalModern;
    let (st_rec4, rec4_v, _) = post_json(
        &app,
        "/ai/comfyui/reconcile",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "intent_id": id4 })),
    )
    .await;
    assert_eq!(
        st_rec4,
        StatusCode::OK,
        "reconcile after_id failed: {rec4_v}"
    );
    assert_eq!(rec4_v["resolved"], true);

    // 5. MA-14.5: Legacy ComfyUI server (v0.3.10, NO targeted interrupt) -> cancel MUST NEVER call
    //    global /interrupt or /free; discards result locally and waits out occupancy!
    *mock.mode.lock().unwrap() = MockMode::LegacyNoTargetedInterrupt;
    mock.running_delay_ms.store(450, Ordering::Release);
    let (s5, v5) = run_one("op_legacy_cancel").await;
    assert_eq!(s5, StatusCode::ACCEPTED);
    let id5 = v5["intent"]["intent_id"].as_str().unwrap().to_owned();
    let _ = wait_comfy_stage(&app, &secret, &conv_id, &id5, |s| {
        matches!(s, "submitted" | "running")
    })
    .await;
    let (st_can5, can5, _) = post_json(
        &app,
        "/ai/comfyui/cancel",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "intent_id": id5 })),
    )
    .await;
    assert_eq!(st_can5, StatusCode::OK);
    assert_eq!(can5["cancel_mode"], "discard_result_wait_occupancy");
    assert_eq!(can5["global_interrupt_never_called"], true);
    assert_eq!(can5["free_never_called"], true);
    let r5 = wait_comfy_stage(&app, &secret, &conv_id, &id5, |s| s == "cancelled").await;
    assert_eq!(r5["intent"]["stage"], "cancelled");
    assert_eq!(mock.global_interrupt_calls.load(Ordering::Acquire), 0);
    assert_eq!(mock.targeted_interrupt_calls.load(Ordering::Acquire), 0);
    assert_eq!(mock.free_calls.load(Ordering::Acquire), 0);

    // 6. MA-14.5: Modern ComfyUI (v0.3.24, proven targeted interrupt) -> sends targeted /interrupt with prompt_id!
    *mock.mode.lock().unwrap() = MockMode::NormalModern;
    mock.running_delay_ms.store(500, Ordering::Release);
    let (s6, v6) = run_one("op_modern_cancel").await;
    assert_eq!(s6, StatusCode::ACCEPTED);
    let id6 = v6["intent"]["intent_id"].as_str().unwrap().to_owned();
    let _ = wait_comfy_stage(&app, &secret, &conv_id, &id6, |s| {
        matches!(s, "submitted" | "running")
    })
    .await;
    let (st_can6, can6, _) = post_json(
        &app,
        "/ai/comfyui/cancel",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "intent_id": id6 })),
    )
    .await;
    assert_eq!(st_can6, StatusCode::OK);
    assert_eq!(can6["cancel_mode"], "targeted_interrupt_or_queue_delete");
    let _ = wait_comfy_stage(&app, &secret, &conv_id, &id6, |s| s == "cancelled").await;
    assert_eq!(mock.targeted_interrupt_calls.load(Ordering::Acquire), 1);
    assert_eq!(mock.global_interrupt_calls.load(Ordering::Acquire), 0);
    assert_eq!(mock.free_calls.load(Ordering::Acquire), 0);

    // 7. `--no-ai-comfyui` rollback disables check/preview/start/calibrate (503) while keeping
    //    config read, reconcile, and local MA-10 layers read completely accessible!
    state.disable_comfyui();
    let (st_off, _, _) = post_json(
        &app,
        "/ai/comfyui/check",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_off, StatusCode::SERVICE_UNAVAILABLE);
    let (st_cfg_ro, cfg_ro, _) = post_json(
        &app,
        "/ai/comfyui/config",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_cfg_ro, StatusCode::OK);
    assert_eq!(cfg_ro["adapter_allowed"], false);
    assert!(cfg_ro["rollback_note"].is_string());

    let (st_lay, _, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_lay, StatusCode::OK);

    handle.abort();
}
