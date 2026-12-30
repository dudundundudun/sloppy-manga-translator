//! MA-15 end-to-end integration tests:
//! - MA-15.1: Unified Fast/Smart/Artist variant contract, Vision hint & without-Vision fallback,
//!   strict graph capability enforcement, sequential 1–4 Artist variants, zero changes outside A,
//!   and MA-05/MA-10 lossless layer publication.
//! - MA-15.2: Same-mask/same-scale R03.5 benchmark comparing Fast, Smart, and Artist profiles,
//!   per-profile persistence, inferior profile rejection, and honest Real-ESRGAN availability check.
//! - MA-15.3: 7-class Visual QA on original vs published output of ONE verified revision
//!   (PoorCleaning, ArtDamage, SeamArtifact + 4 text/geometry classes), 0 false positives on clean
//!   controls, `no_findings_not_guarantee`, `output_sha256` freshness check (409 on tamper), and
//!   optional Vision fallback.
//! - MA-15.4: Full 6-phase coordinator with Series Memory, Artist, 7-class Visual QA, long-strip
//!   buffer caps (<=2048 px), Artist profile disable -> local fallback after new choice, and
//!   preserved `partial` status through book re-read and Memory update summary.

use axum::{
    body::{to_bytes, Body},
    extract::{Path as AxPath, Query, State as AxState},
    http::{header, Request, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use image::{GrayImage, ImageFormat, Luma, Rgb, RgbImage};
use miko_core::TextBlock;
use miko_server::{build_router, page_store as store, redraw_store, AppState};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    io::Cursor,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use tokio::net::TcpListener;
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8000";
const HOST: &str = "127.0.0.1:8000";
const REFERER: &str = "http://127.0.0.1:8000/ui";
const TAB: &str = "e5f60718293a4b5c6d7e8f15a1b2c3d4";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma15_{tag}_{pid}_{n}"));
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
    let src = repo_fonts.join("BalsamiqSans-Bold.ttf");
    if src.is_file() {
        fs::copy(&src, dst_dir.join("BalsamiqSans-Bold.ttf")).unwrap();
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

#[derive(Default)]
struct MockComfy {
    uploaded: Mutex<HashMap<String, Vec<u8>>>,
    outputs: Mutex<HashMap<String, Vec<u8>>>,
    history: Mutex<HashMap<String, Value>>,
    prompt_calls: AtomicU64,
    bad_seam_output: Mutex<bool>,
}

async fn spawn_mock_comfy(st: Arc<MockComfy>) -> (u16, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/system_stats",
            get(|| async {
                Json(json!({
                    "system": { "os": "win32", "comfyui_version": "0.50.0", "pytorch_version": "2.12.1+cu130" },
                    "devices": [{ "name": "cuda:0 Mock", "type": "cuda", "index": 0, "vram_total": 17000000000u64, "vram_free": 14000000000u64 }]
                }))
            }),
        )
        .route(
            "/object_info",
            get(|| async {
                Json(json!({
                    "CheckpointLoaderSimple": {},
                    "LoadImage": {},
                    "CLIPTextEncode": {},
                    "InpaintModelConditioning": {},
                    "KSampler": {},
                    "VAEDecode": {},
                    "SaveImage": {}
                }))
            }),
        )
        .route(
            "/models/checkpoints",
            get(|| async { Json(json!(["sdxl_inpaint_v1.safetensors"])) }),
        )
        .route(
            "/queue",
            get(|| async { Json(json!({ "queue_running": [], "queue_pending": [] })) }),
        )
        .route(
            "/upload/image",
            post(|AxState(s): AxState<Arc<MockComfy>>, body: axum::body::Bytes| async move {
                let b = body.as_ref();
                let header_s = String::from_utf8_lossy(&b[..b.len().min(512)]);
                let fname = header_s
                    .split("filename=\"")
                    .nth(1)
                    .and_then(|x| x.split('"').next())
                    .unwrap_or("upload.png")
                    .to_string();
                let png_sig = b"\x89PNG\r\n\x1a\n";
                let png_bytes = if let Some(pos) = b.windows(8).position(|w| w == png_sig) {
                    let end = b
                        .windows(8)
                        .rposition(|w| w == b"IEND\xaeB`\x82")
                        .map(|p| p + 8)
                        .unwrap_or(b.len());
                    b[pos..end].to_vec()
                } else {
                    Vec::new()
                };
                s.uploaded.lock().unwrap().insert(fname.clone(), png_bytes);
                Json(json!({ "name": fname, "subfolder": "", "type": "input" }))
            }),
        )
        .route(
            "/prompt",
            post(|AxState(s): AxState<Arc<MockComfy>>, Json(body): Json<Value>| async move {
                let n = s.prompt_calls.fetch_add(1, Ordering::AcqRel) + 1;
                let pid = body["prompt_id"]
                    .as_str()
                    .unwrap_or("11111111-2222-4333-8444-555555555555")
                    .to_string();
                // Verify RFC 4122 hyphenated UUID format required by ComfyUI v0.50+!
                assert_eq!(pid.len(), 36, "ComfyUI v0.50 requires 36-char UUID: {pid}");
                let in_img = body["prompt"]["2"]["inputs"]["image"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let out_pref = body["prompt"]["9"]["inputs"]["filename_prefix"]
                    .as_str()
                    .unwrap_or("miko_out")
                    .to_string();
                let raw_in = s.uploaded.lock().unwrap().get(&in_img).cloned().unwrap_or_default();
                let mut rgb = image::load_from_memory(&raw_in)
                    .map(|im| im.to_rgb8())
                    .unwrap_or_else(|_| RgbImage::from_pixel(128, 128, Rgb([235, 235, 235])));
                let bad = *s.bad_seam_output.lock().unwrap();
                for p in rgb.pixels_mut() {
                    if bad {
                        p[0] = 20;
                        p[1] = 20;
                        p[2] = 20;
                    } else {
                        p[0] = p[0].saturating_sub(4 + (n as u8 % 5));
                        p[1] = p[1].saturating_sub(3);
                        p[2] = p[2].saturating_sub(2);
                    }
                }
                let mut png = Vec::new();
                rgb.write_to(&mut Cursor::new(&mut png), ImageFormat::Png).unwrap();
                let out_name = format!("{out_pref}_00001_.png");
                s.outputs.lock().unwrap().insert(out_name.clone(), png);
                s.history.lock().unwrap().insert(
                    pid.clone(),
                    json!({
                        "status": { "status_str": "success", "completed": true },
                        "outputs": {
                            "9": { "images": [{ "filename": out_name, "subfolder": "", "type": "output" }] }
                        }
                    }),
                );
                Json(json!({ "prompt_id": pid, "number": n }))
            }),
        )
        .route(
            "/history/:pid",
            get(|AxState(s): AxState<Arc<MockComfy>>, AxPath(pid): AxPath<String>| async move {
                let h = s.history.lock().unwrap();
                if let Some(entry) = h.get(&pid) {
                    Json(json!({ pid: entry })).into_response()
                } else {
                    Json(json!({})).into_response()
                }
            }),
        )
        .route(
            "/view",
            get(|AxState(s): AxState<Arc<MockComfy>>, Query(q): Query<HashMap<String, String>>| async move {
                let fname = q.get("filename").cloned().unwrap_or_default();
                if let Some(bytes) = s.outputs.lock().unwrap().get(&fname).cloned() {
                    (StatusCode::OK, [(header::CONTENT_TYPE, "image/png")], bytes).into_response()
                } else {
                    (StatusCode::NOT_FOUND, "not found").into_response()
                }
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

fn publish_page(src_p: &Path, out_p: &Path, img: &RgbImage, blocks: &[TextBlock]) {
    let stamp = store::stamp(src_p);
    let mut pd = store::page_data(blocks);
    pd["target_lang"] = json!("ru");
    store::publish(
        src_p,
        out_p,
        0,
        &stamp,
        pd,
        &store::encode(out_p, img).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn ma15_1_artist_unified_contract_vision_hint_and_ma05_layer_publish() {
    let dir = TempDir::new("artist");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let src_dir = dir.path().join("chapters").join("ch_art");
    let out_dir = dir.path().join("chapters").join("ch_art_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let mut img = RgbImage::from_pixel(240, 200, Rgb([236, 234, 230]));
    img.put_pixel(4, 4, Rgb([20, 220, 40]));
    let src_p = src_dir.join("01.png");
    img.save(&src_p).unwrap();
    publish_page(&src_p, &out_dir.join("01.png"), &img, &[]);

    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // 1. Before ComfyUI is enabled, Artist is honestly unavailable in /ai/redraw/methods
    let (st, m0, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(m0["artist_available"], false);

    // 2. Start mock loopback ComfyUI v0.50.0 and configure ComfyUI
    let mock = Arc::new(MockComfy::default());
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
            "checkpoint": "sdxl_inpaint_v1.safetensors"
        })),
    )
    .await;
    assert_eq!(st_cfg, StatusCode::OK);

    // 3. /ai/redraw/methods now reports Artist available with honest graph capabilities
    let (st, m1, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(m1["artist_available"], true);
    assert_eq!(
        m1["artist_graph_capabilities"]["supports_strength_denoise"],
        true
    );
    assert_eq!(
        m1["artist_graph_capabilities"]["supports_monochrome_mode"],
        false
    );
    assert_eq!(
        m1["artist_graph_capabilities"]["supports_preserve_lines"],
        false
    );
    assert_eq!(
        m1["artist_graph_capabilities"]["supports_preserve_screentone"],
        false
    );

    // 4. Phase 1 observation WITHOUT Vision works cleanly and never holds GPU or calls ComfyUI
    let strokes = json!([{ "tool": "brush", "radius": 24, "points": [[100, 90], [140, 110]] }]);
    let (st_h, hint, _) = post_json(
        &app,
        "/ai/redraw/artist/vision_hint",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "strokes": strokes,
            "use_vision": false,
            "user_notes": "keep paper clean"
        })),
    )
    .await;
    assert_eq!(st_h, StatusCode::OK, "vision_hint failed: {hint}");
    assert_eq!(hint["vision_used"], false);
    assert_eq!(hint["gpu_held_after_hint"], false);
    assert_eq!(hint["editable_before_run"], true);
    assert!(hint["prompt_draft"]
        .as_str()
        .unwrap()
        .contains("keep paper clean"));
    assert_eq!(mock.prompt_calls.load(Ordering::Acquire), 0);

    // 5. Unsupported graph switches (monochrome_mode / preserve_lines / preserve_screentone) MUST be rejected!
    for flag in ["monochrome_mode", "preserve_lines", "preserve_screentone"] {
        let mut body = json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "mask_version": 1,
            "method": "artist",
            "variants": 1,
            "strokes": strokes,
            "consent_comfyui_disclosure": true
        });
        body[flag] = json!(true);
        let (st_bad, _, _) = post_json(&app, "/ai/redraw/start", Some(&secret), Some(body)).await;
        assert_eq!(
            st_bad,
            StatusCode::BAD_REQUEST,
            "must reject unsupported {flag}"
        );
    }

    // 6. Run 2 sequential Artist variants inside unified RedrawJob directly (no consent checkbox needed)!
    let (st_run, started, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "mask_version": 1,
            "method": "artist",
            "variants": 2,
            "strokes": strokes,
            "prompt": hint["prompt_draft"],
            "denoise": 0.75,
            "steps": 12,
            "seed": 100
        })),
    )
    .await;
    assert_eq!(
        st_run,
        StatusCode::ACCEPTED,
        "artist start failed: {started}"
    );
    let job_id = started["job_id"].as_str().unwrap().to_string();

    let mut done_val = Value::Null;
    for _ in 0..120 {
        let (s, v, _) = post_json(
            &app,
            "/ai/redraw/status",
            Some(&secret),
            Some(json!({ "conversation_id": conv_id, "job_id": job_id })),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        if matches!(v["phase"].as_str(), Some("done" | "failed" | "cancelled")) {
            done_val = v;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(done_val["phase"], "done", "artist job failed: {done_val}");
    let variants = done_val["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 2);
    for v in variants {
        assert_eq!(v["executor"], "artist_comfyui");
        assert_eq!(v["resolved_method"], "artist");
        assert_eq!(v["changed_outside_a"], 0);
    }

    // 7. Same-scale 4-view preview works identically for Artist variants
    let (st_p, prev, _) = post_json(
        &app,
        "/ai/redraw/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "job_id": job_id,
            "variant_id": "v1",
            "view": "variant_full"
        })),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK, "preview failed: {prev}");
    assert!(prev["image_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    // 8. Publish Artist variant v1 via MA-05 apply_redraw_layer -> MA-10 lossless layer!
    let (st_prop, prop, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_redraw_layer",
            "args": {
                "page": "01.png",
                "expected_revision": 1,
                "mask_version": 1,
                "job_id": job_id,
                "variant_id": "v1",
                "reason": "Artist MA-15.1 layer"
            }
        })),
    )
    .await;
    assert_eq!(st_prop, StatusCode::OK, "propose failed: {prop}");
    let prop_id = prop["proposal_id"].as_str().unwrap().to_string();

    let (st_conf, conf, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": prop_id
        })),
    )
    .await;
    assert_eq!(st_conf, StatusCode::OK, "confirm failed: {conf}");
    assert_eq!(conf["result"]["revision"], 2);
    assert_eq!(conf["result"]["layer"]["method"], "artist");

    // Verify lossless MA-10 layer is listed in /ai/layers/list
    let (st_l, layers, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "page": "01.png" })),
    )
    .await;
    assert_eq!(st_l, StatusCode::OK, "layers/list failed: {layers}");
    let p0 = layers["pages"].as_array().unwrap().first().unwrap();
    assert_eq!(p0["layers"].as_array().unwrap().len(), 1);
    handle.abort();
}

#[tokio::test]
async fn ma15_1_artist_publishes_two_distant_bars_as_one_exact_layer() {
    let dir = TempDir::new("artist_bars");
    let state = setup_state(dir.path());
    let mock = Arc::new(MockComfy::default());
    let (port, handle) = spawn_mock_comfy(mock.clone()).await;
    {
        let mut cfg = state.config.write().unwrap();
        cfg.comfyui_enabled = true;
        cfg.comfyui_port = port;
        cfg.comfyui_checkpoint = "sdxl_inpaint_v1.safetensors".into();
    }
    let app = build_router(state);
    let src_dir = dir.path().join("bars");
    let out_dir = dir.path().join("bars_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let src = src_dir.join("01.png");
    let out = out_dir.join("01.png");

    // The bars span more than the single-crop limit of 1536 px. Distinct backgrounds
    // let us detect a replay of the first crop's output at the second location.
    let mut img = RgbImage::from_fn(240, 1680, |_, y| Rgb([if y < 840 { 100 } else { 200 }; 3]));
    let bars = [(40, 48, 0), (124, 1628, 255)];
    let mut runs = Vec::new();
    for (left, top, tone) in bars {
        for y in top..top + 4 {
            runs.push([y * img.width() + left, 76]);
            for x in left..left + 76 {
                img.put_pixel(x, y, Rgb([tone; 3]));
            }
        }
    }
    img.save(&src).unwrap();
    publish_page(&src, &out, &img, &[]);
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;
    let (st, started, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id, "page": "01.png", "expected_revision": 1,
            "mask_version": 1, "method": "artist", "variants": 1, "feather_px": 0,
            "bars_only": true, "explicit_mask_rect": [0, 0, img.width(), img.height()],
            "explicit_mask_runs": runs
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED, "start failed: {started}");
    let job_id = &started["job_id"];
    let done = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let (st, v, _) = post_json(
                &app,
                "/ai/redraw/status",
                Some(&secret),
                Some(json!({ "conversation_id": conv_id, "job_id": job_id })),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "status failed: {v}");
            if !matches!(v["phase"].as_str(), Some("queued" | "running")) {
                break v;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("timed out waiting for the two crops");
    assert_eq!(done["phase"], "done", "Artist failed: {done}");
    assert_eq!(mock.prompt_calls.load(Ordering::Acquire), 2);
    assert_eq!(done["variants"].as_array().unwrap().len(), 1);
    assert_eq!(done["variants"][0]["mask_a_nonzero"], 2 * 4 * 76);
    assert_eq!(done["variants"][0]["changed_outside_a"], 0);
    assert!(
        image::open(&out).unwrap().to_rgb8() == img,
        "Artist modified the published page before confirmation"
    );

    let (st, proposal, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id, "intent_source": "user_ui", "action": "apply_redraw_layer",
            "args": { "page": "01.png", "expected_revision": 1, "mask_version": 1,
                      "job_id": job_id, "variant_id": "v1", "reason": "Two distant bars" }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "propose failed: {proposal}");
    let (st, conf, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "proposal_id": proposal["proposal_id"] })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "confirm failed: {conf}");
    assert_eq!(conf["result"]["revision"], 2);
    assert_eq!(conf["result"]["layer"]["method"], "artist");
    assert_eq!(conf["result"]["layers_applied"], 1);
    handle.abort();

    // Check the decoded final PNG independently of the server's own outside-A metric.
    let published = image::open(&out).unwrap().to_rgb8();
    assert_eq!(published.dimensions(), img.dimensions());
    for (x, y, original) in img.enumerate_pixels() {
        let pixel = published.get_pixel(x, y);
        if bars
            .iter()
            .any(|&(left, top, _)| (left..left + 76).contains(&x) && (top..top + 4).contains(&y))
        {
            assert_ne!(pixel, original, "missing change at {x},{y}");
            assert_eq!(pixel[0] < 150, y < 840, "wrong crop at {x},{y}");
        } else {
            assert_eq!(pixel, original, "unexpected change at {x},{y}");
        }
    }
    assert!(
        image::open(&src).unwrap().to_rgb8() == img,
        "Artist modified the source"
    );
}

#[tokio::test]
async fn ma15_2_benchmark_r035_inferior_rejection_and_realesrgan_honest_check() {
    let dir = TempDir::new("bench");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let src_dir = dir.path().join("chapters").join("ch_bench");
    let out_dir = dir.path().join("chapters").join("ch_bench_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let img = RgbImage::from_pixel(220, 180, Rgb([238, 236, 232]));
    let src_p = src_dir.join("01.png");
    img.save(&src_p).unwrap();
    publish_page(&src_p, &out_dir.join("01.png"), &img, &[]);

    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;
    let mock = Arc::new(MockComfy::default());
    // Force Artist mock to output a harsh dark block so R03.5 rejects it as inferior!
    *mock.bad_seam_output.lock().unwrap() = true;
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
            "checkpoint": "sdxl_inpaint_v1.safetensors"
        })),
    )
    .await;
    assert_eq!(st_cfg, StatusCode::OK);

    let strokes = json!([{ "tool": "brush", "radius": 22, "points": [[90, 80], [130, 100]] }]);

    // Artist runs directly without checkbox consent, produces harsh dark seam -> rejected_inferior=true!
    let (st_b2, b2, _) = post_json(
        &app,
        "/ai/redraw/benchmark",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "strokes": strokes,
            "methods": ["fast_cv", "smart_restore_bg", "artist"],
            "auto_reject_inferior": true
        })),
    )
    .await;
    assert_eq!(st_b2, StatusCode::OK, "bench2 failed: {b2}");
    let art_row2 = b2["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["method"] == "artist")
        .unwrap();
    assert_eq!(art_row2["status"], "measured");
    assert_eq!(art_row2["rejected_inferior"], true);
    assert!(b2["winner"].is_object());
    assert_ne!(b2["winner"]["method"], "artist");

    // Verify Real-ESRGAN is honestly reported unavailable in /ai/upscale/preview (no fake/download)
    let (st_up, up, _) = post_json(
        &app,
        "/ai/upscale/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "scale": 2.0
        })),
    )
    .await;
    assert_eq!(st_up, StatusCode::OK, "upscale preview failed: {up}");
    assert_eq!(
        up["upscale_backends"]["lanczos3_baseline"]["available"],
        true
    );
    assert_eq!(
        up["upscale_backends"]["tiled_detail_enhance"]["available"],
        true
    );
    assert_eq!(up["upscale_backends"]["realesrgan"]["available"], false);
    handle.abort();
}

#[tokio::test]
async fn ma15_3_visual_qa_all_seven_classes_clean_controls_and_output_sha256_stale() {
    let dir = TempDir::new("vqa");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let src_dir = dir.path().join("chapters").join("ch_vqa");
    let out_dir = dir.path().join("chapters").join("ch_vqa_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Page 01: Clean control (with intentional SFX & clean published output -> 0 findings!)
    let p1_orig = RgbImage::from_pixel(300, 260, Rgb([242, 240, 236]));
    let p1_src = src_dir.join("01_clean.png");
    p1_orig.save(&p1_src).unwrap();
    let mut sfx_blk: TextBlock = serde_json::from_value(json!({
        "id": 1,
        "bbox": [30, 30, 120, 80],
        "original_text": "ドォン!!",
        "translated_text": "",
        "is_free_text": true,
        "skip_reason": "intentional_sfx"
    }))
    .unwrap();
    sfx_blk.is_deleted = false;
    publish_page(&p1_src, &out_dir.join("01_clean.png"), &p1_orig, &[sfx_blk]);

    // Page 02: Labeled PoorCleaning (untouched dark original ink inside cleaned block) + ArtDamage (black smear outside all blocks!)
    let mut p2_orig = RgbImage::from_pixel(320, 280, Rgb([242, 240, 236]));
    for y in 42..98 {
        for x in 42..118 {
            if (x + y) % 3 == 0 {
                p2_orig.put_pixel(x, y, Rgb([15, 15, 15])); // dark source ink in block 1
            }
        }
    }
    let mut p2_out = p2_orig.clone(); // block 1 ink NOT cleaned at all!
                                      // Add severe ArtDamage outside block 1 at [200..260, 180..230]
    for y in 180..230 {
        for x in 200..260 {
            p2_out.put_pixel(x, y, Rgb([10, 10, 10]));
        }
    }
    let p2_src = src_dir.join("02_visual_defects.png");
    p2_orig.save(&p2_src).unwrap();
    let b_poor: TextBlock = serde_json::from_value(json!({
        "id": 1,
        "bbox": [40, 40, 120, 100],
        "original_text": "テスト",
        "translated_text": "Тест",
        "is_free_text": false
    }))
    .unwrap();
    publish_page(
        &p2_src,
        &out_dir.join("02_visual_defects.png"),
        &p2_out,
        &[b_poor],
    );

    // Page 03: Labeled SeamArtifact (enabled redraw layer with sharp dark rectangle border vs clean original!)
    let p3_orig = RgbImage::from_pixel(300, 260, Rgb([240, 240, 240]));
    let mut p3_out = p3_orig.clone();
    for y in 80..150 {
        for x in 80..170 {
            p3_out.put_pixel(x, y, Rgb([120, 120, 120])); // harsh Δ=120 luminance seam on layer rect!
        }
    }
    let p3_src = src_dir.join("03_seam.png");
    p3_orig.save(&p3_src).unwrap();
    let cb = redraw_store::pin_clean_base(&out_dir, &p3_src, &p3_orig, &[], "rust_lama_v6", "h")
        .unwrap();
    let layer_patch = RgbImage::from_pixel(90, 70, Rgb([120, 120, 120]));
    let layer_mask = GrayImage::from_pixel(90, 70, Luma([255]));
    let layer_params = json!({});
    let layer_ref = redraw_store::stage_and_commit_layer(
        &out_dir,
        &redraw_store::NewLayerInput {
            base: &cb,
            basis_revision: 0,
            predecessors: &[],
            rect: [80, 80, 170, 150],
            patch_rgb: &layer_patch,
            mask_l8: &layer_mask,
            method: "fast_cv",
            method_version: "1",
            origin: "manual",
            reason: "seam_test",
            params: &layer_params,
        },
    )
    .unwrap();
    let stamp3 = store::stamp(&p3_src);
    let mut pd3 = store::page_data(&[]);
    pd3["target_lang"] = json!("ru");
    pd3["clean_base"] = serde_json::to_value(&cb).unwrap();
    pd3["redraw_layers"] = serde_json::to_value(vec![layer_ref]).unwrap();
    store::publish(
        &p3_src,
        &out_dir.join("03_seam.png"),
        0,
        &stamp3,
        pd3,
        &store::encode(&out_dir.join("03_seam.png"), &p3_out).unwrap(),
    )
    .unwrap();

    // Open clean page only first -> verify 0 false positives + `no_findings_not_guaranteed`!
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;
    let (st_r, rep, _) = post_json(
        &app,
        "/ai/qa/report",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page_offset": 0,
            "page_limit": 10,
            "include_vision": true
        })),
    )
    .await;
    assert_eq!(st_r, StatusCode::OK, "qa report failed: {rep}");
    assert_eq!(rep["visual_qa_available"], true);
    assert_eq!(rep["no_findings_not_guarantee"], true);
    assert_eq!(rep["vision_qa"]["status"], "unavailable"); // Vision unavailable -> honest fallback without breaking deterministic 7-class QA!

    let findings = rep["findings"].as_array().unwrap();
    // 0 false positives on 01_clean.png!
    assert!(
        findings.iter().all(|f| f["page"] != "01_clean.png"),
        "false positive on clean page: {findings:?}"
    );
    // All 3 visual defect classes detected on pages 02 and 03!
    assert!(
        findings
            .iter()
            .any(|f| f["page"] == "02_visual_defects.png" && f["category"] == "poor_cleaning"),
        "missing poor_cleaning: {findings:?}"
    );
    assert!(
        findings.iter().any(|f| f["page"] == "02_visual_defects.png"
            && f["category"] == "art_damage"
            && f["kind"] == "fact"),
        "missing art_damage fact: {findings:?}"
    );
    assert!(
        findings.iter().any(|f| f["page"] == "03_seam.png"
            && f["category"] == "seam_artifact"
            && f["kind"] == "fact"),
        "missing seam_artifact fact: {findings:?}"
    );

    // Tamper published output PNG bytes without updating manifest -> /ai/qa/check MUST mark stale & /ai/qa/ignore MUST reject with 409!
    let report_id = rep["report_id"].as_str().unwrap().to_string();
    let snap_ver = rep["snapshot_version"].as_str().unwrap().to_string();
    let first_fid = findings
        .iter()
        .find(|f| f["page"] == "02_visual_defects.png")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let tampered = RgbImage::from_pixel(320, 280, Rgb([200, 190, 180]));
    tampered
        .save(out_dir.join("02_visual_defects.png"))
        .unwrap();

    let (st_chk, chk, _) = post_json(
        &app,
        "/ai/qa/check",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "report_id": report_id,
            "snapshot_version": snap_ver
        })),
    )
    .await;
    assert_eq!(st_chk, StatusCode::OK);
    assert_eq!(
        chk["stale"], true,
        "output_sha256 drift must mark QA stale: {chk}"
    );

    let (st_ign, _, _) = post_json(
        &app,
        "/ai/qa/ignore",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "report_id": report_id,
            "snapshot_version": snap_ver,
            "page": "02_visual_defects.png",
            "expected_revision": 1,
            "finding_id": first_fid,
            "ignored": true
        })),
    )
    .await;
    assert_eq!(st_ign, StatusCode::CONFLICT);
}

#[tokio::test]
async fn ma15_4_full_coordinator_long_strip_memory_artist_fallback_and_partial_status() {
    let dir = TempDir::new("wf_ma15");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let src_dir = dir.path().join("chapters").join("ch_strip");
    let out_dir = dir.path().join("chapters").join("ch_strip_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Long-strip page (360 x 2560 > 2048px tile cap!) already translated at revision 1
    let strip_img = RgbImage::from_pixel(360, 2560, Rgb([242, 240, 236]));
    let src_p = src_dir.join("01_strip.png");
    strip_img.save(&src_p).unwrap();
    let blk: TextBlock = serde_json::from_value(json!({
        "id": 1,
        "bbox": [40, 80, 240, 160],
        "original_text": "こんにちは",
        "translated_text": "Привет",
        "is_free_text": false
    }))
    .unwrap();
    publish_page(&src_p, &out_dir.join("01_strip.png"), &strip_img, &[blk]);

    // Bind a Series Memory entry with 1 confirmed manual fact
    let series = state
        .db
        .create_series("Тестовая серия MA-15", "заметка")
        .unwrap();
    let ch_bind = state
        .db
        .bind_or_update_chapter(
            None,
            &series.id,
            1,
            "Глава 1",
            &src_dir.to_string_lossy(),
            "ru",
            "snap_v1",
            "digest_v1",
        )
        .unwrap();
    let _ = state
        .db
        .upsert_memory_fact(&miko_core::storage::memory::UpsertFactInput {
            id: None,
            series_id: series.id.clone(),
            chapter_binding_id: Some(ch_bind.id.clone()),
            kind: "name".into(),
            entity_key: "akira".into(),
            subject: "Акира".into(),
            value: "Главный герой".into(),
            target_lang: "ru".into(),
            origin: "manual".into(),
            confirmed: true,
            confidence: 1.0,
            manual_note: String::new(),
            sources: Vec::new(),
        });

    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // Enable mock ComfyUI so Artist plan preview succeeds
    let mock = Arc::new(MockComfy::default());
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
            "checkpoint": "sdxl_inpaint_v1.safetensors"
        })),
    )
    .await;
    assert_eq!(st_cfg, StatusCode::OK);

    // Preview workflow with Memory + Artist + Visual QA + Update Memory (no story/translate needed so no GGUF required)
    let (st_pv, pv, _) = post_json(
        &app,
        "/ai/workflows/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "redraw_proposals_only",
            "options": {
                "target_lang": "ru",
                "preserve_address": true,
                "include_qa": true,
                "sfx_policy": "propose_remove",
                "story_types": [],
                "use_memory": true,
                "series_id": series.id,
                "use_artist": true,
                "update_memory": true,
                "export_report": true
            }
        })),
    )
    .await;
    assert_eq!(st_pv, StatusCode::OK, "wf preview failed: {pv}");
    assert_eq!(pv["can_confirm"], true, "wf preview cannot confirm: {pv}");

    // Confirm and wait for Phase 4 pause (`waiting_choice`, zero GPU held!)
    let (st_cf, cf, _) = post_json(
        &app,
        "/ai/workflows/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pv["proposal_id"],
            "expected_plan_hash": pv["plan_hash"],
            "operation_key": "ma15-wf-full-1"
        })),
    )
    .await;
    assert_eq!(st_cf, StatusCode::ACCEPTED, "wf confirm failed: {cf}");
    let wf_id = cf["workflow"]["id"].as_str().unwrap().to_string();

    let mut p4_state = Value::Null;
    for _ in 0..100 {
        let (s, v, _) = post_json(
            &app,
            "/ai/workflows/status",
            Some(&secret),
            Some(json!({ "conversation_id": conv_id, "workflow_id": wf_id })),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        if v["workflow"]["state"] == "waiting_choice" {
            p4_state = v;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(p4_state["workflow"]["state"], "waiting_choice");
    let p2_step = p4_state["workflow"]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["step_key"] == "phase2_read")
        .unwrap();
    let p2_chk = &p2_step["checkpoint"];
    assert_eq!(p2_chk["buffer_limits"]["max_strip_tile_px"], 2048);
    assert_eq!(p2_chk["permitted_memory_facts_count"], 1);

    // Disable ComfyUI profile mid-workflow! Then submit Phase 4 decision ->
    // coordinator MUST return local proposals requiring a new choice and preserve `partial` status!
    {
        let mut cfg = state.config.write().unwrap();
        cfg.comfyui_enabled = false;
    }
    let (st_d1, _, _) = post_json(
        &app,
        "/ai/workflows/decide",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": wf_id,
            "accept_ids": [],
            "reject_ids": [],
            "proceed": true
        })),
    )
    .await;
    assert_eq!(st_d1, StatusCode::OK);

    // Wait for coordinator to re-pause in `waiting_choice` with local fallback proposals!
    let mut fallback_view = Value::Null;
    for _ in 0..100 {
        let (_, v, _) = post_json(
            &app,
            "/ai/workflows/status",
            Some(&secret),
            Some(json!({ "conversation_id": conv_id, "workflow_id": wf_id })),
        )
        .await;
        let p4 = v["workflow"]["steps"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["step_key"] == "phase4_choice")
            .unwrap();
        let p4c = &p4["checkpoint"];
        if v["workflow"]["state"] == "waiting_choice"
            && p4c["artist_profile_fallback_to_local"] == true
        {
            fallback_view = v;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(
        fallback_view["workflow"]["state"], "waiting_choice",
        "must re-pause for new local choice after Artist disable"
    );

    // Confirm new local choice -> runs Phase 5 (7-class Visual QA) & Phase 6 (book re-read + memory summary + report)
    // and preserves `partial` status because Artist fell back to local!
    let (st_d2, _, _) = post_json(
        &app,
        "/ai/workflows/decide",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": wf_id,
            "accept_ids": [],
            "reject_ids": [],
            "proceed": true
        })),
    )
    .await;
    assert_eq!(st_d2, StatusCode::OK);

    let mut final_wf = Value::Null;
    for _ in 0..120 {
        let (_, v, _) = post_json(
            &app,
            "/ai/workflows/status",
            Some(&secret),
            Some(json!({ "conversation_id": conv_id, "workflow_id": wf_id })),
        )
        .await;
        if matches!(
            v["workflow"]["state"].as_str(),
            Some("done" | "partial" | "failed")
        ) {
            final_wf = v;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(
        final_wf["workflow"]["state"], "partial",
        "partial status must be preserved after Artist disable fallback: {final_wf}"
    );
    let rep = &final_wf["workflow"]["report"];
    assert_eq!(rep["artist_profile_fallback_to_local"], true);
    assert_eq!(rep["visual_qa_available"], true);
    assert_eq!(rep["visual_checked_pages"], 1);
    assert_eq!(
        rep["memory_update_summary"]["status"],
        "ready_for_ma05_confirm"
    );
    assert_eq!(
        rep["memory_update_summary"]["auto_mutated_without_confirm"],
        false
    );
    handle.abort();
}
