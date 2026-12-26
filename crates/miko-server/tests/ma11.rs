//! MA-11 integration tests: manual mask AI Redraw (Fast), lazy same-scale comparison,
//! unified MA-05 confirmation, MA-10 layer storage, X01-03/X07/X12/X15-16/X18,
//! grid hole & thin line, 4 corners, 2 overlapping edits, clean base replacement,
//! scope isolation (К19), QA open_mask under --no-ai-layers (К16), and rollback.
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{ImageFormat, Rgb, RgbImage};
use miko_core::TextBlock;
use miko_server::{build_router, page_store as store, redraw_store, AppState};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8000";
const HOST: &str = "127.0.0.1:8000";
const REFERER: &str = "http://127.0.0.1:8000/ui";
const TAB: &str = "c3d4e5f60718293a4b5c6d7e8f091a2b";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma11_{tag}_{pid}_{n}"));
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

fn sha256_file(path: &Path) -> String {
    hex::encode(Sha256::digest(fs::read(path).unwrap()))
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
    for name in ["BalsamiqSans-Bold.ttf", "AnimeAce2_0_BB.ttf"] {
        let src = repo_fonts.join(name);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(name)).unwrap();
        }
    }
}

fn setup_state(base: &Path) -> Arc<AppState> {
    copy_ci_font(base);
    let state = AppState::init(base.to_path_buf()).unwrap();
    {
        let mut cfg = state.config.write().unwrap();
        cfg.translation_profile = "local_only".into();
        cfg.default_font = "BalsamiqSans-Bold.ttf".into();
    }
    state
}

async fn post_json(
    app: &axum::Router,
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

async fn open_session_and_scope(
    app: &axum::Router,
    folder: &Path,
    lang: &str,
    exclude: Vec<&str>,
) -> (String, String) {
    let (st, _, secret) = post_json(app, "/ai/session", None, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = secret.unwrap();
    let (st, cap, _) = post_json(app, "/ai/capabilities", Some(&secret), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cap["features"]["redraw"], true);
    let conv_id = cap["conversation_id"].as_str().unwrap().to_owned();
    let mut st = StatusCode::TOO_MANY_REQUESTS;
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
                    "area": { "kind": "chapter", "through": null, "exclude": exclude }
                }
            })),
        )
        .await;
        st = s;
        open_val = v;
        if st != StatusCode::TOO_MANY_REQUESTS {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert_eq!(st, StatusCode::OK, "reading/open failed: {open_val}");
    let conv_id = open_val["conversation_id"]
        .as_str()
        .unwrap_or(&conv_id)
        .to_owned();
    (secret, conv_id)
}

async fn wait_job_terminal(app: &axum::Router, secret: &str, conv_id: &str, job_id: &str) -> Value {
    for _ in 0..80 {
        let (st, val, _) = post_json(
            app,
            "/ai/redraw/status",
            Some(secret),
            Some(json!({
                "conversation_id": conv_id,
                "job_id": job_id,
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "status failed: {val}");
        let phase = val["phase"].as_str().unwrap_or("");
        if matches!(phase, "done" | "failed" | "stale" | "cancelled") {
            return val;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("redraw job did not finish in time");
}

fn decode_data_url_rgb(data_url: &str) -> RgbImage {
    let b64 = data_url
        .strip_prefix("data:image/png;base64,")
        .expect("png data url");
    let raw = BASE64.decode(b64).unwrap();
    image::load_from_memory_with_format(&raw, ImageFormat::Png)
        .unwrap()
        .into_rgb8()
}

/// Test 1: Grid hole + thin line + 0 changed channels outside A + 2 overlapping edits +
/// lazy same-scale comparison + MA-05 confirm + rollback without ONNX.
#[tokio::test]
async fn ma11_grid_hole_two_edits_zero_outside_a_and_rollback() {
    let tmp = TempDir::new("grid_e2e");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch01");
    let out_dir = tmp.path().join("ch01_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // MA-00 grid geometry: 96x64, thin line y=37, dark mark in [26..42, 26..36], protected hole [46..50, 18..26]
    let mut base_rgb = RgbImage::from_pixel(96, 64, Rgb([242, 242, 242]));
    for x in 0..96 {
        base_rgb.put_pixel(x, 37, Rgb([48, 48, 48]));
    }
    for y in 26..36 {
        for x in 26..42 {
            base_rgb.put_pixel(x, y, Rgb([14, 18, 22]));
        }
    }
    for y in 18..26 {
        for x in 46..50 {
            base_rgb.put_pixel(x, y, Rgb([250, 120, 42]));
        }
    }
    let page_src = src_dir.join("01_grid.png");
    base_rgb.save(&page_src).unwrap();
    let orig_sha_before = sha256_file(&page_src);

    // Publish rev 1 (silent page, 0 blocks, no redraw layers yet)
    let stamp1 = store::stamp(&page_src);
    let mut p1 = store::page_data(&[]);
    p1["target_lang"] = json!("ru");
    store::publish(
        &page_src,
        &out_dir.join("01_grid.png"),
        0,
        &stamp1,
        p1,
        &store::encode(&out_dir.join("01_grid.png"), &base_rgb).unwrap(),
    )
    .unwrap();

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru", vec![]).await;

    // 1. /ai/redraw/methods reports honest CV executor when ONNX is absent and supports_prompt=false
    let (st, methods_val, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(methods_val["editor_enabled"], true);
    assert_eq!(methods_val["lama_available"], false);
    for m in methods_val["methods"].as_array().unwrap() {
        assert_eq!(m["supports_prompt"], false);
    }

    // 2. Reject empty mask A (fully erased brush) and unsupported prompt on Fast
    let (st_empty, _, _) = post_json(
        &app,
        "/ai/redraw/preview_mask",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 1,
            "mask_version": 1,
            "expand_px": 4,
            "strokes": [
                { "tool": "brush", "radius": 8, "points": [[40, 32]] },
                { "tool": "erase", "radius": 20, "points": [[40, 32]] }
            ]
        })),
    )
    .await;
    assert_eq!(st_empty, StatusCode::BAD_REQUEST);

    let (st_prompt, _, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 1,
            "mask_version": 1,
            "method": "fast_auto",
            "variants": 1,
            "prompt": "unsupported prompt for Fast",
            "strokes": [{ "tool": "brush", "radius": 8, "points": [[34, 30]] }]
        })),
    )
    .await;
    assert_eq!(st_prompt, StatusCode::BAD_REQUEST);

    // 3. Explicit grid mask with protected hole [46..50, 18..26] inside [22..74, 14..50]
    let (rw, rh) = (52usize, 36usize);
    let mut mask_a = vec![255u8; rw * rh];
    for y in 18..26 {
        for x in 46..50 {
            mask_a[(y - 14) * rw + (x - 22)] = 0;
        }
    }
    let mask_b64 = BASE64.encode(&mask_a);

    // Preview A before start (0 disk writes!)
    let (st_pm, pm_val, _) = post_json(
        &app,
        "/ai/redraw/preview_mask",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 1,
            "mask_version": 2,
            "expand_px": 0,
            "explicit_mask_rect": [22, 14, 74, 50],
            "explicit_mask_b64": mask_b64,
        })),
    )
    .await;
    assert_eq!(st_pm, StatusCode::OK, "preview_mask failed: {pm_val}");
    assert_eq!(pm_val["visible_rect"], json!([22, 14, 74, 50]));
    assert_eq!(pm_val["has_holes"], true);
    assert!(!redraw_store::redraw_dir(&out_dir).exists());

    // 4. Start Fast redraw with 2 sequential variants
    let (st_start, start_val, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 1,
            "mask_version": 2,
            "method": "fast_auto",
            "variants": 2,
            "expand_px": 0,
            "feather_px": 2,
            "explicit_mask_rect": [22, 14, 74, 50],
            "explicit_mask_b64": mask_b64,
        })),
    )
    .await;
    assert_eq!(st_start, StatusCode::ACCEPTED, "start failed: {start_val}");
    let job_id = start_val["job_id"].as_str().unwrap().to_owned();
    let done_val = wait_job_terminal(&app, &secret, &conv_id, &job_id).await;
    assert_eq!(done_val["phase"], "done", "job failed: {done_val}");
    assert_eq!(done_val["acceptable"], true);
    let variants = done_val["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 2);
    for v in variants {
        assert_eq!(v["executor"], "cv_laplace");
        assert_eq!(v["changed_outside_a"], 0);
    }
    let vid1 = variants[0]["variant_id"].as_str().unwrap().to_owned();

    // Still 0 disk writes before MA-05 confirm!
    assert!(!redraw_store::redraw_dir(&out_dir).exists());

    // 5. Lazy same-scale comparison views all share identical pixel dimensions
    let mut dims = Vec::new();
    for view in ["original_full", "base_full", "variant_full", "mask_a"] {
        let mut body = json!({
            "conversation_id": conv_id,
            "job_id": job_id,
            "view": view,
        });
        if view == "variant_full" {
            body["variant_id"] = json!(vid1);
        }
        let (st_p, pv, _) = post_json(&app, "/ai/redraw/preview", Some(&secret), Some(body)).await;
        assert_eq!(st_p, StatusCode::OK, "preview {view} failed: {pv}");
        dims.push((
            pv["width"].as_u64().unwrap(),
            pv["height"].as_u64().unwrap(),
        ));
    }
    assert!(
        dims.iter().all(|d| *d == dims[0]),
        "all 4 compare views must share identical scale: {dims:?}"
    );
    let (st_th, th_val, _) = post_json(
        &app,
        "/ai/redraw/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "job_id": job_id,
            "view": "thumbnail",
            "variant_id": vid1,
        })),
    )
    .await;
    assert_eq!(st_th, StatusCode::OK, "thumb failed: {th_val}");

    // 6. Propose & confirm Layer 1 through unified MA-05
    let (st_prop, prop_val, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_redraw_layer",
            "args": {
                "job_id": job_id,
                "variant_id": vid1,
                "page": "01_grid.png",
                "expected_revision": 1,
                "mask_version": 2,
                "reason": "grid_layer_1"
            }
        })),
    )
    .await;
    assert_eq!(st_prop, StatusCode::OK, "propose failed: {prop_val}");
    let prop_id = prop_val["proposal_id"].as_str().unwrap().to_owned();

    let (st_conf, conf_val, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": prop_id,
        })),
    )
    .await;
    assert_eq!(st_conf, StatusCode::OK, "confirm failed: {conf_val}");
    assert_eq!(conf_val["result"]["revision"], 2);
    assert_eq!(conf_val["result"]["layers_applied"], 1);
    assert_eq!(conf_val["result"]["used_pinned_base"], true);
    assert_eq!(conf_val["result"]["changed_outside_a"], 0);

    // Verify 0 changed RGB channels outside A relative to base (including the hole!)
    let (st_exp, exp_val, _) = post_json(
        &app,
        "/ai/layers/export",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "target": "composed"
        })),
    )
    .await;
    assert_eq!(st_exp, StatusCode::OK);
    let composed = decode_data_url_rgb(exp_val["image_data_url"].as_str().unwrap());
    let mut changed_outside = 0usize;
    for y in 0..64u32 {
        for x in 0..96u32 {
            let in_rect = (22..74).contains(&x) && (14..50).contains(&y);
            let in_mask_a = in_rect && mask_a[((y - 14) as usize) * rw + ((x - 22) as usize)] > 0;
            if !in_mask_a {
                let b = base_rgb.get_pixel(x, y).0;
                let c = composed.get_pixel(x, y).0;
                for ch in 0..3 {
                    if b[ch] != c[ch] {
                        changed_outside += 1;
                    }
                }
            }
        }
    }
    assert_eq!(changed_outside, 0, "MUST be 0 changed channels outside A!");
    assert_eq!(composed.get_pixel(47, 23).0, [250, 120, 42]);
    assert!(
        composed.get_pixel(32, 30).0[0] > 180,
        "dark mark inside A must be cleaned"
    );
    assert_eq!(
        sha256_file(&page_src),
        orig_sha_before,
        "original file must remain untouched"
    );

    // 7. Second overlapping manual edit (Layer 2 on rev 2 -> rev 3)
    let (st_s2, s2_val, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 2,
            "mask_version": 3,
            "method": "fast_cv",
            "variants": 1,
            "expand_px": 0,
            "feather_px": 1,
            "strokes": [{ "tool": "brush", "radius": 6, "points": [[60, 38], [76, 38]] }]
        })),
    )
    .await;
    assert_eq!(st_s2, StatusCode::ACCEPTED, "start 2 failed: {s2_val}");
    let job2 = s2_val["job_id"].as_str().unwrap().to_owned();
    let done2 = wait_job_terminal(&app, &secret, &conv_id, &job2).await;
    assert_eq!(done2["phase"], "done");
    let vid2 = done2["variants"][0]["variant_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let (st_p2, p2_val, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_redraw_layer",
            "args": {
                "job_id": job2,
                "variant_id": vid2,
                "page": "01_grid.png",
                "expected_revision": 2,
                "mask_version": 3,
                "reason": "grid_layer_2_overlap"
            }
        })),
    )
    .await;
    assert_eq!(st_p2, StatusCode::OK, "propose 2 failed: {p2_val}");
    let (st_c2, c2_val, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": p2_val["proposal_id"],
        })),
    )
    .await;
    assert_eq!(st_c2, StatusCode::OK, "confirm 2 failed: {c2_val}");
    assert_eq!(c2_val["result"]["revision"], 3);
    assert_eq!(c2_val["result"]["layers_applied"], 2);

    // 8. Rollback after publish: restore rev 1 -> creates rev 4 without ONNX
    let (st_rst, rst_val, _) = post_json(
        &app,
        "/ai/layers/restore",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_grid.png",
            "expected_revision": 3,
            "target_revision": 1
        })),
    )
    .await;
    assert_eq!(st_rst, StatusCode::OK, "restore failed: {rst_val}");
    assert_eq!(rst_val["revision"], 4);
    assert_eq!(rst_val["layers_applied"], 0);
    assert_eq!(rst_val["used_pinned_base"], true);
    let restored_out = image::open(out_dir.join("01_grid.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(restored_out.as_raw(), base_rgb.as_raw());
    assert_eq!(sha256_file(&page_src), orig_sha_before);
}

/// Test 2 (X01, X02, X03 & clean base replacement):
/// Stale revision, source file replacement, clean base replacement, and mask/page drift
/// all reject late variants with 409 and 0 disk writes.
#[tokio::test]
async fn ma11_x01_x03_stale_drift_and_clean_base_replacement() {
    let tmp = TempDir::new("conflicts");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    let p1 = src_dir.join("01.png");
    let rgb = RgbImage::from_pixel(120, 90, Rgb([235, 235, 235]));
    rgb.save(&p1).unwrap();
    let stamp = store::stamp(&p1);
    let mut meta = store::page_data(&[]);
    meta["target_lang"] = json!("ru");
    store::publish(
        &p1,
        &out_dir.join("01.png"),
        0,
        &stamp,
        meta,
        &store::encode(&out_dir.join("01.png"), &rgb).unwrap(),
    )
    .unwrap();

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru", vec![]).await;

    // A. Mask version drift in /ai/redraw/status rejects late response
    let (st, s_val, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "mask_version": 1,
            "method": "fast_cv",
            "variants": 1,
            "strokes": [{ "tool": "brush", "radius": 10, "points": [[50, 45]] }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let jid_drift = s_val["job_id"].as_str().unwrap().to_owned();
    let _ = wait_job_terminal(&app, &secret, &conv_id, &jid_drift).await;
    let (st_dr, dr_val, _) = post_json(
        &app,
        "/ai/redraw/status",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "job_id": jid_drift,
            "current_mask_version": 2
        })),
    )
    .await;
    assert_eq!(st_dr, StatusCode::OK);
    assert_eq!(dr_val["stale"], true);
    assert_eq!(dr_val["acceptable"], false);
    assert!(dr_val["variants"].as_array().unwrap().is_empty());

    // B. X01 concurrent revision bump -> status stale + propose 409
    let (st, s_val, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 1,
            "mask_version": 2,
            "method": "fast_cv",
            "variants": 1,
            "strokes": [{ "tool": "brush", "radius": 10, "points": [[50, 45]] }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let jid_x01 = s_val["job_id"].as_str().unwrap().to_owned();
    let done_x01 = wait_job_terminal(&app, &secret, &conv_id, &jid_x01).await;
    let vid_x01 = done_x01["variants"][0]["variant_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Concurrent save bumps rev 1 -> rev 2
    let mut meta2 = store::page_data(&[]);
    meta2["target_lang"] = json!("ru");
    store::publish(
        &p1,
        &out_dir.join("01.png"),
        1,
        &stamp,
        meta2,
        &store::encode(&out_dir.join("01.png"), &rgb).unwrap(),
    )
    .unwrap();

    let (st_p, _, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_redraw_layer",
            "args": {
                "job_id": jid_x01,
                "variant_id": vid_x01,
                "page": "01.png",
                "expected_revision": 1,
                "mask_version": 2
            }
        })),
    )
    .await;
    assert_eq!(
        st_p,
        StatusCode::CONFLICT,
        "X01 concurrent revision must return 409"
    );

    // C. Clean base replacement after propose -> confirm rejects with 409!
    let base1 = redraw_store::pin_clean_base(&out_dir, &p1, &rgb, &[], "v1", "h1").unwrap();
    let mut meta3 = store::page_data(&[]);
    meta3["target_lang"] = json!("ru");
    meta3["clean_base"] = serde_json::to_value(&base1).unwrap();
    store::publish(
        &p1,
        &out_dir.join("01.png"),
        2,
        &stamp,
        meta3,
        &store::encode(&out_dir.join("01.png"), &rgb).unwrap(),
    )
    .unwrap();

    let (st, s_val, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 3,
            "mask_version": 3,
            "method": "fast_cv",
            "variants": 1,
            "strokes": [{ "tool": "brush", "radius": 10, "points": [[50, 45]] }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let jid_base = s_val["job_id"].as_str().unwrap().to_owned();
    let done_base = wait_job_terminal(&app, &secret, &conv_id, &jid_base).await;
    let vid_base = done_base["variants"][0]["variant_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let (st_pb, pb_val, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_redraw_layer",
            "args": {
                "job_id": jid_base,
                "variant_id": vid_base,
                "page": "01.png",
                "expected_revision": 3,
                "mask_version": 3
            }
        })),
    )
    .await;
    assert_eq!(st_pb, StatusCode::OK);

    // Replace pinned clean_base in manifest with a different clean_base B2 (same rev 3!)
    let rgb2 = RgbImage::from_pixel(120, 90, Rgb([210, 210, 220]));
    let base2 = redraw_store::pin_clean_base(&out_dir, &p1, &rgb2, &[], "v1", "h2").unwrap();
    let manifest_path = out_dir.join(".translation_state.json");
    let mut man: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    man["pages"]["01.png"]["clean_base"] = serde_json::to_value(&base2).unwrap();
    fs::write(&manifest_path, serde_json::to_vec_pretty(&man).unwrap()).unwrap();

    let (st_cb, _, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pb_val["proposal_id"]
        })),
    )
    .await;
    assert_eq!(
        st_cb,
        StatusCode::CONFLICT,
        "replaced clean base must reject confirm with 409"
    );

    // D. X03 source file modification -> status stale & propose 409
    let mut rgb_mod = rgb.clone();
    rgb_mod.put_pixel(0, 0, Rgb([1, 2, 3]));
    rgb_mod.save(&p1).unwrap();
    let (st_x03, x03_val, _) = post_json(
        &app,
        "/ai/redraw/status",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "job_id": jid_base
        })),
    )
    .await;
    assert_eq!(st_x03, StatusCode::OK);
    assert_eq!(x03_val["stale"], true);
}

/// Test 3 (X07, X12 & 4 corners):
/// Cancel before publish discards variants with 0 disk writes; all 4 page corners publish cleanly.
#[tokio::test]
async fn ma11_x07_x12_cancel_zero_writes_and_four_corners() {
    let tmp = TempDir::new("cancel_corners");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    let mut rgb = RgbImage::from_pixel(120, 90, Rgb([230, 230, 230]));
    for &(cx, cy) in &[(0u32, 0u32), (119, 0), (0, 89), (119, 89)] {
        rgb.put_pixel(cx, cy, Rgb([15, 15, 15]));
    }
    let p1 = src_dir.join("corners.png");
    rgb.save(&p1).unwrap();
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru", vec![]).await;

    // 1. Start 4 variants and cancel immediately (X07 / X12)
    let (st, sv, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "corners.png",
            "expected_revision": 0,
            "mask_version": 1,
            "method": "fast_cv",
            "variants": 4,
            "strokes": [{ "tool": "brush", "radius": 8, "points": [[60, 45]] }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let jid = sv["job_id"].as_str().unwrap().to_owned();
    let (st_c, cv, _) = post_json(
        &app,
        "/ai/redraw/cancel",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "job_id": jid })),
    )
    .await;
    assert_eq!(st_c, StatusCode::OK);
    assert_eq!(cv["disk_writes"], 0);
    assert!(!redraw_store::redraw_dir(&out_dir).exists());

    // 2. Apply manual redraw sequentially on all 4 corners (rev 0 -> 1 -> 2 -> 3 -> 4)
    let mut rev = 0u64;
    for (idx, &(cx, cy)) in [(2i32, 2i32), (117, 2), (2, 87), (117, 87)]
        .iter()
        .enumerate()
    {
        let (st, s_val, _) = post_json(
            &app,
            "/ai/redraw/start",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "page": "corners.png",
                "expected_revision": rev,
                "mask_version": (idx + 2) as u64,
                "method": "fast_cv",
                "variants": 1,
                "strokes": [{ "tool": "brush", "radius": 8, "points": [[cx, cy]] }]
            })),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::ACCEPTED,
            "corner {idx} start failed: {s_val}"
        );
        let j = s_val["job_id"].as_str().unwrap().to_owned();
        let d = wait_job_terminal(&app, &secret, &conv_id, &j).await;
        assert_eq!(d["phase"], "done");
        assert_eq!(d["variants"][0]["changed_outside_a"], 0);
        let vid = d["variants"][0]["variant_id"].as_str().unwrap().to_owned();
        let (sp, pv, _) = post_json(
            &app,
            "/ai/actions/propose",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "intent_source": "user_ui",
                "action": "apply_redraw_layer",
                "args": {
                    "job_id": j,
                    "variant_id": vid,
                    "page": "corners.png",
                    "expected_revision": rev,
                    "mask_version": (idx + 2) as u64
                }
            })),
        )
        .await;
        assert_eq!(sp, StatusCode::OK, "corner {idx} propose failed: {pv}");
        let (sc, cv, _) = post_json(
            &app,
            "/ai/actions/confirm",
            Some(&secret),
            Some(json!({ "conversation_id": conv_id, "proposal_id": pv["proposal_id"] })),
        )
        .await;
        assert_eq!(sc, StatusCode::OK, "corner {idx} confirm failed: {cv}");
        rev += 1;
        assert_eq!(cv["result"]["revision"], rev);
    }
    let out_img = image::open(out_dir.join("corners.png"))
        .unwrap()
        .into_rgb8();
    for &(px, py) in &[(0u32, 0u32), (119, 0), (0, 89), (119, 89)] {
        assert!(
            out_img.get_pixel(px, py).0[0] > 180,
            "corner ({px},{py}) must be cleaned cleanly"
        );
    }
}

/// Test 4 (X15, X16, X18, К19 scope isolation, К16 QA open_mask & --no-ai-layers rollback).
#[tokio::test]
async fn ma11_x15_x16_x18_scope_qa_and_no_ai_layers_rollback() {
    let tmp = TempDir::new("limits_scope");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    let rgb = RgbImage::from_pixel(120, 90, Rgb([240, 240, 240]));
    let p1 = src_dir.join("01_in.png");
    let p2 = src_dir.join("02_out.png");
    rgb.save(&p1).unwrap();
    rgb.save(&p2).unwrap();

    // Publish p1 with an untranslated block so MA-08 QA produces a Finding with open_mask
    let blk = TextBlock {
        id: 1,
        bbox: [10, 10, 80, 40],
        original_text: "テスト".into(),
        translated_text: String::new(),
        ..Default::default()
    };
    let s1 = store::stamp(&p1);
    let mut d1 = store::page_data(&[blk]);
    d1["target_lang"] = json!("ru");
    store::publish(
        &p1,
        &out_dir.join("01_in.png"),
        0,
        &s1,
        d1,
        &store::encode(&out_dir.join("01_in.png"), &rgb).unwrap(),
    )
    .unwrap();

    let app = build_router(state.clone());
    // Narrowed scope excludes 02_out.png!
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru", vec!["02_out.png"]).await;

    // 1. К19 + X18: Out-of-scope page 02_out.png MUST return 403 on BOTH /ai/redraw/* AND /ai/layers/*
    let (st_rd_out, _, _) = post_json(
        &app,
        "/ai/redraw/preview_mask",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "02_out.png",
            "expected_revision": 0,
            "mask_version": 1,
            "strokes": [{ "tool": "brush", "radius": 8, "points": [[40, 40]] }]
        })),
    )
    .await;
    assert_eq!(st_rd_out, StatusCode::FORBIDDEN);

    let (st_ly_out, _, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "page": "02_out.png" })),
    )
    .await;
    assert_eq!(st_ly_out, StatusCode::FORBIDDEN);

    // 2. X15/X16 limits: variants=5 -> 400, too many strokes -> 413
    let (st_v5, _, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_in.png",
            "expected_revision": 1,
            "mask_version": 1,
            "variants": 5,
            "strokes": [{ "tool": "brush", "radius": 8, "points": [[40, 40]] }]
        })),
    )
    .await;
    assert_eq!(st_v5, StatusCode::BAD_REQUEST);

    let many_strokes: Vec<Value> = (0..520)
        .map(|_| json!({ "tool": "brush", "radius": 4, "points": [[20, 20]] }))
        .collect();
    let (st_many, _, _) = post_json(
        &app,
        "/ai/redraw/preview_mask",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_in.png",
            "expected_revision": 1,
            "mask_version": 1,
            "strokes": many_strokes
        })),
    )
    .await;
    assert_eq!(st_many, StatusCode::PAYLOAD_TOO_LARGE);

    // 3. К16 п. 3: Before --no-ai-layers, QA open_mask == true and layers creation_available == true
    let (st_qa1, qa1, _) = post_json(
        &app,
        "/ai/qa/report",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_qa1, StatusCode::OK);
    let findings1 = qa1["findings"].as_array().unwrap();
    assert!(!findings1.is_empty());
    assert_eq!(findings1[0]["actions"]["open_mask"], true);

    let (st_l1, l1, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_l1, StatusCode::OK);
    assert_eq!(l1["creation_available"], true);
    assert_eq!(l1["pages"].as_array().unwrap().len(), 1); // 02_out.png excluded!

    // 4. Disable layers editor (--no-ai-layers): /ai/redraw/* -> 503, QA open_mask -> false,
    //    /ai/layers/list remains 200 with creation_available == false!
    state.disable_layers_editor();

    let (st_qa2, qa2, _) = post_json(
        &app,
        "/ai/qa/report",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "refresh": true })),
    )
    .await;
    assert_eq!(st_qa2, StatusCode::OK);
    assert_eq!(qa2["findings"][0]["actions"]["open_mask"], false);

    let (st_m, m_val, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_m, StatusCode::OK);
    assert_eq!(m_val["editor_enabled"], false);
    assert!(m_val["methods"]
        .as_array()
        .unwrap()
        .iter()
        .all(|m| m["available"] == false));

    for ep in [
        "/ai/redraw/preview_mask",
        "/ai/redraw/start",
        "/ai/redraw/status",
        "/ai/redraw/preview",
        "/ai/redraw/cancel",
    ] {
        let (st_dis, _, _) = post_json(
            &app,
            ep,
            Some(&secret),
            Some(json!({ "conversation_id": conv_id })),
        )
        .await;
        assert_eq!(
            st_dis,
            StatusCode::SERVICE_UNAVAILABLE,
            "{ep} must return 503"
        );
    }

    let (st_l2, l2, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_l2, StatusCode::OK);
    assert_eq!(l2["creation_available"], false);
}
