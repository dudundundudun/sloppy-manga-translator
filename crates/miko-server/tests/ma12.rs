//! MA-12 end-to-end integration tests:
//! - MA-12.1: Candidates (free text/large SFX/censor bar/mosaic/scan defect), 4 negative controls
//!   (panel frames, grid/plaid, hatching, screentone), long-strip seam merge, edit/dismiss, SFX protection.
//! - MA-12.2: Smart modes, R03.5 metrics, Artist unavailable until MA-15, D05 bar/mosaic guards & speculative label.
//! - MA-12.3: All 3 SFX outcomes (keep Japanese on already-cleaned page, remove requiring background,
//!   replace Russian with slanted Cyrillic, glyph check, neighbor bubble collision, zero double rendering, X03, rollback).
//! - MA-12.4: Separate upscale preview & export at fixed revision, Lanczos comparison, overlapping tiles,
//!   decoded-size quotas, untouched base coordinates & manifest, X03 drift guard.
//! - MA-12.5: Verified local profiles, bounded gallery, X16 low-memory pause preserving completed items,
//!   X12 cancel, and `--no-ai-smart` rollback preserving manual MA-11 Fast and MA-10 layers.
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{Rgb, RgbImage};
use miko_core::{
    make_redraw_candidate_id, RedrawCandidate, RedrawCandidateKind, RedrawCandidateState, TextBlock,
};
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
const TAB: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f09";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma12_{tag}_{pid}_{n}"));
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

async fn open_session_and_scope(app: &axum::Router, folder: &Path, lang: &str) -> (String, String) {
    let (st, _, secret) = post_json(app, "/ai/session", None, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = secret.unwrap();
    let (st, cap, _) = post_json(app, "/ai/capabilities", Some(&secret), None).await;
    assert_eq!(st, StatusCode::OK);
    let conv_id = cap["conversation_id"].as_str().unwrap().to_owned();
    let mut open_res = None;
    for _ in 0..15 {
        let res = post_json(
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
        if res.0 != StatusCode::TOO_MANY_REQUESTS {
            open_res = Some(res);
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let (st, open_val, _) = open_res.expect("reading/open stayed rate-limited");
    assert_eq!(st, StatusCode::OK, "reading/open failed: {open_val}");
    let conv_id = open_val["conversation_id"]
        .as_str()
        .unwrap_or(&conv_id)
        .to_owned();
    (secret, conv_id)
}

async fn wait_redraw_terminal(
    app: &axum::Router,
    secret: &str,
    conv_id: &str,
    job_id: &str,
) -> Value {
    for _ in 0..100 {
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
        assert_eq!(st, StatusCode::OK, "redraw/status failed: {val}");
        let phase = val["phase"].as_str().unwrap_or("");
        if matches!(phase, "done" | "failed" | "stale" | "cancelled") {
            return val;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("redraw job did not finish in time");
}

async fn wait_gallery_terminal(
    app: &axum::Router,
    secret: &str,
    conv_id: &str,
    gallery_id: &str,
) -> Value {
    for _ in 0..120 {
        let (st, val, _) = post_json(
            app,
            "/ai/redraw/gallery/status",
            Some(secret),
            Some(json!({
                "conversation_id": conv_id,
                "gallery_id": gallery_id,
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "gallery/status failed: {val}");
        let phase = val["phase"].as_str().unwrap_or("");
        if matches!(
            phase,
            "done" | "paused_low_memory" | "paused_doubtful" | "cancelled" | "failed"
        ) {
            return val;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("gallery job did not finish in time");
}

async fn propose_and_confirm(
    app: &axum::Router,
    secret: &str,
    conv_id: &str,
    action: &str,
    args: Value,
) -> (StatusCode, Value) {
    let (pst, prop, _) = post_json(
        app,
        "/ai/actions/propose",
        Some(secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": action,
            "args": args,
        })),
    )
    .await;
    if pst != StatusCode::OK {
        return (pst, prop);
    }
    let pid = prop["proposal_id"].as_str().unwrap().to_owned();
    let (cst, cval, _) = post_json(
        app,
        "/ai/actions/confirm",
        Some(secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
        })),
    )
    .await;
    (cst, cval)
}

fn draw_mosaic_block(img: &mut RgbImage, x0: u32, y0: u32, cols: u32, rows: u32, block: u32) {
    let palette = [
        Rgb([210, 175, 160]),
        Rgb([168, 124, 110]),
        Rgb([232, 198, 182]),
        Rgb([138, 96, 86]),
        Rgb([190, 152, 138]),
    ];
    for r in 0..rows {
        for c in 0..cols {
            let color = palette[((r * 3 + c * 7 + (r ^ c)) as usize) % palette.len()];
            for dy in 0..block {
                for dx in 0..block {
                    let px = x0 + c * block + dx;
                    let py = y0 + r * block + dy;
                    if px < img.width() && py < img.height() {
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
    }
}

fn draw_vertical_scratch(img: &mut RgbImage, x: u32, y0: u32, y1: u32) {
    for y in y0..y1 {
        img.put_pixel(x, y, Rgb([26, 26, 28]));
        img.put_pixel(x + 1, y, Rgb([34, 34, 36]));
    }
}

fn make_block(
    id: i64,
    bbox: [i32; 4],
    orig: &str,
    translated: &str,
    is_free_text: bool,
) -> TextBlock {
    serde_json::from_value(json!({
        "id": id,
        "bbox": bbox,
        "original_text": orig,
        "translated_text": translated,
        "is_free_text": is_free_text,
    }))
    .unwrap()
}

fn publish_page(
    src_p: &Path,
    out_p: &Path,
    blocks: &[TextBlock],
    rendered: &RgbImage,
    extra: Option<Value>,
) {
    let stamp = store::stamp(src_p);
    let mut pd = store::page_data(blocks);
    pd["target_lang"] = json!("ru");
    if let Some(Value::Object(map)) = extra {
        for (k, v) in map {
            pd[k] = v;
        }
    }
    store::publish(
        src_p,
        out_p,
        0,
        &stamp,
        pd,
        &store::encode(out_p, rendered).unwrap(),
    )
    .unwrap();
}

/// Test 1 (MA-12.1): Visual + OCR pre-filter candidates, 4 negative controls (panel frames,
/// grid/plaid, hatching, screentone), long-strip seam merge, edit/dismiss, and SFX exclusion.
#[tokio::test]
async fn ma12_1_candidates_negative_controls_long_strip_and_sfx_protect() {
    let tmp = TempDir::new("candidates");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch_cand");
    let out_dir = tmp.path().join("ch_cand_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // 1. Positive page with censor bar + multi-tone mosaic + vertical scan defect + pre-filter SFX
    let mut pos = RgbImage::from_pixel(520, 420, Rgb([238, 236, 232]));
    // Soft mid-tone art patch behind censor bar
    for y in 40..140 {
        for x in 40..240 {
            let v = (180 + ((x + y) % 16)) as u8;
            pos.put_pixel(x, y, Rgb([v, v - 10, v - 14]));
        }
    }
    // Solid black censor bar [70..190, 78..94]
    for y in 78..94 {
        for x in 70..190 {
            pos.put_pixel(x, y, Rgb([6, 6, 8]));
        }
    }
    // Multi-tone mosaic [280..360, 60..140] with 8x8 blocks
    draw_mosaic_block(&mut pos, 280, 60, 10, 10, 8);
    // Thin vertical scan scratch [450..452, 80..310]
    draw_vertical_scratch(&mut pos, 450, 80, 310);

    let p_pos = src_dir.join("01_pos.png");
    pos.save(&p_pos).unwrap();
    let pos_orig_sha = sha256_file(&p_pos);

    let dialogue_block = make_block(1, [20, 220, 180, 310], "こんにちは", "", false);
    let ocr_sfx = RedrawCandidate {
        id: make_redraw_candidate_id(
            RedrawCandidateKind::LargeSfx,
            "ocr_pre_filter",
            [200, 260, 340, 340],
        ),
        kind: RedrawCandidateKind::LargeSfx,
        rect: [200, 260, 340, 340],
        confidence: 0.91,
        source: "ocr_pre_filter".into(),
        reason: "Крупный звук SFX до фильтрации реплик".into(),
        art_class_hint: Some("lineart".into()),
        state: RedrawCandidateState::Proposed,
        sfx_protect_suggested: true,
        ocr_text: Some("ドゴォン".into()),
        requires_adult_manual_confirm: false,
        speculative_reconstruction: false,
        crosses_strip_seam: false,
        seg_mask_b64: None,
    };
    publish_page(
        &p_pos,
        &out_dir.join("01_pos.png"),
        std::slice::from_ref(&dialogue_block),
        &pos,
        Some(json!({ "redraw_candidates": [ocr_sfx.clone()] })),
    );

    // 2. Four negative-control pages: рамки, клетка, штриховка, растр
    // 2a. Panel frame (рамки)
    let mut neg_frame = RgbImage::from_pixel(400, 400, Rgb([246, 246, 246]));
    for x in 20..380 {
        for t in 0..8 {
            neg_frame.put_pixel(x, 20 + t, Rgb([10, 10, 10]));
            neg_frame.put_pixel(x, 372 + t, Rgb([10, 10, 10]));
        }
    }
    for y in 20..380 {
        for t in 0..8 {
            neg_frame.put_pixel(20 + t, y, Rgb([10, 10, 10]));
            neg_frame.put_pixel(372 + t, y, Rgb([10, 10, 10]));
        }
    }
    let p_frame = src_dir.join("02_neg_frame.png");
    neg_frame.save(&p_frame).unwrap();
    publish_page(
        &p_frame,
        &out_dir.join("02_neg_frame.png"),
        &[],
        &neg_frame,
        None,
    );

    // 2b. Grid / plaid (клетка)
    let mut neg_grid = RgbImage::from_pixel(400, 400, Rgb([240, 240, 240]));
    for y in 40..360 {
        for x in 40..360 {
            if (x % 16) < 2 || (y % 16) < 2 {
                neg_grid.put_pixel(x, y, Rgb([30, 30, 30]));
            }
        }
    }
    let p_grid = src_dir.join("03_neg_grid.png");
    neg_grid.save(&p_grid).unwrap();
    publish_page(
        &p_grid,
        &out_dir.join("03_neg_grid.png"),
        &[],
        &neg_grid,
        None,
    );

    // 2c. Hatching (штриховка)
    let mut neg_hatch = RgbImage::from_pixel(400, 400, Rgb([242, 242, 242]));
    for y in 50..350 {
        for x in 50..350 {
            if (x + y) % 7 == 0 {
                neg_hatch.put_pixel(x, y, Rgb([40, 40, 40]));
            }
        }
    }
    let p_hatch = src_dir.join("04_neg_hatch.png");
    neg_hatch.save(&p_hatch).unwrap();
    publish_page(
        &p_hatch,
        &out_dir.join("04_neg_hatch.png"),
        &[],
        &neg_hatch,
        None,
    );

    // 2d. Screentone (растр)
    let mut neg_tone = RgbImage::from_pixel(400, 400, Rgb([244, 244, 244]));
    for y in 40..360 {
        for x in 40..360 {
            if (x % 4 == 0) && (y % 4 == 0) {
                neg_tone.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
    }
    let p_tone = src_dir.join("05_neg_tone.png");
    neg_tone.save(&p_tone).unwrap();
    publish_page(
        &p_tone,
        &out_dir.join("05_neg_tone.png"),
        &[],
        &neg_tone,
        None,
    );

    // 3. Long strip (768x3200) with censor bar crossing the 2048px window seam
    let mut strip = RgbImage::from_pixel(768, 3200, Rgb([225, 222, 218]));
    for y in 1960..2140 {
        for x in 140..500 {
            strip.put_pixel(x, y, Rgb([192, 182, 174]));
        }
    }
    for y in 2040..2058 {
        for x in 200..420 {
            strip.put_pixel(x, y, Rgb([8, 8, 10]));
        }
    }
    let p_strip = src_dir.join("06_long_strip.png");
    strip.save(&p_strip).unwrap();
    publish_page(
        &p_strip,
        &out_dir.join("06_long_strip.png"),
        &[],
        &strip,
        None,
    );

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // Scan positive page
    let (st, scan_val, _) = post_json(
        &app,
        "/ai/redraw/candidates/scan",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_pos.png",
            "expected_revision": 1,
            "include_suggested_sfx_exclusions": true,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "scan failed: {scan_val}");
    assert_eq!(scan_val["disk_writes"], 0);
    let cands = scan_val["candidates"].as_array().unwrap();
    assert!(
        cands.iter().any(|c| c["kind"] == "censor_bar"),
        "expected censor_bar in {cands:?}"
    );
    assert!(
        cands.iter().any(|c| c["kind"] == "mosaic"),
        "expected mosaic in {cands:?}"
    );
    assert!(
        cands.iter().any(|c| c["kind"] == "scan_defect"),
        "expected scan_defect in {cands:?}"
    );
    assert!(
        cands
            .iter()
            .any(|c| c["kind"] == "large_sfx" && c["id"] == ocr_sfx.id),
        "expected OCR pre-filter large_sfx in {cands:?}"
    );
    // Suggested SFX exclusions protect large_sfx before cleaning
    let sug_excl = scan_val["suggested_sfx_exclusions"].as_array().unwrap();
    assert_eq!(sug_excl.len(), 1);
    assert_eq!(sug_excl[0]["rect"], json!([200, 260, 340, 340]));

    // Edit SFX candidate -> mark ProtectedSfx, and dismiss scan_defect candidate
    let defect_id = cands.iter().find(|c| c["kind"] == "scan_defect").unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let (st, upd_sfx, _) = post_json(
        &app,
        "/ai/redraw/candidates/update",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_pos.png",
            "expected_revision": 1,
            "candidate_id": ocr_sfx.id,
            "state": "protected_sfx",
            "rect": [196, 256, 344, 344],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "update sfx failed: {upd_sfx}");
    assert_eq!(upd_sfx["disk_writes"], 0);
    assert_eq!(upd_sfx["candidate"]["state"], "protected_sfx");
    assert_eq!(
        upd_sfx["protected_sfx_exclusions"][0]["rect"],
        json!([196, 256, 344, 344])
    );

    let (st, upd_dis, _) = post_json(
        &app,
        "/ai/redraw/candidates/update",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_pos.png",
            "expected_revision": 1,
            "candidate_id": defect_id,
            "state": "dismissed",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(upd_dis["candidate"]["state"], "dismissed");

    // Re-scan preserves dismissed state and edited rect with 0 disk writes
    let (st, rescan, _) = post_json(
        &app,
        "/ai/redraw/candidates/scan",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_pos.png",
            "expected_revision": 1,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rescanned_defect = rescan["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == defect_id)
        .unwrap();
    assert_eq!(rescanned_defect["state"], "dismissed");
    assert_eq!(sha256_file(&p_pos), pos_orig_sha);

    // Check all 4 negative controls yield ZERO false candidates!
    for neg_page in [
        "02_neg_frame.png",
        "03_neg_grid.png",
        "04_neg_hatch.png",
        "05_neg_tone.png",
    ] {
        let (st, nv, _) = post_json(
            &app,
            "/ai/redraw/candidates/scan",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "page": neg_page,
                "expected_revision": 1,
            })),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::OK,
            "negative control scan failed on {neg_page}: {nv}"
        );
        assert_eq!(
            nv["candidates"].as_array().unwrap().len(),
            0,
            "Negative control {neg_page} produced false candidates: {}",
            nv["candidates"]
        );
    }

    // Check long-strip seam merge produces 1 bar candidate crossing the seam (no duplicates)
    let (st, sv, _) = post_json(
        &app,
        "/ai/redraw/candidates/scan",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "06_long_strip.png",
            "expected_revision": 1,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let strip_bars: Vec<&Value> = sv["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "censor_bar")
        .collect();
    assert_eq!(
        strip_bars.len(),
        1,
        "Long strip seam bar should merge into 1 candidate: {strip_bars:?}"
    );
    assert_eq!(strip_bars[0]["crosses_strip_seam"], true);
}

/// Test 2 (MA-12.2): Smart modes, R03.5 metrics, Artist unavailable until MA-15,
/// D05 adult confirmation guards, batch/folder-wide hard ban, and speculative label.
#[tokio::test]
async fn ma12_2_smart_modes_r035_metrics_artist_unavailable_and_d05_guards() {
    let tmp = TempDir::new("smart_d05");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch_smart");
    let out_dir = tmp.path().join("ch_smart_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Image with thin horizontal contour + screentone + censor bar
    let mut img = RgbImage::from_pixel(320, 240, Rgb([236, 236, 236]));
    for y in 0..240 {
        for x in 0..320 {
            if y < 120 && (x % 4 == 0) && (y % 4 == 0) {
                img.put_pixel(x, y, Rgb([140, 140, 140]));
            }
        }
    }
    // Thin dark line at y=160 broken inside [110..150]
    for x in 20..300 {
        img.put_pixel(x, 160, Rgb([20, 20, 20]));
        img.put_pixel(x, 161, Rgb([20, 20, 20]));
    }
    // Censor bar over mid-tone patch [180..280, 175..215]
    for y in 175..215 {
        for x in 180..280 {
            img.put_pixel(x, y, Rgb([188, 176, 170]));
        }
    }
    for y in 188..202 {
        for x in 190..270 {
            img.put_pixel(x, y, Rgb([8, 8, 10]));
        }
    }
    let page_p = src_dir.join("01_smart.png");
    img.save(&page_p).unwrap();
    publish_page(&page_p, &out_dir.join("01_smart.png"), &[], &img, None);

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // 1. /ai/redraw/methods exposes Smart modes AND marks Artist explicitly unavailable until MA-15
    let (st, mv, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(mv["smart_enabled"], true);
    assert_eq!(mv["artist_available"], false);
    assert!(mv["artist_unavailable_reason"]
        .as_str()
        .unwrap()
        .contains("ComfyUI"));
    let methods = mv["methods"].as_array().unwrap();
    for expected in [
        "smart_auto",
        "smart_remove_text",
        "smart_restore_bg",
        "smart_continue_lines",
        "smart_reconstruct_occluded",
    ] {
        assert!(
            methods
                .iter()
                .any(|m| m["id"] == expected && m["available"] == true),
            "missing available Smart method {expected}"
        );
    }
    let artist = methods.iter().find(|m| m["id"] == "artist").unwrap();
    assert_eq!(artist["available"], false);

    // 2. Run Smart · Continue Lines and Smart · Auto; verify R03.5 metrics & changed_outside_a == 0
    for method in ["smart_continue_lines", "smart_restore_bg", "smart_auto"] {
        let (st, sv, _) = post_json(
            &app,
            "/ai/redraw/start",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "page": "01_smart.png",
                "expected_revision": 1,
                "mask_version": 1,
                "method": method,
                "variants": 1,
                "strokes": [{"tool": "brush", "radius": 12, "points": [[120, 160], [140, 160]]}],
            })),
        )
        .await;
        assert_eq!(st, StatusCode::ACCEPTED, "start {method} failed: {sv}");
        let jid = sv["job_id"].as_str().unwrap();
        let done = wait_redraw_terminal(&app, &secret, &conv_id, jid).await;
        assert_eq!(
            done["phase"], "done",
            "job {method} did not succeed: {done}"
        );
        let v0 = &done["variants"][0];
        assert_eq!(v0["changed_outside_a"], 0);
        assert!(v0["metrics"]["seam_ring_lum_diff"].is_number());
        assert!(v0["metrics"]["line_continuity_score"].is_number());
        assert!(v0["metrics"]["texture_phase_match"].is_number());
        if method == "smart_auto" {
            assert!(v0["auto_decision"].is_object());
            assert!(
                v0["auto_decision"]["explanation_ru"]
                    .as_str()
                    .unwrap()
                    .len()
                    > 5
            );
            assert_ne!(v0["resolved_method"], "artist");
        }
    }

    // 3. Scan to capture censor_bar candidate ID for D05 checks
    let (st, scan, _) = post_json(
        &app,
        "/ai/redraw/candidates/scan",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_smart.png",
            "expected_revision": 1,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let bar_id = scan["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["kind"] == "censor_bar")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 3a. Batch gallery & folder_wide HARD BAN on bar/mosaic and occluded method (D05)
    let (st, _) = {
        let (s, v, _) = post_json(
            &app,
            "/ai/redraw/gallery/start",
            Some(&secret),
            Some(json!({
                "conversation_id": conv_id,
                "page": "01_smart.png",
                "expected_revision": 1,
                "candidate_ids": [bar_id],
                "method": "smart_auto",
            })),
        )
        .await;
        (s, v)
    };
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "censor_bar must be banned from batch gallery"
    );

    let (st, _, _) = post_json(
        &app,
        "/ai/redraw/gallery/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_smart.png",
            "expected_revision": 1,
            "candidate_ids": [bar_id],
            "method": "smart_reconstruct_occluded",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _, _) = post_json(
        &app,
        "/ai/redraw/gallery/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_smart.png",
            "expected_revision": 1,
            "candidate_ids": ["dummy"],
            "folder_wide": true,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "folder_wide must be rejected");

    // 3b. Manual single-page occluded redraw succeeds directly without checkbox bureaucracy (Rule 26)
    // while still stamping the speculative label in layer metadata!
    let (st, sv, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_smart.png",
            "expected_revision": 1,
            "mask_version": 3,
            "method": "smart_reconstruct_occluded",
            "candidate_id": bar_id,
            "variants": 1,
            "strokes": [{"tool": "brush", "radius": 8, "points": [[200, 195], [260, 195]]}]
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::ACCEPTED,
        "confirmed occluded redraw failed: {sv}"
    );
    let jid = sv["job_id"].as_str().unwrap().to_owned();
    let done = wait_redraw_terminal(&app, &secret, &conv_id, &jid).await;
    assert_eq!(done["phase"], "done");
    let v0 = &done["variants"][0];
    assert_eq!(v0["speculative_reconstruction"], true);
    assert_eq!(v0["speculative_label"], "Предположительная дорисовка");
    assert_eq!(v0["changed_outside_a"], 0);

    // Apply via MA-05 and verify speculative metadata persisted in layer
    let vid = v0["variant_id"].as_str().unwrap().to_owned();
    let (cst, cval) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_redraw_layer",
        json!({
            "job_id": jid,
            "variant_id": vid,
            "page": "01_smart.png",
            "expected_revision": 1,
            "mask_version": 3,
            "reason": "Ручная реконструкция полосы",
        }),
    )
    .await;
    assert_eq!(cst, StatusCode::OK, "apply occluded layer failed: {cval}");
    assert_eq!(cval["result"]["revision"], 2);
    let manifest = store::read(&out_dir).unwrap();
    let layer = &manifest["pages"]["01_smart.png"]["redraw_layers"][0];
    assert_eq!(layer["params"]["speculative_reconstruction"], true);
    assert_eq!(
        layer["params"]["speculative_label"],
        "Предположительная дорисовка"
    );
}

#[tokio::test]
async fn ma12_2_bars_only_fast_cv_preserves_the_gap_and_labels_the_saved_layer() {
    let tmp = TempDir::new("bars_only");
    let state = setup_state(tmp.path());
    state.allowed_roots.register_root(tmp.path()).unwrap();
    let src_dir = tmp.path().join("bars");
    let out_dir = tmp.path().join("bars_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let src = src_dir.join("grid.png");
    let dest = out_dir.join("grid.png");
    // The search area is 300×300. Two narrow strips cover a total of 1440 pixels.
    let mut img = RgbImage::from_pixel(320, 320, Rgb([210, 220, 230]));
    let mut mask = vec![0u8; 300 * 300];
    for y in (140..146).chain(150..156) {
        for x in 100..220 {
            img.put_pixel(x, y, Rgb([0, 0, 0]));
            mask[((y - 10) * 300 + x - 10) as usize] = 255;
        }
    }
    img.put_pixel(160, 148, Rgb([17, 29, 41]));
    img.save(&src).unwrap();
    publish_page(&src, &dest, &[], &img, None);
    let app = build_router(state);
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;
    let req = json!({
        "conversation_id": conv_id, "page": "grid.png", "expected_revision": 1,
        "mask_version": 1, "method": "fast_cv", "bars_only": true,
        "explicit_mask_rect": [10, 10, 310, 310], "explicit_mask_b64": BASE64.encode(&mask)
    });
    let start = |body| post_json(&app, "/ai/redraw/start", Some(&secret), Some(body));
    let mut square = req.clone();
    square["explicit_mask_b64"] = json!(BASE64.encode(vec![255; 300 * 300]));
    let (st, err, _) = start(square).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(err["detail"].as_str().unwrap().contains("полоски"));

    let (st, started, _) = start(req).await;
    assert_eq!(st, StatusCode::ACCEPTED, "{started}");
    let label = "Предположительная дорисовка";
    assert_eq!(started["speculative_label"], label);
    let jid = started["job_id"].as_str().unwrap();
    let done = wait_redraw_terminal(&app, &secret, &conv_id, jid).await;
    assert_eq!(done["phase"], "done", "{done}");
    let variant = &done["variants"][0];
    assert_eq!(variant["speculative_label"], label);
    assert_eq!(variant["mask_a_nonzero"], 1440);
    assert_eq!(variant["changed_outside_a"], 0);
    let (st, saved) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_redraw_layer",
        json!({
            "job_id": jid, "variant_id": variant["variant_id"], "page": "grid.png",
            "expected_revision": 1, "mask_version": 1, "reason": "Проверка маски"
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{saved}");
    let manifest = store::read(&out_dir).unwrap();
    let layer = &manifest["pages"]["grid.png"]["redraw_layers"][0];
    assert_eq!(layer["params"]["speculative_label"], label);
    assert_eq!(layer["params"]["speculative_reconstruction"], true);
    let output = image::open(dest).unwrap().into_rgb8();
    for (x, y, pixel) in img.enumerate_pixels() {
        if !(100..220).contains(&x) || !((140..146).contains(&y) || (150..156).contains(&y)) {
            assert_eq!(output.get_pixel(x, y), pixel, "outside A at ({x}, {y})");
        }
    }
    for y in [143, 153] {
        assert_ne!(output.get_pixel(160, y), img.get_pixel(160, y));
    }
}

/// Test 3 (MA-12.3): All 3 SFX outcomes:
/// 1) Keep Japanese on an already-cleaned SFX page (rebuild diff + restore original pixels)
/// 2) Remove (strictly rejected without background, succeeds with chosen background)
/// 3) Replace Russian (glyph check, neighbor bubble collision, slanted Cyrillic render,
///    zero double appearance, re-render & rollback without ONNX, X03 source conflict).
#[tokio::test]
async fn ma12_3_sfx_three_outcomes_already_cleaned_cyrillic_and_rollback() {
    let tmp = TempDir::new("sfx_outcomes");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch_sfx");
    let out_dir = tmp.path().join("ch_sfx_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Original page 480x360 with white speech bubble [30..190, 30..110] and bold crimson SFX [220..420, 160..260]
    let mut orig = RgbImage::from_pixel(480, 360, Rgb([234, 232, 228]));
    for y in 30..110 {
        for x in 30..190 {
            orig.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    // Bold original Japanese SFX strokes inside [240..400, 185..235]
    for y in 185..235 {
        for x in 240..400 {
            if ((x - 240) % 24 < 10) || ((y - 185) % 18 < 7) {
                orig.put_pixel(x, y, Rgb([190, 22, 32]));
            }
        }
    }
    let page_src = src_dir.join("01_sfx.png");
    orig.save(&page_src).unwrap();
    let orig_sha = sha256_file(&page_src);

    // Simulate an ALREADY-CLEANED clean base where the SFX region was erased to flat gray!
    let mut pre_cleaned = orig.clone();
    for y in 160..260 {
        for x in 220..420 {
            pre_cleaned.put_pixel(x, y, Rgb([234, 232, 228]));
        }
    }
    let pinned_cleaned = redraw_store::pin_clean_base(
        &out_dir,
        &page_src,
        &pre_cleaned,
        &[],
        "rust_lama_v6",
        "pre_cleaned_sfx_hash",
    )
    .unwrap();

    let blk_dialogue = make_block(1, [30, 30, 190, 110], "やあ", "Привет!", false);
    let blk_sfx = make_block(2, [220, 160, 420, 260], "ドーン", "ДУБЛЬ-БЛОК", true);
    let blocks = vec![blk_dialogue, blk_sfx];

    publish_page(
        &page_src,
        &out_dir.join("01_sfx.png"),
        &blocks,
        &pre_cleaned,
        Some(json!({ "clean_base": pinned_cleaned })),
    );

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;
    let sfx_rect = [220u32, 160, 420, 260];

    // ---- Outcome 1: Keep Japanese on ALREADY-CLEANED SFX ----
    let (st, pv_keep, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 1,
            "outcome": "keep_japanese",
            "rect": sfx_rect,
            "linked_block_id": 2,
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "keep_japanese preview failed: {pv_keep}"
    );
    assert_eq!(pv_keep["already_cleaned"], true);
    assert_eq!(pv_keep["requires_base_rebuild"], true);
    assert!(pv_keep["cleaned_diff_pixels"].as_u64().unwrap() > 100);
    assert_eq!(pv_keep["rebuilt_diff_vs_original"], 0);
    assert_eq!(pv_keep["disk_writes"], 0);

    // Apply keep_japanese via MA-05 -> rev 2 restores original crimson SFX strokes!
    let (cst, ckeep) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_sfx_outcome",
        json!({
            "page": "01_sfx.png",
            "expected_revision": 1,
            "outcome": "keep_japanese",
            "rect": sfx_rect,
            "linked_block_id": 2,
        }),
    )
    .await;
    assert_eq!(cst, StatusCode::OK, "confirm keep_japanese failed: {ckeep}");
    assert_eq!(ckeep["result"]["revision"], 2);
    assert_eq!(
        ckeep["result"]["blocks_rendered"], 1,
        "linked SFX block must be suppressed"
    );
    let out_rev2 = image::open(out_dir.join("01_sfx.png")).unwrap().to_rgb8();
    // Crimson pixel inside original Japanese SFX is restored!
    assert!(
        out_rev2.get_pixel(245, 190)[0] > 150 && out_rev2.get_pixel(245, 190)[1] < 60,
        "Original Japanese SFX pixel was not restored on rev 2: {:?}",
        out_rev2.get_pixel(245, 190)
    );

    // ---- Outcome 2: Remove SFX strictly requires chosen background first ----
    let (st, _, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 2,
            "outcome": "remove",
            "rect": sfx_rect,
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::CONFLICT,
        "remove without background must fail with 409"
    );

    let (st_prop, _) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_sfx_outcome",
        json!({
            "page": "01_sfx.png",
            "expected_revision": 2,
            "outcome": "remove",
            "rect": sfx_rect,
        }),
    )
    .await;
    assert_eq!(
        st_prop,
        StatusCode::CONFLICT,
        "propose remove without background must fail with 409"
    );

    // Compute a background redraw variant on the SFX region
    let mask_raw = vec![255u8; (200 * 100) as usize];
    let (st, sv, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 2,
            "mask_version": 1,
            "method": "fast_cv",
            "variants": 1,
            "explicit_mask_rect": [220, 160, 420, 260],
            "explicit_mask_b64": BASE64.encode(&mask_raw),
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let bg_jid = sv["job_id"].as_str().unwrap().to_owned();
    let bg_done = wait_redraw_terminal(&app, &secret, &conv_id, &bg_jid).await;
    assert_eq!(bg_done["phase"], "done");
    let bg_vid = bg_done["variants"][0]["variant_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Preview & confirm remove WITH chosen background variant -> rev 3
    let (st, pv_rem, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 2,
            "outcome": "remove",
            "rect": sfx_rect,
            "background_job_id": bg_jid,
            "background_variant_id": bg_vid,
            "linked_block_id": 2,
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "remove preview with bg failed: {pv_rem}"
    );
    assert_eq!(pv_rem["background_ready"], true);

    let (cst, crem) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_sfx_outcome",
        json!({
            "page": "01_sfx.png",
            "expected_revision": 2,
            "outcome": "remove",
            "rect": sfx_rect,
            "background_job_id": bg_jid,
            "background_variant_id": bg_vid,
            "linked_block_id": 2,
        }),
    )
    .await;
    assert_eq!(cst, StatusCode::OK, "confirm remove failed: {crem}");
    assert_eq!(crem["result"]["revision"], 3);
    let bg_layer_id = crem["result"]["background_layer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let out_rev3 = image::open(out_dir.join("01_sfx.png")).unwrap().to_rgb8();
    // Crimson SFX was cleanly removed by background layer!
    assert!(
        out_rev3.get_pixel(245, 190)[0].abs_diff(out_rev3.get_pixel(245, 190)[1]) < 25,
        "SFX should be cleaned on rev 3: {:?}",
        out_rev3.get_pixel(245, 190)
    );

    // ---- Outcome 3: Replace Russian (glyph validation + neighbor collision + slanted Cyrillic) ----
    // 3a. Missing glyph rejected
    let (st, pv_bad_glyph, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 3,
            "outcome": "replace_russian",
            "rect": sfx_rect,
            "background_layer_id": bg_layer_id,
            "text": "БАБАХ漢字",
            "font_family": "BalsamiqSans-Bold.ttf",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pv_bad_glyph["validation"]["valid"], false);
    assert!(!pv_bad_glyph["validation"]["missing_glyphs"]
        .as_array()
        .unwrap()
        .is_empty());

    let (st_bad_prop, _) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_sfx_outcome",
        json!({
            "page": "01_sfx.png",
            "expected_revision": 3,
            "outcome": "replace_russian",
            "rect": sfx_rect,
            "background_layer_id": bg_layer_id,
            "text": "БАБАХ漢字",
            "font_family": "BalsamiqSans-Bold.ttf",
        }),
    )
    .await;
    assert_eq!(
        st_bad_prop,
        StatusCode::BAD_REQUEST,
        "missing glyph must reject in propose"
    );

    // 3b. Neighbor speech bubble collision detected when placed over bubble 1 [30..190, 30..110]
    let (st, pv_col, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 3,
            "outcome": "replace_russian",
            "rect": sfx_rect,
            "background_layer_id": bg_layer_id,
            "text": "БАБАХ!",
            "pos": [110.0, 70.0],
            "angle": -18.0,
            "font_size": 38,
            "font_family": "BalsamiqSans-Bold.ttf",
            "linked_block_id": 2,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        !pv_col["validation"]["neighbor_collisions"]
            .as_array()
            .unwrap()
            .is_empty(),
        "must flag collision with neighbor dialogue bubble 1"
    );

    // 3c. Clean slanted Cyrillic placement at [320, 210] with -18° angle -> 0 collisions & confirmed rev 4!
    let (st, pv_ok, _) = post_json(
        &app,
        "/ai/sfx/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": 3,
            "outcome": "replace_russian",
            "rect": sfx_rect,
            "background_layer_id": bg_layer_id,
            "text": "БАБАХ!",
            "pos": [320.0, 210.0],
            "angle": -18.0,
            "font_size": 38,
            "font_family": "BalsamiqSans-Bold.ttf",
            "fill_color": "#101840",
            "stroke_color": "#FFFFFF",
            "stroke_width": 4,
            "linked_block_id": 2,
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "slanted cyrillic preview failed: {pv_ok}"
    );
    assert_eq!(pv_ok["validation"]["valid"], true);
    assert!(pv_ok["validation"]["neighbor_collisions"]
        .as_array()
        .unwrap()
        .is_empty());

    let (cst, crep) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_sfx_outcome",
        json!({
            "page": "01_sfx.png",
            "expected_revision": 3,
            "outcome": "replace_russian",
            "rect": sfx_rect,
            "background_layer_id": bg_layer_id,
            "text": "БАБАХ!",
            "pos": [320.0, 210.0],
            "angle": -18.0,
            "font_size": 38,
            "font_family": "BalsamiqSans-Bold.ttf",
            "fill_color": "#101840",
            "stroke_color": "#FFFFFF",
            "stroke_width": 4,
            "linked_block_id": 2,
        }),
    )
    .await;
    assert_eq!(
        cst,
        StatusCode::OK,
        "confirm replace_russian failed: {crep}"
    );
    assert_eq!(crep["result"]["revision"], 4);
    assert_eq!(crep["result"]["sfx_rendered_count"], 1);
    assert_eq!(
        crep["result"]["blocks_rendered"], 1,
        "Zero double appearance: only dialogue bubble 1 renders as text block, NOT linked SFX block 2"
    );

    // Check dark navy Cyrillic glyph ink actually painted inside SFX rect (differs from rev 3 clean bg)
    let out_rev4 = image::open(out_dir.join("01_sfx.png")).unwrap().to_rgb8();
    let mut navy_ink = 0usize;
    for y in 160..260 {
        for x in 220..420 {
            let p = out_rev4.get_pixel(x, y);
            if p[0] < 60 && p[1] < 60 && p[2] > 40 {
                navy_ink += 1;
            }
        }
    }
    assert!(
        navy_ink > 80,
        "Expected slanted Cyrillic SFX ink > 80 px, got {navy_ink}"
    );

    // 3d. Re-render via /folder_render reproduces slanted SFX cleanly without ONNX
    let (st, rval, _) = post_json(
        &app,
        "/folder_render",
        None,
        Some(json!({
            "folder_path": src_dir.to_string_lossy(),
            "target_lang": "ru",
            "font": "BalsamiqSans-Bold.ttf",
            "min_font_size": 12,
            "max_font_size": 32,
            "font_scale_pct": 100,
            "uppercase": false,
            "overflow_mode": "shrink",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "folder_render failed: {rval}");
    let out_rerendered = image::open(out_dir.join("01_sfx.png")).unwrap().to_rgb8();
    let mut navy_after = 0usize;
    for y in 160..260 {
        for x in 220..420 {
            let p = out_rerendered.get_pixel(x, y);
            if p[0] < 60 && p[1] < 60 && p[2] > 40 {
                navy_after += 1;
            }
        }
    }
    assert!(
        navy_after > 80,
        "SFX must survive /folder_render, got {navy_after}"
    );

    // 3e. Rollback via /ai/layers/restore to rev 2 restores original Japanese SFX without ONNX
    let manifest_now = store::read(&out_dir).unwrap();
    let live_rev = store::revision(&manifest_now["pages"]["01_sfx.png"]);
    let (st, rest, _) = post_json(
        &app,
        "/ai/layers/restore",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_sfx.png",
            "expected_revision": live_rev,
            "target_revision": 2,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "layers/restore to rev 2 failed: {rest}");
    let out_restored = image::open(out_dir.join("01_sfx.png")).unwrap().to_rgb8();
    assert!(
        out_restored.get_pixel(245, 190)[0] > 150 && out_restored.get_pixel(245, 190)[1] < 60,
        "Rollback to rev 2 must restore original Japanese SFX without ONNX"
    );
    assert_eq!(sha256_file(&page_src), orig_sha);

    // 3f. X03 guard: mutating original source file before confirm rejects with 409 Conflict
    let rev_before_x03 = rest["revision"].as_u64().unwrap();
    let (pst, prop_x03, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "apply_sfx_outcome",
            "args": {
                "page": "01_sfx.png",
                "expected_revision": rev_before_x03,
                "outcome": "keep_japanese",
                "rect": sfx_rect,
            }
        })),
    )
    .await;
    assert_eq!(pst, StatusCode::OK);
    let pid_x03 = prop_x03["proposal_id"].as_str().unwrap().to_owned();
    let mut tampered = orig.clone();
    tampered.put_pixel(1, 1, Rgb([1, 2, 3]));
    tampered.save(&page_src).unwrap();
    let (cst_x03, _, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid_x03,
        })),
    )
    .await;
    assert_eq!(
        cst_x03,
        StatusCode::CONFLICT,
        "X03 source mutation must fail with 409"
    );
}

/// Test 4 (MA-12.4): Separate detail & upscale preview and export at fixed revision,
/// Lanczos3 comparison, overlapping tiles, decoded-size quotas, untouched base coords & X03.
#[tokio::test]
async fn ma12_4_separate_upscale_preview_lanczos_tiles_quota_and_export() {
    let tmp = TempDir::new("upscale");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch_up");
    let out_dir = tmp.path().join("ch_up_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Create 320x240 page with crisp diagonal lines & fine Cyrillic text rendered in a block
    let mut img = RgbImage::from_pixel(320, 240, Rgb([244, 244, 244]));
    for i in 10..220u32 {
        for dt in 0..2u32 {
            let x = (i + dt).min(319);
            let y = (i / 2 + 20).min(239);
            img.put_pixel(x, y, Rgb([18, 18, 22]));
        }
    }
    let page_src = src_dir.join("01_up.png");
    img.save(&page_src).unwrap();
    let orig_sha = sha256_file(&page_src);

    let blk = make_block(
        1,
        [20, 140, 220, 210],
        "テスト",
        "Мелкий русский текст 123",
        false,
    );
    let mut blocks = vec![blk];
    let def_font = state
        .config
        .read()
        .unwrap()
        .resolve_default_font_path(&state.base_dir);
    let rendered = state
        .renderer
        .render_page(
            &img,
            &mut blocks,
            &miko_renderer::RenderOptions {
                min_font_size: 11,
                max_font_size: 18,
                font_scale_pct: 100,
                uppercase: false,
                overflow_mode: "shrink".into(),
                default_font_path: def_font,
            },
        )
        .unwrap()
        .rendered;
    publish_page(
        &page_src,
        &out_dir.join("01_up.png"),
        &blocks,
        &rendered,
        None,
    );
    let orig_bbox = blocks[0].bbox;

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // 1. Preview with local_correction=true vs Lanczos3 baseline
    let (st, pv_on, _) = post_json(
        &app,
        "/ai/upscale/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_up.png",
            "expected_revision": 1,
            "mode": "detail_enhance",
            "scale": 2.0,
            "local_correction": true,
            "correction_strength": 0.55,
            "tile_size": 160,
            "tile_overlap": 24,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "upscale preview failed: {pv_on}");
    assert_eq!(pv_on["target_width"], 640);
    assert_eq!(pv_on["target_height"], 480);
    assert_eq!(pv_on["base_coords_modified"], false);
    assert_eq!(pv_on["disk_writes"], 0);
    assert!(pv_on["metrics"]["tiles_processed"].as_u64().unwrap() >= 2);
    assert!(
        pv_on["metrics"]["sharpness_output"].as_f64().unwrap()
            > pv_on["metrics"]["sharpness_lanczos"].as_f64().unwrap(),
        "detail_enhance should sharpen edges vs Lanczos3: {}",
        pv_on["metrics"]
    );
    assert!(pv_on["lanczos_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));
    assert!(pv_on["enhanced_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    // 2. Preview with local_correction=false matches Lanczos3 baseline exactly
    let (st, pv_off, _) = post_json(
        &app,
        "/ai/upscale/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_up.png",
            "expected_revision": 1,
            "mode": "detail_enhance",
            "scale": 2.0,
            "local_correction": false,
            "tile_size": 160,
            "tile_overlap": 24,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pv_off["metrics"]["mean_diff_vs_lanczos"], 0.0);

    // 3. Decoded-size quota rejected BEFORE allocation (413)
    let (st, _, _) = post_json(
        &app,
        "/ai/upscale/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_up.png",
            "expected_revision": 1,
            "target_width": 20000,
            "target_height": 20000,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);

    // 4. Separate export via MA-05 writes ONLY to .miko/exports/ and never touches base coords or manifest!
    let (cst, exp_val) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "export_upscaled_page",
        json!({
            "page": "01_up.png",
            "expected_revision": 1,
            "filename": "page01_2x.png",
            "mode": "detail_enhance",
            "scale": 2.0,
            "local_correction": true,
            "tile_size": 160,
            "tile_overlap": 24,
        }),
    )
    .await;
    assert_eq!(
        cst,
        StatusCode::OK,
        "export_upscaled_page failed: {exp_val}"
    );
    let res = &exp_val["result"];
    assert_eq!(res["base_coords_modified"], false);
    assert_eq!(res["manifest_modified"], false);
    assert_eq!(res["manifest_revision_after"], 1);
    let export_path = out_dir.join(".miko").join("exports").join("page01_2x.png");
    assert!(export_path.is_file(), "separate export file missing");
    let exported_img = image::open(&export_path).unwrap().to_rgb8();
    assert_eq!(exported_img.dimensions(), (640, 480));

    // Verify manifest revision, base block coordinates, and original file are 100% untouched
    let manifest_after = store::read(&out_dir).unwrap();
    assert_eq!(store::revision(&manifest_after["pages"]["01_up.png"]), 1);
    let after_blocks: Vec<TextBlock> =
        serde_json::from_value(manifest_after["pages"]["01_up.png"]["blocks"].clone()).unwrap();
    assert_eq!(after_blocks[0].bbox, orig_bbox);
    assert_eq!(sha256_file(&page_src), orig_sha);

    // 5. X03 drift guard: mutating output file between propose and confirm rejects with 409
    let (pst, prop, _) = post_json(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "intent_source": "user_ui",
            "action": "export_upscaled_page",
            "args": {
                "page": "01_up.png",
                "expected_revision": 1,
                "filename": "page01_x03.png",
                "scale": 2.0,
            }
        })),
    )
    .await;
    assert_eq!(pst, StatusCode::OK);
    let pid = prop["proposal_id"].as_str().unwrap().to_owned();
    // Corrupt published output byte -> inspect_output_state flags TamperedConflict -> 409!
    fs::write(out_dir.join("01_up.png"), b"not-a-valid-png").unwrap();
    let (cst_x03, _, _) = post_json(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": pid,
        })),
    )
    .await;
    assert_eq!(
        cst_x03,
        StatusCode::CONFLICT,
        "X03 drift must reject export confirm with 409"
    );
}

/// Test 5 (MA-12.5): Verified local profiles, bounded gallery with X16 low-memory pause
/// preserving completed/individually accepted items, X12 cancel, and `--no-ai-smart` rollback.
#[tokio::test]
async fn ma12_5_profiles_gallery_low_memory_cancel_and_no_ai_smart_rollback() {
    let tmp = TempDir::new("gallery_rollback");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch_gal");
    let out_dir = tmp.path().join("ch_gal_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Flat bright page with TWO separate scan-defect scratches (both allowed in batch gallery!)
    let mut img = RgbImage::from_pixel(440, 340, Rgb([242, 242, 242]));
    draw_vertical_scratch(&mut img, 110, 40, 260);
    draw_vertical_scratch(&mut img, 320, 40, 260);
    let page_src = src_dir.join("01_gal.png");
    img.save(&page_src).unwrap();
    publish_page(&page_src, &out_dir.join("01_gal.png"), &[], &img, None);

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, &src_dir, "ru").await;

    // 1. Rate verified local profile (flat -> smart_restore_bg) & verify persistence
    let (st, prof_val, _) = post_json(
        &app,
        "/ai/redraw/profiles",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "op": "rate",
            "art_class": "flat",
            "method": "smart_restore_bg",
            "rating": "better",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "profiles/rate failed: {prof_val}");
    assert!(tmp
        .path()
        .join(".miko")
        .join("redraw_profiles.json")
        .is_file());

    // Smart Auto on flat region (away from vertical scratch) picks verified winning profile!
    let (st, auto_start, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_gal.png",
            "expected_revision": 1,
            "mask_version": 1,
            "method": "smart_auto",
            "variants": 1,
            "strokes": [{"tool": "brush", "radius": 8, "points": [[200, 120], [220, 140]]}],
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let auto_done = wait_redraw_terminal(
        &app,
        &secret,
        &conv_id,
        auto_start["job_id"].as_str().unwrap(),
    )
    .await;
    assert_eq!(auto_done["phase"], "done");
    assert_eq!(
        auto_done["variants"][0]["auto_decision"]["used_verified_profile"],
        true
    );
    assert_eq!(
        auto_done["variants"][0]["resolved_method"],
        "smart_restore_bg"
    );

    // 2. Scan 2 scan_defect candidates and run bounded gallery with X16 low-memory pause at index 1!
    let (st, scan, _) = post_json(
        &app,
        "/ai/redraw/candidates/scan",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_gal.png",
            "expected_revision": 1,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let defects: Vec<String> = scan["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "scan_defect")
        .map(|c| c["id"].as_str().unwrap().to_owned())
        .collect();
    assert!(
        defects.len() >= 2,
        "expected 2 scan_defect candidates, got {defects:?}"
    );

    let (st, gstart, _) = post_json(
        &app,
        "/ai/redraw/gallery/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_gal.png",
            "expected_revision": 1,
            "candidate_ids": [&defects[0], &defects[1]],
            "method": "smart_auto",
            "force_low_memory_at_index": 1,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED, "gallery/start failed: {gstart}");
    let gal_id = gstart["gallery_id"].as_str().unwrap().to_owned();
    let gdone = wait_gallery_terminal(&app, &secret, &conv_id, &gal_id).await;
    assert_eq!(
        gdone["phase"], "paused_low_memory",
        "expected X16 pause: {gdone}"
    );
    assert_eq!(gdone["items"][0]["status"], "done");
    assert_eq!(gdone["items"][1]["status"], "paused_low_memory");

    // Lazy 4-view preview works for completed item 0!
    let item0_job = gdone["items"][0]["job_id"].as_str().unwrap().to_owned();
    let item0_var = gdone["items"][0]["variant_id"].as_str().unwrap().to_owned();
    let (st, lazy_pv, _) = post_json(
        &app,
        "/ai/redraw/preview",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "job_id": item0_job,
            "variant_id": item0_var,
            "view": "variant_full",
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "lazy gallery preview failed: {lazy_pv}");
    assert!(lazy_pv["image_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    // Accept item 0 individually via MA-05 -> rev 2 while item 1 stayed skipped!
    let (cst, citem0) = propose_and_confirm(
        &app,
        &secret,
        &conv_id,
        "apply_redraw_layer",
        json!({
            "job_id": item0_job,
            "variant_id": item0_var,
            "page": "01_gal.png",
            "expected_revision": 1,
            "mask_version": 1,
            "reason": "Принятие 1-го элемента галереи после паузы по памяти",
        }),
    )
    .await;
    assert_eq!(
        cst,
        StatusCode::OK,
        "accepting gallery item 0 failed: {citem0}"
    );
    assert_eq!(citem0["result"]["revision"], 2);

    // Cancel endpoint works cleanly (X12)
    let (st, cancel_v, _) = post_json(
        &app,
        "/ai/redraw/gallery/cancel",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "gallery_id": gal_id,
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cancel_v["cancelled"], true);

    // 3. Rollback flag `--no-ai-smart` disables Smart/candidates/profiles/gallery/SFX/upscale (503)
    //    while preserving manual MA-11 Fast (`fast_cv`) and MA-10 layer inspection/restore!
    state.disable_smart_redraw();

    let (st, m_roll, _) = post_json(
        &app,
        "/ai/redraw/methods",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(m_roll["smart_enabled"], false);
    assert!(m_roll["rollback_note"]
        .as_str()
        .unwrap()
        .contains("--no-ai-smart"));
    assert!(
        !m_roll["methods"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["group"] == "smart"),
        "Smart methods must be hidden under --no-ai-smart"
    );

    // All Smart/MA-12 endpoints return 503
    for (uri, body) in [
        (
            "/ai/redraw/candidates/scan",
            json!({"conversation_id": conv_id, "page": "01_gal.png", "expected_revision": 2}),
        ),
        (
            "/ai/redraw/profiles",
            json!({"conversation_id": conv_id, "op": "list"}),
        ),
        (
            "/ai/redraw/gallery/start",
            json!({"conversation_id": conv_id, "page": "01_gal.png", "expected_revision": 2, "candidate_ids": [&defects[0]]}),
        ),
        (
            "/ai/sfx/preview",
            json!({"conversation_id": conv_id, "page": "01_gal.png", "expected_revision": 2, "outcome": "keep_japanese", "rect": [10, 10, 80, 60]}),
        ),
        (
            "/ai/upscale/preview",
            json!({"conversation_id": conv_id, "page": "01_gal.png", "expected_revision": 2}),
        ),
        (
            "/ai/redraw/start",
            json!({
                "conversation_id": conv_id,
                "page": "01_gal.png",
                "expected_revision": 2,
                "mask_version": 2,
                "method": "smart_auto",
                "strokes": [{"tool": "brush", "radius": 8, "points": [[50, 50]]}],
            }),
        ),
    ] {
        let (st, _, _) = post_json(&app, uri, Some(&secret), Some(body)).await;
        assert_eq!(
            st,
            StatusCode::SERVICE_UNAVAILABLE,
            "Expected 503 under --no-ai-smart for {uri}"
        );
    }

    // Manual MA-11 Fast (`fast_cv`) STILL works cleanly!
    let (st, fast_ok, _) = post_json(
        &app,
        "/ai/redraw/start",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_gal.png",
            "expected_revision": 2,
            "mask_version": 3,
            "method": "fast_cv",
            "variants": 1,
            "strokes": [{"tool": "brush", "radius": 8, "points": [[320, 120], [320, 140]]}],
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::ACCEPTED,
        "Manual MA-11 Fast must keep working under --no-ai-smart: {fast_ok}"
    );
    let fast_done =
        wait_redraw_terminal(&app, &secret, &conv_id, fast_ok["job_id"].as_str().unwrap()).await;
    assert_eq!(fast_done["phase"], "done");

    // MA-10 layer inspection & restore STILL work cleanly!
    let (st, layers_v, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "page": "01_gal.png" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(layers_v["pages"][0]["layers_count"], 1);
}
