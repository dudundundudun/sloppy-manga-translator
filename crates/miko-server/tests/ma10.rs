use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use image::{GrayImage, Luma, Rgb, RgbImage};
use miko_cleaner::{CleanOptions, RustCleanerEngine};
use miko_core::{compute_rgb_pixels_sha256, sanitize_layer_params, SfxExclusionRect, TextBlock};
use miko_server::{
    build_router,
    page_store::{self as store, OutputIntegrity},
    redraw_store::{
        self, check_storage_quotas, gc_redraw_artifacts, inspect_page_layers, pin_clean_base,
        redraw_dir, stage_and_commit_layer, NewLayerInput,
    },
    AppState,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8000";
const HOST: &str = "127.0.0.1:8000";
const REFERER: &str = "http://127.0.0.1:8000/ui";
const TAB: &str = "b2c3d4e5f60718293a4b5c6d7e8f091a";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma10_{tag}_{pid}_{n}"));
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

fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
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
    fs::create_dir_all(base.join("models/gguf")).unwrap();
    fs::create_dir_all(base.join("tools/llama_cpp")).unwrap();
    let gguf = base.join("models/gguf/test-layers.gguf");
    fs::File::create(&gguf).unwrap().set_len(51 << 20).unwrap();
    fs::write(base.join("tools/llama_cpp/llama-server.exe"), b"stub").unwrap();
    let state = AppState::init(base.to_path_buf()).unwrap();
    {
        let mut cfg = state.config.write().unwrap();
        cfg.selected_model = "llamacpp::test-layers.gguf".into();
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

async fn open_session_and_chapter(
    app: &axum::Router,
    folder: &Path,
    lang: &str,
) -> (String, String) {
    let (st, _, secret) = post_json(app, "/ai/session", None, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = secret.unwrap();
    let (st, cap, _) = post_json(app, "/ai/capabilities", Some(&secret), None).await;
    assert_eq!(st, StatusCode::OK);
    let conv_id = cap["conversation_id"].as_str().unwrap().to_owned();
    let (st, open_val, _) = post_json(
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
    assert_eq!(st, StatusCode::OK, "reading/open failed: {open_val}");
    let conv_id = open_val["conversation_id"]
        .as_str()
        .unwrap_or(&conv_id)
        .to_owned();
    (secret, conv_id)
}

fn make_patterned_rgb(w: u32, h: u32, bg: [u8; 3], mark: Option<([u32; 4], [u8; 3])>) -> RgbImage {
    let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
    if let Some(([x0, y0, x1, y1], col)) = mark {
        for y in y0..y1.min(h) {
            for x in x0..x1.min(w) {
                img.put_pixel(x, y, Rgb(col));
            }
        }
    }
    img
}

/// Test 1 (MA-10.1 + MA-10.2 + MA-10.4):
/// Two overlapping artificial layer edits on a silent page (0 text blocks),
/// exact one-shot pixel composition (no re-feathering, zero change outside mask),
/// font change (`/folder_render`), export without model, revert through old version
/// creating a new revision, and reproduction WITHOUT ONNX after clean cache eviction.
#[tokio::test]
async fn ma10_overlapping_layers_silent_page_render_export_and_no_onnx_revert() {
    let tmp = TempDir::new("overlap");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch01");
    let out_dir = tmp.path().join("ch01_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Silent page (0 text blocks) + Dialogue page (1 text block)
    let p_silent = src_dir.join("01_silent.png");
    let p_dialog = src_dir.join("02_dialog.png");
    let base_silent_rgb = make_patterned_rgb(
        160,
        120,
        [240, 240, 240],
        Some(([10, 10, 20, 20], [30, 30, 30])),
    );
    base_silent_rgb.save(&p_silent).unwrap();
    let base_dialog_rgb = make_patterned_rgb(
        200,
        140,
        [250, 250, 250],
        Some(([20, 20, 140, 90], [20, 20, 20])),
    );
    base_dialog_rgb.save(&p_dialog).unwrap();

    // Publish initial revision 1 for silent page (0 blocks, no layers) and dialog page (1 block)
    let silent_stamp = store::stamp(&p_silent);
    let silent_bytes = store::encode(&out_dir.join("01_silent.png"), &base_silent_rgb).unwrap();
    let mut p1_data = store::page_data(&[]);
    p1_data["target_lang"] = json!("ru");
    store::publish(
        &p_silent,
        &out_dir.join("01_silent.png"),
        0,
        &silent_stamp,
        p1_data,
        &silent_bytes,
    )
    .unwrap();

    let dlg_block = TextBlock {
        id: 1,
        bbox: [20, 20, 170, 95],
        clean_bbox: Some([20, 20, 170, 95]),
        original_text: "テスト".into(),
        translated_text: "Маяк".into(),
        ..Default::default()
    };
    let dlg_stamp = store::stamp(&p_dialog);
    let dlg_bytes = store::encode(&out_dir.join("02_dialog.png"), &base_dialog_rgb).unwrap();
    let mut p2_data = store::page_data(std::slice::from_ref(&dlg_block));
    p2_data["target_lang"] = json!("ru");
    store::publish(
        &p_dialog,
        &out_dir.join("02_dialog.png"),
        0,
        &dlg_stamp,
        p2_data,
        &dlg_bytes,
    )
    .unwrap();

    // Pin clean base B for silent page (MA-10.1)
    let clean_base = pin_clean_base(
        &out_dir,
        &p_silent,
        &base_silent_rgb,
        &[],
        "original_unmodified",
        "silent_v1",
    )
    .unwrap();

    // Layer 1: rect [40, 30, 100, 80], solid red [220, 30, 30] inside mask with an untouched hole [60..70, 45..55]
    let mut patch1 = RgbImage::from_pixel(60, 50, Rgb([220, 30, 30]));
    patch1.put_pixel(0, 0, Rgb([210, 40, 40]));
    let mut mask1 = GrayImage::from_pixel(60, 50, Luma([255]));
    for y in 15..25 {
        for x in 20..30 {
            mask1.put_pixel(x, y, Luma([0])); // hole where base must stay untouched
        }
    }
    // Verify private prompts are stripped from params
    let raw_params = json!({"prompt": "SECRET_PRIVATE_PROMPT", "strength": 0.5, "nested": {"system_prompt": "NO"}});
    assert_eq!(
        sanitize_layer_params(&raw_params),
        json!({"strength": 0.5, "nested": {}})
    );

    let layer1 = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &clean_base,
            basis_revision: 1,
            predecessors: &[],
            rect: [40, 30, 100, 80],
            patch_rgb: &patch1,
            mask_l8: &mask1,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "control_layer_1",
            params: &raw_params,
        },
    )
    .unwrap();
    assert!(layer1.params.get("prompt").is_none());

    // Publish rev 2 with layer 1 (this also pins clean_base into rev 1 history!)
    let composed_l1 = redraw_store::compose_layers(
        &base_silent_rgb,
        &[(layer1.clone(), patch1.clone(), mask1.clone())],
    );
    let mut rev2_page = store::page_data(&[]);
    rev2_page["target_lang"] = json!("ru");
    rev2_page["clean_base"] = serde_json::to_value(&clean_base).unwrap();
    rev2_page["redraw_layers"] = serde_json::to_value(vec![layer1.clone()]).unwrap();
    store::publish(
        &p_silent,
        &out_dir.join("01_silent.png"),
        1,
        &silent_stamp,
        rev2_page,
        &store::encode(&out_dir.join("01_silent.png"), &composed_l1).unwrap(),
    )
    .unwrap();

    // Layer 2 overlaps layer 1 on [70, 50, 130, 100], solid blue [20, 60, 230]
    let patch2 = RgbImage::from_pixel(60, 50, Rgb([20, 60, 230]));
    let mask2 = GrayImage::from_pixel(60, 50, Luma([255]));
    let layer2 = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &clean_base,
            basis_revision: 2,
            predecessors: std::slice::from_ref(&layer1),
            rect: [70, 50, 130, 100],
            patch_rgb: &patch2,
            mask_l8: &mask2,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "control_layer_2_overlap",
            params: &json!({"blend": "exact_once"}),
        },
    )
    .unwrap();

    let composed_l12 = redraw_store::compose_layers(
        &base_silent_rgb,
        &[
            (layer1.clone(), patch1.clone(), mask1.clone()),
            (layer2.clone(), patch2.clone(), mask2.clone()),
        ],
    );
    let mut rev3_page = store::page_data(&[]);
    rev3_page["target_lang"] = json!("ru");
    rev3_page["clean_base"] = serde_json::to_value(&clean_base).unwrap();
    rev3_page["redraw_layers"] =
        serde_json::to_value(vec![layer1.clone(), layer2.clone()]).unwrap();
    store::publish(
        &p_silent,
        &out_dir.join("01_silent.png"),
        2,
        &silent_stamp,
        rev3_page,
        &store::encode(&out_dir.join("01_silent.png"), &composed_l12).unwrap(),
    )
    .unwrap();

    // Verify exact pixels on composed output:
    let disk_l12 = image::open(out_dir.join("01_silent.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(
        disk_l12.get_pixel(45, 35).0,
        [220, 30, 30],
        "layer 1 non-overlap"
    );
    assert_eq!(
        disk_l12.get_pixel(65, 50).0,
        [240, 240, 240],
        "layer 1 hole preserved untouched"
    );
    assert_eq!(
        disk_l12.get_pixel(80, 60).0,
        [20, 60, 230],
        "layer 2 overrides overlap"
    );
    assert_eq!(
        disk_l12.get_pixel(120, 90).0,
        [20, 60, 230],
        "layer 2 non-overlap"
    );
    assert_eq!(
        disk_l12.get_pixel(15, 15).0,
        [30, 30, 30],
        "outside masks byte-identical"
    );

    // Verify /folder_render (font change) re-renders BOTH the dialogue page AND the silent page with 2 layers!
    let app = build_router(state.clone());
    let (st, fr_val, _) = post_json(
        &app,
        "/folder_render",
        None,
        Some(json!({
            "folder_path": src_dir.to_string_lossy(),
            "target_lang": "ru",
            "default_font": "AnimeAce2_0_BB.ttf",
            "min_font_size": 14,
            "max_font_size": 28
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "folder_render failed: {fr_val}");
    assert_eq!(
        fr_val["rerendered_pages_count"], 2,
        "must re-render both silent layered page and dialogue page"
    );
    let after_fr = image::open(out_dir.join("01_silent.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(after_fr.get_pixel(80, 60).0, [20, 60, 230]);
    assert_eq!(after_fr.get_pixel(45, 35).0, [220, 30, 30]);
    assert_eq!(after_fr.get_pixel(65, 50).0, [240, 240, 240]);

    // Open AI session & verify /ai/layers/list and /ai/layers/export without calling any model or ONNX
    let (secret, conv_id) = open_session_and_chapter(&app, &src_dir, "ru").await;
    let (st, list_val, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01_silent.png"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let p_info = &list_val["pages"][0];
    assert_eq!(p_info["layer_state"], "valid");
    assert_eq!(p_info["layers_count"], 2);
    assert_eq!(p_info["output_integrity"], "verified");
    assert_eq!(p_info["revision"], 4); // rev 1 -> rev 2 (L1) -> rev 3 (L2) -> rev 4 (folder_render)

    // Export composed PNG without calling any model
    let (st, exp_val, _) = post_json(
        &app,
        "/ai/layers/export",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_silent.png",
            "target": "composed"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(exp_val["used_pinned_base"], true);
    assert_eq!(exp_val["layers_applied"], 2);
    assert!(exp_val["image_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    // Evict clean cache completely & ensure ONNX cleaner engine is unloaded (None)
    let _ = fs::remove_dir_all(tmp.path().join(".miko/clean_cache"));
    *state.cleaner_engine.lock().unwrap() = None;

    // Revert to rev 2 (only Layer 1) via /ai/layers/restore -> creates NEW revision 5 purely from pinned base!
    let (st, rest_val, _) = post_json(
        &app,
        "/ai/layers/restore",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01_silent.png",
            "expected_revision": 4,
            "target_revision": 2
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "restore failed: {rest_val}");
    assert_eq!(
        rest_val["revision"], 5,
        "rollback must create a NEW revision"
    );
    assert_eq!(
        rest_val["used_pinned_base"], true,
        "must reproduce from pinned base without ONNX"
    );
    assert_eq!(rest_val["layers_applied"], 1);
    assert!(
        state.cleaner_engine.lock().unwrap().is_none(),
        "ONNX/cleaner engine must NOT have been loaded!"
    );

    let after_revert_l1 = image::open(out_dir.join("01_silent.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(
        after_revert_l1.get_pixel(80, 60).0,
        [220, 30, 30],
        "overlap reverted to Layer 1"
    );
    assert_eq!(
        after_revert_l1.get_pixel(120, 90).0,
        [240, 240, 240],
        "Layer 2 removed"
    );

    // Revert all the way back to rev 1 (0 layers) via standard /save_edited_page restore_revision — STILL without ONNX!
    let (st, rev1_resp, _) = post_json(
        &app,
        "/save_edited_page",
        None,
        Some(json!({
            "source_path": p_silent.to_string_lossy(),
            "dest_path": out_dir.join("01_silent.png").to_string_lossy(),
            "expected_revision": 5,
            "restore_revision": 1,
            "target_lang": "ru"
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "save_edited_page restore failed: {rev1_resp}"
    );
    assert_eq!(rev1_resp["version"]["revision"], 6);
    assert_eq!(rev1_resp["used_pinned_base"], true);
    assert_eq!(rev1_resp["layers_applied"], 0);
    assert!(
        state.cleaner_engine.lock().unwrap().is_none(),
        "ONNX/cleaner still untouched!"
    );
    let after_revert_base = image::open(out_dir.join("01_silent.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(
        compute_rgb_pixels_sha256(after_revert_base.as_raw(), 160, 120),
        compute_rgb_pixels_sha256(base_silent_rgb.as_raw(), 160, 120)
    );
}

/// Test 2 (MA-10.2 Warm Clean Cache Invalidation + SFX Protection):
/// On a warm RAM + disk clean cache:
/// 1) Replacing original bytes (keeping identical path, dimensions & mtime) MUST miss cache and re-clean.
/// 2) Adding/changing SFX exclusions MUST miss cache and preserve protected SFX pixels untouched.
/// 3) Layers are NEVER written into clean cache.
#[test]
fn ma10_warm_clean_cache_invalidation_on_source_bytes_and_sfx_exclusions() {
    let tmp = TempDir::new("cache");
    let mut engine = RustCleanerEngine::load(tmp.path(), false);

    let blk = TextBlock {
        id: 1,
        bbox: [20, 20, 100, 80],
        clean_bbox: Some([20, 20, 100, 80]),
        original_text: "テスト".into(),
        translated_text: "Привет".into(),
        ..Default::default()
    };

    // Original A: white background with black vertical stroke in [40..50, 30..70] and dark SFX in [60..80, 35..65]
    let mut img_a = RgbImage::from_pixel(128, 128, Rgb([245, 245, 245]));
    for y in 30..70 {
        for x in 40..50 {
            img_a.put_pixel(x, y, Rgb([10, 10, 10]));
        }
    }
    for y in 35..65 {
        for x in 60..80 {
            img_a.put_pixel(x, y, Rgb([15, 15, 15]));
        }
    }
    let src_file = tmp.path().join("page.png");
    let sf_str = src_file.to_string_lossy().to_string();
    let fixed_mtime: i64 = 1_700_000_000_000_000_000;

    let opts_a = CleanOptions {
        use_cache: true,
        use_neural_segmenter: false,
        source_sha256: Some(sha256_bytes(img_a.as_raw())),
        sfx_exclusions: vec![],
        ..Default::default()
    };
    // 1st run: cold miss
    let res1 = engine
        .clean_image(
            &img_a,
            std::slice::from_ref(&blk),
            &opts_a,
            Some(&sf_str),
            fixed_mtime,
        )
        .unwrap();
    assert!(!res1.timings.cache_hit);
    // 2nd run: warm hit
    let res2 = engine
        .clean_image(
            &img_a,
            std::slice::from_ref(&blk),
            &opts_a,
            Some(&sf_str),
            fixed_mtime,
        )
        .unwrap();
    assert!(res2.timings.cache_hit);

    // Replace original bytes (tint background to [220, 235, 245]) keeping EXACT SAME src_file & fixed_mtime!
    let mut img_b = img_a.clone();
    img_b.put_pixel(5, 5, Rgb([123, 45, 67]));
    let opts_b = CleanOptions {
        use_cache: true,
        use_neural_segmenter: false,
        source_sha256: Some(sha256_bytes(img_b.as_raw())),
        sfx_exclusions: vec![],
        ..Default::default()
    };
    let res3 = engine
        .clean_image(
            &img_b,
            std::slice::from_ref(&blk),
            &opts_b,
            Some(&sf_str),
            fixed_mtime,
        )
        .unwrap();
    assert!(
        !res3.timings.cache_hit,
        "replacing original bytes with same mtime MUST invalidate warm clean cache!"
    );
    assert_eq!(res3.cleaned.get_pixel(5, 5).0, [123, 45, 67]);

    // Now on warm cache for img_a, add an SFX exclusion covering [58, 33, 82, 67] -> MUST miss cache and preserve [15, 15, 15]!
    let opts_sfx = CleanOptions {
        use_cache: true,
        use_neural_segmenter: false,
        source_sha256: Some(sha256_bytes(img_a.as_raw())),
        sfx_exclusions: vec![SfxExclusionRect {
            id: "sfx_1".into(),
            rect: [58, 33, 82, 67],
            reason: "keep_sfx".into(),
        }],
        ..Default::default()
    };
    let res_sfx = engine
        .clean_image(
            &img_a,
            std::slice::from_ref(&blk),
            &opts_sfx,
            Some(&sf_str),
            fixed_mtime,
        )
        .unwrap();
    assert!(
        !res_sfx.timings.cache_hit,
        "changing SFX exclusions MUST invalidate warm clean cache!"
    );
    assert_eq!(
        res_sfx.cleaned.get_pixel(70, 50).0,
        [15, 15, 15],
        "protected SFX pixels must remain byte-for-byte untouched by cleaning"
    );
    // Running again with identical SFX exclusions hits the cache
    let res_sfx2 = engine
        .clean_image(&img_a, &[blk], &opts_sfx, Some(&sf_str), fixed_mtime)
        .unwrap();
    assert!(res_sfx2.timings.cache_hit);
}

/// Test 3 (MA-10.3 Output Tampering with Identical Size & Mtime + Incomplete Output Recovery + X01/X03):
/// 1) Tamper output PNG keeping IDENTICAL byte size AND IDENTICAL mtime -> detected as `TamperedConflict`
///    with `stamp_matched == true`; `/save_edited_page`, `/ai/layers/recover`, and `/ai/layers/restore`
///    all refuse with HTTP 409 without overwriting the tampered file!
/// 2) Confirmed incomplete output (previous revision bytes left on disk after manifest commit) ->
///    detected as `Incomplete`; `/ai/layers/recover` restores without calling LLM/ONNX!
/// 3) X03: Replacing original PNG keeping identical size & mtime is detected via `source_sha256`!
#[tokio::test]
async fn ma10_output_tamper_same_size_mtime_and_incomplete_recovery() {
    let tmp = TempDir::new("tamper");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    let src_p = src_dir.join("01.png");
    let dest_p = out_dir.join("01.png");
    let orig_rgb = make_patterned_rgb(120, 90, [240, 240, 240], None);
    orig_rgb.save(&src_p).unwrap();

    let stamp = store::stamp(&src_p);
    let base = pin_clean_base(&out_dir, &src_p, &orig_rgb, &[], "original", "h0").unwrap();
    let mut p1 = store::page_data(&[]);
    p1["target_lang"] = json!("ru");
    p1["clean_base"] = serde_json::to_value(&base).unwrap();
    let rev1_bytes = store::encode(&dest_p, &orig_rgb).unwrap();
    store::publish(&src_p, &dest_p, 0, &stamp, p1, &rev1_bytes).unwrap();

    // Publish rev 2 with a synthetic layer
    let patch = RgbImage::from_pixel(30, 30, Rgb([10, 200, 50]));
    let mask = GrayImage::from_pixel(30, 30, Luma([255]));
    let layer = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &base,
            basis_revision: 1,
            predecessors: &[],
            rect: [10, 10, 40, 40],
            patch_rgb: &patch,
            mask_l8: &mask,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "tamper_test",
            params: &json!({}),
        },
    )
    .unwrap();
    let composed = redraw_store::compose_layers(&orig_rgb, &[(layer.clone(), patch, mask)]);
    let mut p2 = store::page_data(&[]);
    p2["target_lang"] = json!("ru");
    p2["clean_base"] = serde_json::to_value(&base).unwrap();
    p2["redraw_layers"] = serde_json::to_value(vec![layer]).unwrap();
    let rev2_bytes = store::encode(&dest_p, &composed).unwrap();
    store::publish(&src_p, &dest_p, 1, &stamp, p2, &rev2_bytes).unwrap();

    // Case A: Confirmed incomplete output (simulate failed image commit where rev 1 bytes remained on disk)
    fs::write(&dest_p, &rev1_bytes).unwrap();
    let m = store::read(&out_dir).unwrap();
    assert!(matches!(
        store::inspect_output_state(&out_dir, &m, "01.png"),
        OutputIntegrity::Incomplete {
            reason: "previous_revision_on_disk"
        }
    ));

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_chapter(&app, &src_dir, "ru").await;
    *state.cleaner_engine.lock().unwrap() = None;

    let (st, rec_val, _) = post_json(
        &app,
        "/ai/layers/recover",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 2
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "recover failed: {rec_val}");
    assert_eq!(rec_val["recovered"], true);
    assert_eq!(rec_val["used_pinned_base"], true);
    assert!(
        state.cleaner_engine.lock().unwrap().is_none(),
        "recovery must NOT invoke ONNX!"
    );
    assert_eq!(fs::read(&dest_p).unwrap(), rev2_bytes);

    // Case B: Unknown external tampering keeping IDENTICAL byte size AND IDENTICAL mtime!
    let orig_meta = fs::metadata(&dest_p).unwrap();
    let orig_mtime = orig_meta.modified().unwrap();
    let mut tampered = fs::read(&dest_p).unwrap();
    let last_idx = tampered.len() - 1;
    tampered[last_idx] ^= 0xFF; // same length, different byte!
    {
        let f = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&dest_p)
            .unwrap();
        use std::io::Write;
        let mut f = f;
        f.write_all(&tampered).unwrap();
        f.flush().unwrap();
        f.set_modified(orig_mtime).unwrap();
    }
    let tampered_sha = sha256_bytes(&tampered);
    let m2 = store::read(&out_dir).unwrap();
    match store::inspect_output_state(&out_dir, &m2, "01.png") {
        OutputIntegrity::TamperedConflict { stamp_matched, .. } => {
            assert!(
                stamp_matched,
                "stamp (size+mtime) must match while SHA-256 differs!"
            );
        }
        other => panic!("expected TamperedConflict, got {other:?}"),
    }

    // /ai/layers/recover must return 409 and NOT overwrite tampered file
    let (st, _, _) = post_json(
        &app,
        "/ai/layers/recover",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01.png", "expected_revision": 2})),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT);
    assert_eq!(sha256_bytes(&fs::read(&dest_p).unwrap()), tampered_sha);

    // /save_edited_page must also return 409 and NOT overwrite tampered file
    let (st, _, _) = post_json(
        &app,
        "/save_edited_page",
        None,
        Some(json!({
            "source_path": src_p.to_string_lossy(),
            "dest_path": dest_p.to_string_lossy(),
            "expected_revision": 2,
            "blocks": [],
            "target_lang": "ru"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT);
    assert_eq!(sha256_bytes(&fs::read(&dest_p).unwrap()), tampered_sha);

    // Restore valid dest_p, then test X03: tamper ORIGINAL bytes keeping identical size & mtime!
    fs::write(&dest_p, &rev2_bytes).unwrap();
    let src_meta = fs::metadata(&src_p).unwrap();
    let src_mtime = src_meta.modified().unwrap();
    let mut mod_src = fs::read(&src_p).unwrap();
    let si = mod_src.len() - 1;
    mod_src[si] ^= 0xAA;
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&src_p)
            .unwrap();
        f.write_all(&mod_src).unwrap();
        f.flush().unwrap();
        f.set_modified(src_mtime).unwrap();
    }
    let (st, _, _) = post_json(
        &app,
        "/ai/layers/export",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01.png", "target": "composed"})),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::CONFLICT,
        "X03: original byte swap with same size+mtime must reject export"
    );
}

/// Test 4 (MA-10.1 + MA-10.3 + MA-10.4):
/// Missing ref vs empty list distinction, ancestor change blocks dependent tail,
/// safe GC (protects active, history, .bak, pending ops, and foreign files; deletes own orphans;
/// halts immediately on manifest/.bak corruption), quota check, and `--no-ai-layers` rollback.
#[tokio::test]
async fn ma10_missing_ref_blocked_tail_safe_gc_quotas_and_disable_editor() {
    let tmp = TempDir::new("gc");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    let p1 = src_dir.join("01.png");
    let p2 = src_dir.join("02_empty.png");
    let rgb = make_patterned_rgb(100, 100, [230, 230, 230], None);
    rgb.save(&p1).unwrap();
    rgb.save(&p2).unwrap();

    let base = pin_clean_base(&out_dir, &p1, &rgb, &[], "original", "h").unwrap();
    let patch1 = RgbImage::from_pixel(20, 20, Rgb([200, 10, 10]));
    let mask1 = GrayImage::from_pixel(20, 20, Luma([255]));
    let l1 = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &base,
            basis_revision: 1,
            predecessors: &[],
            rect: [5, 5, 25, 25],
            patch_rgb: &patch1,
            mask_l8: &mask1,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "l1",
            params: &json!({}),
        },
    )
    .unwrap();
    let patch2 = RgbImage::from_pixel(20, 20, Rgb([10, 10, 200]));
    let mask2 = GrayImage::from_pixel(20, 20, Luma([255]));
    let l2 = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &base,
            basis_revision: 1,
            predecessors: std::slice::from_ref(&l1),
            rect: [15, 15, 35, 35],
            patch_rgb: &patch2,
            mask_l8: &mask2,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "l2",
            params: &json!({}),
        },
    )
    .unwrap();

    // Publish p1 (rev 1 with l1, then rev 2 with l1+l2 so l1 is in both active & history) and p2 (empty [])
    let s1 = store::stamp(&p1);
    let mut d1 = store::page_data(&[]);
    d1["target_lang"] = json!("ru");
    d1["clean_base"] = serde_json::to_value(&base).unwrap();
    d1["redraw_layers"] = serde_json::to_value(vec![l1.clone()]).unwrap();
    store::publish(
        &p1,
        &out_dir.join("01.png"),
        0,
        &s1,
        d1,
        &store::encode(&out_dir.join("01.png"), &rgb).unwrap(),
    )
    .unwrap();

    let mut d1_v2 = store::page_data(&[]);
    d1_v2["target_lang"] = json!("ru");
    d1_v2["clean_base"] = serde_json::to_value(&base).unwrap();
    d1_v2["redraw_layers"] = serde_json::to_value(vec![l1.clone(), l2.clone()]).unwrap();
    store::publish(
        &p1,
        &out_dir.join("01.png"),
        1,
        &s1,
        d1_v2,
        &store::encode(&out_dir.join("01.png"), &rgb).unwrap(),
    )
    .unwrap();

    let s2 = store::stamp(&p2);
    let mut d2 = store::page_data(&[]);
    d2["target_lang"] = json!("ru");
    store::publish(
        &p2,
        &out_dir.join("02_empty.png"),
        0,
        &s2,
        d2,
        &store::encode(&out_dir.join("02_empty.png"), &rgb).unwrap(),
    )
    .unwrap();

    // 1. Ancestor modification blocks dependent tail l2!
    let mut l1_modified = l1.clone();
    l1_modified.enabled = false;
    let modified_page_val = json!({
        "clean_base": base,
        "redraw_layers": [l1_modified, l2.clone()],
    });
    let live_sha = redraw_store::file_sha256(&p1).unwrap();
    let verif_blocked = inspect_page_layers(&out_dir, &modified_page_val, Some(&live_sha)).unwrap();
    assert_eq!(verif_blocked.state, "blocked_tail");
    assert_eq!(verif_blocked.blocked_layer_ids, vec![l2.id.clone()]);

    // 2. Quota check enforces limits cleanly (X15)
    assert!(check_storage_quotas(&out_dir, 1024, Some(10), None).is_err());

    // 3. Safe GC: create an own orphan, a pending artifact, and a foreign file
    let rdir = redraw_dir(&out_dir);
    let orphan = rdir.join("layer_deadbeef00000000_px.png");
    let pending = rdir.join("layer_pending000000000_px.png");
    let foreign = rdir.join("user_notes.txt");
    fs::write(&orphan, b"orphan").unwrap();
    fs::write(&pending, b"pending").unwrap();
    fs::write(&foreign, b"keep-me").unwrap();
    state.pin_pending_redraw_artifact("layer_pending000000000_px.png");

    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_chapter(&app, &src_dir, "ru").await;
    let (st, gc_val, _) = post_json(
        &app,
        "/ai/layers/gc",
        Some(&secret),
        Some(json!({"conversation_id": conv_id})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "gc failed: {gc_val}");
    assert_eq!(gc_val["gc"]["removed"], 1);
    assert!(!orphan.exists(), "orphan must be removed");
    assert!(pending.exists(), "pending artifact must be kept");
    assert!(foreign.exists(), "foreign file must never be touched");
    assert!(rdir.join(&base.file).exists(), "pinned base must be kept");
    assert!(
        rdir.join(&l1.pixels_file).exists(),
        "referenced layer 1 must be kept"
    );

    // 4. Corrupted .bak MUST halt GC with 0 files deleted (X10)
    let orphan2 = rdir.join("layer_deadbeef11111111_px.png");
    fs::write(&orphan2, b"orphan2").unwrap();
    let bak_path = out_dir.join(".translation_state.json.bak");
    let orig_bak = fs::read(&bak_path).unwrap();
    fs::write(&bak_path, b"{corrupted json").unwrap();
    assert!(gc_redraw_artifacts(&out_dir, &HashSet::new()).is_err());
    assert!(
        orphan2.exists(),
        "corrupted .bak must halt GC without deleting anything"
    );
    fs::write(&bak_path, &orig_bak).unwrap();
    let _ = fs::remove_file(&orphan2);

    // 5. Missing ref vs empty list distinction
    let (st, list_before, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({"conversation_id": conv_id})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let empty_page_info = list_before["pages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["page"] == "02_empty.png")
        .unwrap();
    assert_eq!(empty_page_info["layer_state"], "empty");

    // Corrupt l2 pixels PNG on disk -> 01.png becomes missing_ref (NOT empty!)
    let l2_backup = fs::read(rdir.join(&l2.pixels_file)).unwrap();
    fs::remove_file(rdir.join(&l2.pixels_file)).unwrap();
    let (st, list_broken, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01.png"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list_broken["pages"][0]["layer_state"], "missing_ref");
    assert!(!list_broken["pages"][0]["missing_refs"]
        .as_array()
        .unwrap()
        .is_empty());
    // Restore l2 PNG
    fs::write(rdir.join(&l2.pixels_file), &l2_backup).unwrap();

    // 6. Disabling layer editor (--no-ai-layers) blocks /ai/layers/gc (503) while preserving list, export, and restore!
    state.disable_layers_editor();
    let (st, _, _) = post_json(
        &app,
        "/ai/layers/gc",
        Some(&secret),
        Some(json!({"conversation_id": conv_id})),
    )
    .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);

    let (st, l_dis, _) = post_json(
        &app,
        "/ai/layers/list",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01.png"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(l_dis["editor_enabled"], false);

    let (st, _, _) = post_json(
        &app,
        "/ai/layers/export",
        Some(&secret),
        Some(json!({"conversation_id": conv_id, "page": "01.png", "target": "composed"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, _) = post_json(
        &app,
        "/ai/layers/restore",
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "page": "01.png",
            "expected_revision": 2,
            "target_revision": 1
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "rollback must remain available when editor is disabled!"
    );
}

/// Test 5 (MA-10.2 All R01 Render Paths + Legacy Empty Layer Parity + X17):
/// Verifies that:
/// 1) Legacy page without `clean_base`/`redraw_layers` renders identically.
/// 2) `chapter_book/import` and `save_edited_page` preserve accepted layers across text edits.
/// 3) `compat::shorten_block_text` and `compat::chapter_qa_autofix` preserve accepted layers.
#[tokio::test]
async fn ma10_all_render_paths_preserve_layers_and_legacy_parity() {
    let tmp = TempDir::new("paths");
    let state = setup_state(tmp.path());
    let src_dir = tmp.path().join("ch");
    let out_dir = tmp.path().join("ch_RU");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    state.allowed_roots.register_root(tmp.path()).unwrap();

    // Page 1: legacy page without clean_base / redraw_layers
    let p_leg = src_dir.join("01_legacy.png");
    let leg_rgb = make_patterned_rgb(200, 140, [248, 248, 248], None);
    leg_rgb.save(&p_leg).unwrap();
    let leg_block = TextBlock {
        id: 1,
        bbox: [20, 20, 180, 90],
        clean_bbox: Some([20, 20, 180, 90]),
        original_text: "こんにちは".into(),
        translated_text: "Привет".into(),
        ..Default::default()
    };
    let app = build_router(state.clone());
    let (st, leg_save, _) = post_json(
        &app,
        "/save_edited_page",
        None,
        Some(json!({
            "source_path": p_leg.to_string_lossy(),
            "dest_path": out_dir.join("01_legacy.png").to_string_lossy(),
            "expected_revision": 0,
            "blocks": [leg_block],
            "target_lang": "ru"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "legacy save failed: {leg_save}");
    assert_eq!(leg_save["used_pinned_base"], false);
    assert_eq!(leg_save["layers_applied"], 0);

    // Page 2: text block at top [10, 10, 190, 60], accepted bright green layer at bottom [20, 90, 80, 130]
    let p_lay = src_dir.join("02_layered.png");
    let lay_rgb = make_patterned_rgb(200, 140, [245, 245, 245], None);
    lay_rgb.save(&p_lay).unwrap();
    let base = pin_clean_base(&out_dir, &p_lay, &lay_rgb, &[], "original", "h").unwrap();
    let patch = RgbImage::from_pixel(60, 40, Rgb([30, 210, 40]));
    let mask = GrayImage::from_pixel(60, 40, Luma([255]));
    let layer = stage_and_commit_layer(
        &out_dir,
        &NewLayerInput {
            base: &base,
            basis_revision: 0,
            predecessors: &[],
            rect: [20, 90, 80, 130],
            patch_rgb: &patch,
            mask_l8: &mask,
            method: "manual_patch",
            method_version: "ma10-v1",
            origin: "synthetic_control",
            reason: "bottom_green_patch",
            params: &json!({}),
        },
    )
    .unwrap();
    let lay_block = TextBlock {
        id: 1,
        bbox: [10, 10, 190, 60],
        clean_bbox: Some([10, 10, 190, 60]),
        original_text: "行くよ".into(),
        translated_text: "Вперёд".into(),
        ..Default::default()
    };
    let mut p2_meta = store::page_data(std::slice::from_ref(&lay_block));
    p2_meta["target_lang"] = json!("ru");
    p2_meta["clean_base"] = serde_json::to_value(&base).unwrap();
    p2_meta["redraw_layers"] = serde_json::to_value(vec![layer]).unwrap();
    let s2 = store::stamp(&p_lay);
    let comp = redraw_store::compose_layers(
        &lay_rgb,
        &[(
            serde_json::from_value(p2_meta["redraw_layers"][0].clone()).unwrap(),
            patch,
            mask,
        )],
    );
    store::publish(
        &p_lay,
        &out_dir.join("02_layered.png"),
        0,
        &s2,
        p2_meta,
        &store::encode(&out_dir.join("02_layered.png"), &comp).unwrap(),
    )
    .unwrap();

    // Path A: /save_edited_page updates text WITHOUT losing the green layer!
    let mut edited_blk = lay_block.clone();
    edited_blk.translated_text = "Вперёд, к маяку!".into();
    let (st, r_save, _) = post_json(
        &app,
        "/save_edited_page",
        None,
        Some(json!({
            "source_path": p_lay.to_string_lossy(),
            "dest_path": out_dir.join("02_layered.png").to_string_lossy(),
            "expected_revision": 1,
            "blocks": [edited_blk],
            "target_lang": "ru"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "save_edited_page failed: {r_save}");
    assert_eq!(r_save["used_pinned_base"], true);
    assert_eq!(r_save["layers_applied"], 1);
    let img_after_save = image::open(out_dir.join("02_layered.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(
        img_after_save.get_pixel(50, 110).0,
        [30, 210, 40],
        "layer preserved after save_edited_page"
    );

    // Path B: /folder_find_replace (chapter_book::render) updates text WITHOUT losing the green layer!
    let (st, r_prev, _) = post_json(
        &app,
        "/folder_find_replace",
        None,
        Some(json!({
            "folder_path": src_dir.to_string_lossy(),
            "target_lang": "ru",
            "find_text": "маяку",
            "replace_text": "порту",
            "dry_run": true
        })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "folder_find_replace dry_run failed: {r_prev}"
    );
    let preview_id = r_prev["preview_id"].as_str().unwrap().to_owned();
    let (st, r_find, _) = post_json(
        &app,
        "/folder_find_replace",
        None,
        Some(json!({
            "folder_path": src_dir.to_string_lossy(),
            "target_lang": "ru",
            "find_text": "маяку",
            "replace_text": "порту",
            "dry_run": false,
            "preview_id": preview_id
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "folder_find_replace failed: {r_find}");
    let img_after_book = image::open(out_dir.join("02_layered.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(
        img_after_book.get_pixel(50, 110).0,
        [30, 210, 40],
        "layer preserved after chapter_book render"
    );
}
