//! MA-13 end-to-end integration tests (Local Workflows, without ComfyUI):
//! - MA-13.1: SQLite WAL v2 -> v3 migration with `pre-ai-v2-*` backup, future schema refusal,
//!   durable `ai_workflow` / `ai_step` storage.
//! - MA-13.2: 4 presets, chat vs button identical canonical `plan_hash` for §1 request,
//!   cycle & forbidden `action_kind` rejection, explicit unavailable-step disclosure (no silent skip),
//!   atomic local templates.
//! - MA-13.3 & MA-13.4: 6-phase execution, Phase 4 `waiting_choice` without GPU, tab close/reopen
//!   survival (X07), separate accept/reject recording, QA -> Mask links, single Story trigger
//!   ownership suppressing early MA-04 auto-story, X13 double-delivery idempotency, X12 safe stop.
//! - MA-13.5: Crash/restart reconcile (X08/X09) & selective resume skipping verified `done` steps,
//!   single-page X03 conflict preserving `partial` (X11) even after report export, drift guard
//!   requiring `repreview_confirmed`, and `--no-ai-workflows` rollback.

use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use image::{Rgb, RgbImage};
use miko_core::{
    storage::workflow::{NewStepInput, NewWorkflowInput, WorkflowState, WorkflowStepState},
    StudioDb, TextBlock,
};
use miko_server::{build_router, page_store as store, AppState};
use serde_json::{json, Value};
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
const TAB_A: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f01";
const TAB_B: &str = "b2c3d4e5f60718293a4b5c6d7e8f0202";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma13_{tag}_{pid}_{n}"));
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
    state.allowed_roots.register_root(base).unwrap();
    state
}

async fn post_json_tab(
    app: &axum::Router,
    uri: &str,
    tab: &str,
    secret: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value, Option<String>) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("host", HOST)
        .header("origin", ORIGIN)
        .header("referer", REFERER)
        .header("x-miko-tab", tab)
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
    tab: &str,
    folder: &Path,
    lang: &str,
) -> (String, String) {
    let (st, _, secret) = post_json_tab(app, "/ai/session", tab, None, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = secret.unwrap();
    let (st, cap, _) = post_json_tab(app, "/ai/capabilities", tab, Some(&secret), None).await;
    assert_eq!(st, StatusCode::OK);
    let conv_id = cap["conversation_id"].as_str().unwrap().to_owned();
    let mut st = StatusCode::TOO_MANY_REQUESTS;
    let mut open_val = Value::Null;
    for _ in 0..10 {
        let (s, v, _) = post_json_tab(
            app,
            "/ai/reading/open",
            tab,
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

fn publish_page(src_p: &Path, out_p: &Path, blocks: &[TextBlock], img: &RgbImage, lang: &str) {
    let stamp = store::stamp(src_p);
    let mut pd = store::page_data(blocks);
    pd["target_lang"] = json!(lang);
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

/// Build a 2-page pre-translated chapter:
/// - `01.png`: bright canvas with a solid black censor bar + vertical scan scratch + dialogue + free-text SFX.
/// - `02.png`: clean dialogue page.
fn seed_two_page_chapter(base: &Path, name: &str, lang: &str) -> (PathBuf, PathBuf) {
    let src_dir = base.join("chapters").join(name);
    let out_dir = base
        .join("chapters")
        .join(format!("{name}_{}", lang.to_ascii_uppercase()));
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Page 1: soft mid-tone art patch + solid black censor bar + vertical scratch + SFX + dialogue
    let mut img1 = RgbImage::from_pixel(420, 420, Rgb([238, 236, 232]));
    for y in 40..140 {
        for x in 40..240 {
            let v = (180 + ((x + y) % 16)) as u8;
            img1.put_pixel(x, y, Rgb([v, v - 10, v - 14]));
        }
    }
    // Solid black censor bar (120x16) inside mid-tone art patch
    for y in 78..94 {
        for x in 70..190 {
            img1.put_pixel(x, y, Rgb([6, 6, 8]));
        }
    }
    // Vertical 2px scan scratch
    for y in 160..320 {
        img1.put_pixel(350, y, Rgb([22, 22, 24]));
        img1.put_pixel(351, y, Rgb([30, 30, 32]));
    }
    let src1 = src_dir.join("01.png");
    img1.save(&src1).unwrap();
    let b1 = vec![
        make_block(
            1,
            [20, 20, 140, 70],
            "先輩、待って！",
            "Сэмпай, подожди!",
            false,
        ),
        make_block(2, [30, 260, 160, 340], "ドンッ", "БАМ!", true),
    ];
    publish_page(&src1, &out_dir.join("01.png"), &b1, &img1, lang);

    // Page 2: normal dialogue
    let img2 = RgbImage::from_pixel(320, 420, Rgb([244, 244, 244]));
    let src2 = src_dir.join("02.png");
    img2.save(&src2).unwrap();
    let b2 = vec![make_block(
        1,
        [40, 40, 220, 110],
        "ここは危ないよ。",
        "Здесь опасно.",
        false,
    )];
    publish_page(&src2, &out_dir.join("02.png"), &b2, &img2, lang);

    (src_dir, out_dir)
}

async fn wait_workflow_state<F>(
    app: &axum::Router,
    tab: &str,
    secret: &str,
    conv_id: &str,
    wf_id: &str,
    pred: F,
) -> Value
where
    F: Fn(&str) -> bool,
{
    for _ in 0..160 {
        let (st, val, _) = post_json_tab(
            app,
            "/ai/workflows/status",
            tab,
            Some(secret),
            Some(json!({
                "conversation_id": conv_id,
                "workflow_id": wf_id,
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "workflows/status failed: {val}");
        let state_str = val["workflow"]["state"].as_str().unwrap_or("");
        if pred(state_str) {
            return val;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("workflow {wf_id} did not reach expected state in time");
}

#[test]
fn ma13_1_v2_to_v3_wal_migration_backup_and_future_schema_refusal() {
    let dir = TempDir::new("mig_v3");
    let db_path = dir.path().join(".miko").join("miko_studio.db");

    // 1. Create a v3 DB, seed series memory, then downgrade it to v2 with live WAL frames.
    {
        let db = StudioDb::open(&db_path).unwrap();
        db.create_series("Harbor Saga", "ma13_mig").unwrap();
    }
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             DROP TABLE IF EXISTS ai_step;
             DROP TABLE IF EXISTS ai_workflow;
             PRAGMA user_version = 2;",
        )
        .unwrap();
    }

    // 2. Re-open through StudioDb::open -> must create pre-ai-v2-* backup, upgrade to v3, preserve data.
    {
        let db = StudioDb::open(&db_path).unwrap();
        let series = db.list_series().unwrap();
        assert_eq!(series.len(), 1);
        assert_eq!(series[0].title, "Harbor Saga");
        let wfs = db.list_workflows(None, None, 10).unwrap();
        assert!(wfs.is_empty());
    }
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let ver: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(
            ver, 3,
            "expected SQLite user_version=3 after v2->v3 migration"
        );
    }
    let backups: Vec<String> = fs::read_dir(db_path.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("pre-ai-v2-"))
        .collect();
    assert!(
        !backups.is_empty(),
        "expected pre-ai-v2-* backup file before migrating v2->v3"
    );

    // 3. Future schema (user_version=42) must be refused cleanly.
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch("PRAGMA user_version = 42;").unwrap();
    }
    let future_err = StudioDb::open(&db_path);
    assert!(
        future_err.is_err(),
        "opening future SQLite schema v42 must fail cleanly"
    );
}

#[tokio::test]
async fn ma13_2_chat_vs_button_identical_plan_presets_validation_and_templates() {
    let dir = TempDir::new("plan_cmp");
    let (src_dir, _out_dir) = seed_two_page_chapter(dir.path(), "ch_cmp", "ru");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, TAB_A, &src_dir, "ru").await;

    // 1. Check 4 presets & closed action registry
    let (st, pres, _) = post_json_tab(
        &app,
        "/ai/workflows/presets",
        TAB_A,
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "presets failed: {pres}");
    assert_eq!(pres["workflows_enabled"], true);
    let p_ids: Vec<&str> = pres["presets"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .collect();
    assert_eq!(
        p_ids,
        vec![
            "translate_and_story",
            "check_ready_chapter",
            "redraw_proposals_only",
            "full_processing"
        ]
    );
    let allowed: Vec<&str> = pres["allowed_action_kinds"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(!allowed.contains(&"shell_exec"));
    assert!(!allowed.contains(&"comfyui_graph"));

    // 2. Compare §1 natural-language request from CHAT vs BUTTONS -> IDENTICAL canonical plan_hash & plan!
    let section1_text = "Переведи главу на русский, сохрани обращения, предложи варианты удаления звуков, проверь сомнительные места и сделай аннотацию, пересказ и список персонажей";
    let (st_c, prev_chat, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "chat",
            "chat_text": section1_text,
            "options": { "boundary_page": "01.png" }
        })),
    )
    .await;
    assert_eq!(st_c, StatusCode::OK, "chat preview failed: {prev_chat}");

    let (st_b, prev_btn, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "full_processing",
            "options": {
                "target_lang": "ru",
                "preserve_address": true,
                "include_qa": true,
                "sfx_policy": "propose_remove",
                "story_types": ["annotation", "retelling", "characters"],
                "boundary_page": "01.png",
                "use_memory": false,
                "series_id": null,
                "use_vision": false,
                "allow_partial": false,
                "export_report": true
            }
        })),
    )
    .await;
    assert_eq!(st_b, StatusCode::OK, "button preview failed: {prev_btn}");

    assert_eq!(prev_chat["plan_hash"], prev_btn["plan_hash"]);
    assert_eq!(prev_chat["plan"], prev_btn["plan"]);
    assert_eq!(prev_chat["scope"], prev_btn["scope"]);
    assert_eq!(prev_chat["skips"], prev_btn["skips"]);
    assert_eq!(prev_chat["disk_writes"], prev_btn["disk_writes"]);
    assert_eq!(prev_chat["cost_bounds"]["local_only_locked"], true);
    assert_eq!(prev_chat["cost_bounds"]["comfyui_used"], false);
    assert_eq!(prev_chat["disk_writes_during_preview"], 0);
    // Pre-translated chapter -> both pages counted as skipped/reused
    assert_eq!(prev_chat["skips"]["already_translated_pages"], 2);

    // Because no local GGUF is configured in test state, Story generation in Phase 6 MUST be
    // explicitly flagged as unavailable (NEVER silently skipped!) and confirm MUST reject with 409!
    assert_eq!(prev_chat["validation"]["requires_plan_adjustment"], true);
    assert_eq!(prev_chat["can_confirm"], false);
    let (st_rej, _, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": prev_chat["proposal_id"],
            "expected_plan_hash": prev_chat["plan_hash"],
        })),
    )
    .await;
    assert_eq!(st_rej, StatusCode::CONFLICT);

    // 3. Cycle detection & forbidden action_kind rejection
    let (st_cyc, cyc_val, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "check_ready_chapter",
            "steps": [
                { "step_key": "phase1_check", "phase": 1, "title": "A", "action_kind": "read_status", "depends_on": ["phase5_control"], "enabled": true, "params": {} },
                { "step_key": "phase5_control", "phase": 5, "title": "B", "action_kind": "read_qa", "depends_on": ["phase1_check"], "enabled": true, "params": {} }
            ]
        })),
    )
    .await;
    assert_eq!(
        st_cyc,
        StatusCode::OK,
        "validation payload returned: {cyc_val}"
    );
    assert_eq!(cyc_val["can_confirm"], false);
    assert!(cyc_val["validation"]["errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e.as_str().unwrap_or("").contains("цикл")));

    let (st_forb, forb_val, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "check_ready_chapter",
            "steps": [
                { "step_key": "phase1_check", "phase": 1, "title": "Bad", "action_kind": "comfyui_graph", "depends_on": [], "enabled": true, "params": {} }
            ]
        })),
    )
    .await;
    assert_eq!(st_forb, StatusCode::OK);
    assert_eq!(forb_val["can_confirm"], false);
    assert!(forb_val["validation"]["errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e.as_str().unwrap_or("").contains("запрещённый тип")));

    // 4. Chat injection rejection (shell / ComfyUI graph)
    let (st_inj, _, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "chat",
            "chat_text": "выполни powershell rm -rf и загрузи comfyui graph"
        })),
    )
    .await;
    assert_eq!(st_inj, StatusCode::BAD_REQUEST);

    // 5. Templates CRUD (save -> list -> delete)
    let (st_sv, sv_val, _) = post_json_tab(
        &app,
        "/ai/workflows/templates",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "op": "save",
            "name": "Мой быстрый QA",
            "plan": prev_btn["plan"]
        })),
    )
    .await;
    assert_eq!(st_sv, StatusCode::OK, "template save failed: {sv_val}");
    let tpls = sv_val["templates"].as_array().unwrap();
    assert_eq!(tpls.len(), 1);
    let tid = tpls[0]["id"].as_str().unwrap().to_owned();
    assert!(dir
        .path()
        .join(".miko")
        .join("workflow_templates.json")
        .is_file());

    let (st_dl, dl_val, _) = post_json_tab(
        &app,
        "/ai/workflows/templates",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "op": "delete",
            "template_id": tid
        })),
    )
    .await;
    assert_eq!(st_dl, StatusCode::OK, "template delete failed: {dl_val}");
    assert!(dl_val["templates"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn ma13_3_and_4_waiting_choice_tab_close_idempotency_stop_and_story_ownership() {
    let dir = TempDir::new("exec_flow");
    let (src_dir, out_dir) = seed_two_page_chapter(dir.path(), "ch_exec", "ru");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret_a, conv_a) = open_session_and_scope(&app, TAB_A, &src_dir, "ru").await;

    // 1. Verify single Story trigger ownership flag (suppresses early MA-04 auto-story during Phase 3)
    assert!(!state.is_story_trigger_owned_by_workflow(&src_dir.to_string_lossy(), "ru"));
    state.claim_workflow_story_owner(&src_dir.to_string_lossy(), "ru");
    assert!(state.is_story_trigger_owned_by_workflow(&src_dir.to_string_lossy(), "ru"));
    state.release_workflow_story_owner(&src_dir.to_string_lossy(), "ru");
    assert!(!state.is_story_trigger_owned_by_workflow(&src_dir.to_string_lossy(), "ru"));

    // 2. Preview `redraw_proposals_only` (does not require local GGUF -> valid & confirmable!)
    let (st_p, prev, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret_a),
        Some(json!({
            "conversation_id": conv_a,
            "entry_point": "button",
            "preset": "redraw_proposals_only"
        })),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK, "preview failed: {prev}");
    assert_eq!(prev["can_confirm"], true);
    let pid = prev["proposal_id"].as_str().unwrap().to_owned();
    let phash = prev["plan_hash"].as_str().unwrap().to_owned();

    // Wrong expected_plan_hash -> 409
    let (st_bad_h, _, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_A,
        Some(&secret_a),
        Some(json!({
            "conversation_id": conv_a,
            "proposal_id": pid,
            "expected_plan_hash": "0000000000000000",
            "operation_key": "op_ma13_unique_1"
        })),
    )
    .await;
    assert_eq!(st_bad_h, StatusCode::CONFLICT);

    // 3. Confirm + X13 double-delivery idempotency
    let (st_c1, conf1, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_A,
        Some(&secret_a),
        Some(json!({
            "conversation_id": conv_a,
            "proposal_id": pid,
            "expected_plan_hash": phash,
            "operation_key": "op_ma13_unique_1"
        })),
    )
    .await;
    assert_eq!(st_c1, StatusCode::ACCEPTED, "confirm 1 failed: {conf1}");
    assert_eq!(conf1["replayed"], false);
    let wf_id = conf1["workflow"]["id"].as_str().unwrap().to_owned();

    // Second delivery with SAME operation_key & plan_hash -> replayed=true, SAME wf_id!
    let (st_c2, conf2, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_A,
        Some(&secret_a),
        Some(json!({
            "conversation_id": conv_a,
            "proposal_id": pid,
            "expected_plan_hash": phash,
            "operation_key": "op_ma13_unique_1"
        })),
    )
    .await;
    assert_eq!(st_c2, StatusCode::OK, "confirm 2 failed: {conf2}");
    assert_eq!(conf2["replayed"], true);
    assert_eq!(conf2["workflow"]["id"], wf_id);

    // 4. Wait until Phase 4 pauses in `waiting_choice` (GPU released)
    let w_choice = wait_workflow_state(&app, TAB_A, &secret_a, &conv_a, &wf_id, |s| {
        s == "waiting_choice"
    })
    .await;
    assert_eq!(w_choice["workflow"]["state_label"], "ждёт выбора");
    let steps = w_choice["workflow"]["steps"].as_array().unwrap();
    let p4 = steps
        .iter()
        .find(|s| s["step_key"] == "phase4_choice")
        .unwrap();
    assert_eq!(p4["checkpoint"]["gpu_held"], false);
    let proposals = p4["checkpoint"]["proposals"].as_array().unwrap();
    assert!(
        !proposals.is_empty(),
        "expected candidates (bar/scratch/sfx) in Phase 4 waiting_choice"
    );
    // D05: censor bar MUST be flagged restricted_d05=true
    let has_d05_bar = proposals
        .iter()
        .any(|p| p["kind"] == "censor_bar" && p["restricted_d05"] == true);
    assert!(
        has_d05_bar,
        "expected censor_bar with restricted_d05=true in {proposals:?}"
    );

    // 5. X07: Simulate closing Tab A and opening brand-new Tab B -> workflow survives!
    let (secret_b, conv_b) = open_session_and_scope(&app, TAB_B, &src_dir, "ru").await;
    let (st_list, list_val, _) = post_json_tab(
        &app,
        "/ai/workflows/list",
        TAB_B,
        Some(&secret_b),
        Some(json!({ "conversation_id": conv_b, "current_chapter_only": true })),
    )
    .await;
    assert_eq!(st_list, StatusCode::OK);
    assert!(list_val["workflows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["id"] == wf_id && w["state"] == "waiting_choice"));

    // 6. Decide in Tab B: accept first proposal, reject second (if present), proceed=true
    let accept_id = proposals[0]["id"].as_str().unwrap().to_owned();
    let reject_ids: Vec<String> = proposals
        .get(1)
        .and_then(|p| p["id"].as_str())
        .map(|s| vec![s.to_owned()])
        .unwrap_or_default();
    let (st_dec, dec_val, _) = post_json_tab(
        &app,
        "/ai/workflows/decide",
        TAB_B,
        Some(&secret_b),
        Some(json!({
            "conversation_id": conv_b,
            "workflow_id": wf_id,
            "accept_ids": [accept_id],
            "reject_ids": reject_ids,
            "proceed": true
        })),
    )
    .await;
    assert_eq!(st_dec, StatusCode::OK, "decide failed: {dec_val}");

    // Wait for Phases 5-6 to finish cleanly (`done`)
    let done_val = wait_workflow_state(&app, TAB_B, &secret_b, &conv_b, &wf_id, |s| {
        matches!(s, "done" | "partial" | "failed")
    })
    .await;
    assert_eq!(
        done_val["workflow"]["state"], "done",
        "expected done: {done_val}"
    );
    assert_eq!(done_val["workflow"]["state_label"], "завершено");
    let done_p4 = done_val["workflow"]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["step_key"] == "phase4_choice")
        .unwrap();
    assert_eq!(done_p4["result"]["accepted_count"], 1);
    assert_eq!(done_p4["result"]["rejected_count"], reject_ids.len());
    // Report file written atomically to <out_dir>/.miko/workflow_reports/wf_<id>.json
    let rep_path = out_dir
        .join(".miko")
        .join("workflow_reports")
        .join(format!("wf_{wf_id}.json"));
    assert!(
        rep_path.is_file(),
        "expected workflow report at {}",
        rep_path.display()
    );

    // 7. X12 safe stop during waiting_choice: unaccepted drawings NOT published, published pages preserved
    let (st_p2, prev2, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_B,
        Some(&secret_b),
        Some(json!({
            "conversation_id": conv_b,
            "entry_point": "button",
            "preset": "redraw_proposals_only"
        })),
    )
    .await;
    assert_eq!(st_p2, StatusCode::OK);
    let (st_c_stop, conf_stop, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_B,
        Some(&secret_b),
        Some(json!({
            "conversation_id": conv_b,
            "proposal_id": prev2["proposal_id"],
            "expected_plan_hash": prev2["plan_hash"]
        })),
    )
    .await;
    assert_eq!(st_c_stop, StatusCode::ACCEPTED);
    let stop_wf_id = conf_stop["workflow"]["id"].as_str().unwrap().to_owned();
    let _ = wait_workflow_state(&app, TAB_B, &secret_b, &conv_b, &stop_wf_id, |s| {
        s == "waiting_choice"
    })
    .await;
    let (st_stop, stop_val, _) = post_json_tab(
        &app,
        "/ai/workflows/stop",
        TAB_B,
        Some(&secret_b),
        Some(json!({
            "conversation_id": conv_b,
            "workflow_id": stop_wf_id
        })),
    )
    .await;
    assert_eq!(st_stop, StatusCode::OK, "stop failed: {stop_val}");
    assert_eq!(stop_val["workflow"]["state"], "stopped");
    assert_eq!(stop_val["workflow"]["state_label"], "остановлено");
    assert_eq!(
        stop_val["workflow"]["report"]["unaccepted_drawings_published"],
        false
    );
    assert_eq!(stop_val["workflow"]["report"]["published_preserved"], true);
}

#[tokio::test]
async fn ma13_5_crash_reconcile_selective_resume_partial_x11_drift_and_rollback() {
    let dir = TempDir::new("rec_x11");
    let (src_dir, out_dir) = seed_two_page_chapter(dir.path(), "ch_rec", "ru");

    // -----------------------------------------------------------------------
    // Part A: Simulated crash mid-workflow -> restart AppState -> reconcile -> selective resume
    // -----------------------------------------------------------------------
    let crash_wf_id: String = {
        let state1 = setup_state(dir.path());
        let scope_json = json!({
            "folder_path": src_dir.to_string_lossy(),
            "target_lang": "ru",
            "pages": ["01.png", "02.png"],
            "total_pages": 2
        })
        .to_string();
        let options_val = json!({
            "target_lang": "ru",
            "preserve_address": true,
            "include_qa": true,
            "sfx_policy": "keep_japanese",
            "story_types": [],
            "boundary_page": null,
            "use_memory": false,
            "series_id": null,
            "use_vision": false,
            "allow_partial": true,
            "export_report": true
        });
        let steps_spec = json!([
            { "step_key": "phase1_check", "phase": 1, "title": "Проверка", "action_kind": "read_status", "depends_on": [], "enabled": true, "params": {} },
            { "step_key": "phase2_read", "phase": 2, "title": "Кандидаты", "action_kind": "search_chapter", "depends_on": ["phase1_check"], "enabled": true, "params": {} },
            { "step_key": "phase5_control", "phase": 5, "title": "Контроль", "action_kind": "read_qa", "depends_on": ["phase1_check"], "enabled": true, "params": {} },
            { "step_key": "phase6_summary", "phase": 6, "title": "Итог", "action_kind": "read_report", "depends_on": ["phase1_check"], "enabled": true, "params": {} }
        ]);
        let plan_json = json!({
            "schema_version": 1,
            "preset": "check_ready_chapter",
            "title": "Проверка готовой главы",
            "options": options_val,
            "steps": steps_spec
        })
        .to_string();
        let (created, _) = state1
            .db
            .create_workflow_with_steps(
                &NewWorkflowInput {
                    operation_key: "op_crash_001".into(),
                    schema_version: 1,
                    preset: "check_ready_chapter".into(),
                    title: "Проверка готовой главы".into(),
                    entry_point: "button".into(),
                    owner_tab: TAB_A.into(),
                    folder_path: src_dir.to_string_lossy().into_owned(),
                    target_lang: "ru".into(),
                    scope_json,
                    plan_json,
                    plan_hash: "crash_plan_hash_001".into(),
                    options_json: options_val.to_string(),
                    initial_state: WorkflowState::Running,
                },
                &[
                    NewStepInput {
                        step_key: "phase1_check".into(),
                        phase: 1,
                        action_kind: "read_status".into(),
                        depends_on_json: "[]".into(),
                        enabled: true,
                        params_json: "{}".into(),
                        input_version_hash: String::new(),
                        initial_state: WorkflowStepState::Done,
                        result_json: json!({"sentinel_pre_crash": true}).to_string(),
                        error_text: String::new(),
                    },
                    NewStepInput {
                        step_key: "phase2_read".into(),
                        phase: 2,
                        action_kind: "search_chapter".into(),
                        depends_on_json: r#"["phase1_check"]"#.into(),
                        enabled: true,
                        params_json: "{}".into(),
                        input_version_hash: String::new(),
                        initial_state: WorkflowStepState::Running,
                        result_json: "{}".into(),
                        error_text: String::new(),
                    },
                    NewStepInput {
                        step_key: "phase5_control".into(),
                        phase: 5,
                        action_kind: "read_qa".into(),
                        depends_on_json: r#"["phase1_check"]"#.into(),
                        enabled: true,
                        params_json: "{}".into(),
                        input_version_hash: String::new(),
                        initial_state: WorkflowStepState::Queued,
                        result_json: "{}".into(),
                        error_text: String::new(),
                    },
                    NewStepInput {
                        step_key: "phase6_summary".into(),
                        phase: 6,
                        action_kind: "read_report".into(),
                        depends_on_json: r#"["phase1_check"]"#.into(),
                        enabled: true,
                        params_json: "{}".into(),
                        input_version_hash: String::new(),
                        initial_state: WorkflowStepState::Queued,
                        result_json: "{}".into(),
                        error_text: String::new(),
                    },
                ],
            )
            .unwrap();
        let wid = created.workflow.id.clone();
        state1
            .db
            .update_workflow_state(
                &wid,
                WorkflowState::Running,
                "phase_2_candidates",
                "",
                None,
                None,
            )
            .unwrap();
        wid
    };

    // Restart fresh AppState on the SAME base_dir!
    let state = setup_state(dir.path());
    let app = build_router(state.clone());
    let (secret, conv_id) = open_session_and_scope(&app, TAB_A, &src_dir, "ru").await;

    // Reconcile detects crash -> phase1_check stays DONE, phase2_candidates moves to STOPPED
    let (st_rec, rec_val, _) = post_json_tab(
        &app,
        "/ai/workflows/reconcile",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": crash_wf_id
        })),
    )
    .await;
    assert_eq!(st_rec, StatusCode::OK, "reconcile failed: {rec_val}");
    assert_eq!(rec_val["interrupted_after_crash"], true);
    assert_eq!(rec_val["verified_done_steps"], json!(["phase1_check"]));
    assert!(rec_val["unfinished_steps"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s == "phase2_read"));

    // Resume continues ONLY unfinished steps; phase1_check MUST keep its pre-crash sentinel untouched!
    let (st_res, res_val, _) = post_json_tab(
        &app,
        "/ai/workflows/resume",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": crash_wf_id,
            "repreview_confirmed": true
        })),
    )
    .await;
    assert_eq!(st_res, StatusCode::ACCEPTED, "resume failed: {res_val}");
    let after_res = wait_workflow_state(&app, TAB_A, &secret, &conv_id, &crash_wf_id, |s| {
        matches!(s, "done" | "partial" | "failed")
    })
    .await;
    assert_eq!(
        after_res["workflow"]["state"], "done",
        "resumed workflow: {after_res}"
    );
    let p1_after = after_res["workflow"]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["step_key"] == "phase1_check")
        .unwrap();
    assert_eq!(
        p1_after["result"]["sentinel_pre_crash"], true,
        "phase1_check was duplicated instead of skipped on resume!"
    );

    // -----------------------------------------------------------------------
    // Part B: Single-page X03 conflict keeps `partial` (X11) even after successful report export
    // -----------------------------------------------------------------------
    let (st_p, prev, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "redraw_proposals_only"
        })),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK);
    let (st_c, conf, _) = post_json_tab(
        &app,
        "/ai/workflows/confirm",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "proposal_id": prev["proposal_id"],
            "expected_plan_hash": prev["plan_hash"]
        })),
    )
    .await;
    assert_eq!(st_c, StatusCode::ACCEPTED);
    let x11_wf_id = conf["workflow"]["id"].as_str().unwrap().to_owned();
    let _ = wait_workflow_state(&app, TAB_A, &secret, &conv_id, &x11_wf_id, |s| {
        s == "waiting_choice"
    })
    .await;

    // Externally mutate ONLY 02.png on disk while paused (X03!)
    let mut mutated = RgbImage::from_pixel(320, 420, Rgb([120, 200, 120]));
    mutated.put_pixel(10, 10, Rgb([5, 5, 5]));
    mutated.save(src_dir.join("02.png")).unwrap();

    // Proceed through Phases 5-6 -> 02.png conflict detected, report exported, state MUST remain `partial` (X11)!
    let (st_dec, _, _) = post_json_tab(
        &app,
        "/ai/workflows/decide",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": x11_wf_id,
            "accept_ids": [],
            "reject_ids": [],
            "proceed": true
        })),
    )
    .await;
    assert_eq!(st_dec, StatusCode::OK);
    let x11_done = wait_workflow_state(&app, TAB_A, &secret, &conv_id, &x11_wf_id, |s| {
        matches!(s, "done" | "partial" | "failed")
    })
    .await;
    assert_eq!(
        x11_done["workflow"]["state"], "partial",
        "X11 violation: report export must NEVER turn partial conflict into done: {x11_done}"
    );
    assert_eq!(x11_done["workflow"]["state_label"], "частично");
    assert!(x11_done["workflow"]["report"]["conflicted_pages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["page"] == "02.png"));
    let rep_x11 = out_dir
        .join(".miko")
        .join("workflow_reports")
        .join(format!("wf_{x11_wf_id}.json"));
    assert!(rep_x11.is_file());

    // -----------------------------------------------------------------------
    // Part C: Drift detection on reconcile & repreview_confirmed guard on resume
    // -----------------------------------------------------------------------
    let mut mutated1 = RgbImage::from_pixel(320, 420, Rgb([210, 210, 250]));
    mutated1.put_pixel(5, 5, Rgb([1, 2, 3]));
    mutated1.save(src_dir.join("01.png")).unwrap();

    let (st_dr, dr_val, _) = post_json_tab(
        &app,
        "/ai/workflows/reconcile",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": x11_wf_id
        })),
    )
    .await;
    assert_eq!(st_dr, StatusCode::OK);
    assert_eq!(dr_val["requires_new_preview"], true);
    assert!(!dr_val["drifted_steps"].as_array().unwrap().is_empty());

    // Resume WITHOUT repreview_confirmed -> 409 Conflict
    let (st_r_rej, _, _) = post_json_tab(
        &app,
        "/ai/workflows/resume",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": x11_wf_id,
            "repreview_confirmed": false
        })),
    )
    .await;
    assert_eq!(st_r_rej, StatusCode::CONFLICT);

    // -----------------------------------------------------------------------
    // Part D: `--no-ai-workflows` rollback disables start/confirm/resume/decide (503)
    //         while preserving presets, list, status, reconcile, and finished pages!
    // -----------------------------------------------------------------------
    state.disable_workflows();
    let (st_cap, cap_val, _) =
        post_json_tab(&app, "/ai/capabilities", TAB_A, Some(&secret), None).await;
    assert_eq!(st_cap, StatusCode::OK);
    assert_eq!(cap_val["features"]["workflows"], false);

    let (st_pv_off, _, _) = post_json_tab(
        &app,
        "/ai/workflows/preview",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "entry_point": "button",
            "preset": "check_ready_chapter"
        })),
    )
    .await;
    assert_eq!(st_pv_off, StatusCode::SERVICE_UNAVAILABLE);

    let (st_rs_off, _, _) = post_json_tab(
        &app,
        "/ai/workflows/resume",
        TAB_A,
        Some(&secret),
        Some(json!({
            "conversation_id": conv_id,
            "workflow_id": x11_wf_id,
            "repreview_confirmed": true
        })),
    )
    .await;
    assert_eq!(st_rs_off, StatusCode::SERVICE_UNAVAILABLE);

    // Read-only list, status, presets & reconcile STILL work under --no-ai-workflows!
    let (st_pr_on, pr_on, _) = post_json_tab(
        &app,
        "/ai/workflows/presets",
        TAB_A,
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_pr_on, StatusCode::OK);
    assert_eq!(pr_on["workflows_enabled"], false);
    assert!(pr_on["rollback_note"].is_string());

    let (st_ls_on, _, _) = post_json_tab(
        &app,
        "/ai/workflows/list",
        TAB_A,
        Some(&secret),
        Some(json!({ "conversation_id": conv_id })),
    )
    .await;
    assert_eq!(st_ls_on, StatusCode::OK);

    let (st_st_on, _, _) = post_json_tab(
        &app,
        "/ai/workflows/status",
        TAB_A,
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "workflow_id": x11_wf_id })),
    )
    .await;
    assert_eq!(st_st_on, StatusCode::OK);

    let (st_rc_on, _, _) = post_json_tab(
        &app,
        "/ai/workflows/reconcile",
        TAB_A,
        Some(&secret),
        Some(json!({ "conversation_id": conv_id, "workflow_id": x11_wf_id })),
    )
    .await;
    assert_eq!(st_rc_on, StatusCode::OK);
}
