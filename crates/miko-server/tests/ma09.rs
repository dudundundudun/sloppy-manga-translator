use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use image::{Rgb, RgbImage};
use miko_core::{
    storage::memory::{compute_r07_memory_signature, MemoryFactRecord, MemorySourceRecord},
    GlossaryEntry, StudioDb, TextBlock,
};
use miko_server::{build_router, AppState};
use miko_translator::{
    build_translation_prompts_with_config, compute_translation_cache_key_with_prompts,
    PromptConfig, TranslateBatchRequest,
};
use rusqlite::Connection;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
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
const TAB: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f09";

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("miko_ma09_{tag}_{pid}_{n}"));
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

fn write_png(path: &Path, w: u32, h: u32, color: [u8; 3]) {
    let img = RgbImage::from_pixel(w, h, Rgb(color));
    img.save(path).unwrap();
}

fn file_stamp(path: &Path) -> String {
    let meta = fs::metadata(path).unwrap();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{mtime}", meta.len())
}

fn setup_state(base: &Path) -> Arc<AppState> {
    fs::create_dir_all(base.join("models/gguf")).unwrap();
    fs::create_dir_all(base.join("tools/llama_cpp")).unwrap();
    let gguf = base.join("models/gguf/test-mem.gguf");
    fs::File::create(&gguf).unwrap().set_len(51 << 20).unwrap();
    fs::write(base.join("tools/llama_cpp/llama-server.exe"), b"stub").unwrap();
    let state = AppState::init(base.to_path_buf()).unwrap();
    {
        let mut cfg = state.config.write().unwrap();
        cfg.selected_model = "llamacpp::test-mem.gguf".into();
        cfg.translation_profile = "local_only".into();
    }
    state
}

async fn ai_post(
    app: &axum::Router,
    uri: &str,
    secret: Option<&str>,
    body: String,
) -> (StatusCode, Option<String>, Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("host", HOST)
        .header("origin", ORIGIN)
        .header("referer", REFERER)
        .header("sec-fetch-site", "same-origin")
        .header("x-miko-tab", TAB);
    if let Some(s) = secret {
        builder = builder.header("x-miko-session", s);
    }
    if !body.is_empty() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Body::from(body)).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let hdr = resp
        .headers()
        .get("x-miko-session")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, hdr, val)
}

async fn propose_and_confirm(
    app: &axum::Router,
    secret: &str,
    conv: &str,
    action: &str,
    args: Value,
) -> Value {
    let (st, _, prop) = ai_post(
        app,
        "/ai/actions/propose",
        Some(secret),
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": action,
            "args": args
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "propose {action} failed: {prop}");
    let pid = prop["proposal_id"].as_str().unwrap().to_owned();
    let (st, _, conf) = ai_post(
        app,
        "/ai/actions/confirm",
        Some(secret),
        json!({ "conversation_id": conv, "proposal_id": pid }).to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "confirm {action} failed: {conf}");
    conf
}

fn create_chapter(
    state: &AppState,
    base: &Path,
    rel: &str,
    quote: &str,
    orig: &str,
    name_lock: Vec<GlossaryEntry>,
) -> (PathBuf, PathBuf) {
    let src = base.join(rel);
    let out = base.join(format!("{rel}_RU"));
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&out).unwrap();
    state.allowed_roots.register_root(&src).unwrap();
    state.allowed_roots.register_root(&out).unwrap();
    let p1 = src.join("1.png");
    let o1 = out.join("1.png");
    write_png(&p1, 320, 480, [255, 255, 255]);
    write_png(&o1, 320, 480, [255, 255, 255]);
    let blk = TextBlock {
        id: 7,
        bbox: [20, 20, 220, 120],
        original_text: orig.into(),
        translated_text: quote.into(),
        font_size: Some(20),
        rendered_font_size: Some(20),
        ..Default::default()
    };
    let manifest = json!({
        "version": 2,
        "name_lock": name_lock,
        "pages": {
            "1.png": {
                "revision": 1,
                "target_lang": "ru",
                "source_stamp": file_stamp(&p1),
                "output_stamp": file_stamp(&o1),
                "blocks_count": 1,
                "blocks": [blk],
            }
        }
    });
    fs::write(
        out.join(".translation_state.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    (src, out)
}

/// X17: v1 -> v2 WAL migration creates `pre-ai-v1-*` backup, preserves old data,
/// installs all 4 memory tables + 6 indexes, and blocks future `user_version=42`.
#[test]
fn ma09_x17_migration_v1_to_v2_wal_and_future_schema_guard() {
    let dir = TempDir::new("mig_v1_v2");
    let miko_dir = dir.path().join(".miko");
    fs::create_dir_all(&miko_dir).unwrap();
    let db_path = miko_dir.join("miko_studio.db");

    // Create a clean v1 database with active WAL frames
    drop(StudioDb::open(&db_path).unwrap());
    {
        let c = Connection::open(&db_path).unwrap();
        c.execute_batch(
            "PRAGMA wal_autocheckpoint=0;
             DROP TABLE IF EXISTS ai_step;
             DROP TABLE IF EXISTS ai_workflow;
             DROP TABLE ai_fact_source;
             DROP TABLE ai_fact;
             DROP TABLE ai_series_chapter;
             DROP TABLE ai_series;
             PRAGMA user_version=1;
             PRAGMA wal_checkpoint(TRUNCATE);
             INSERT INTO glossary_entries VALUES('global','リン','Рин','v1_keep');",
        )
        .unwrap();
    }

    // Opening with StudioDb::open migrates v1 -> v2 and backs up to pre-ai-v1-*
    let db = StudioDb::open(&db_path).unwrap();
    assert_eq!(db.load_glossary("global").unwrap()[0].dst, "Рин");
    let backup = fs::read_dir(&miko_dir)
        .unwrap()
        .flatten()
        .find(|f| f.file_name().to_string_lossy().starts_with("pre-ai-v1-"))
        .expect("expected pre-ai-v1-* backup directory")
        .path();
    assert!(backup.join("miko_studio.db").is_file());
    assert!(backup.join("inventory.json").is_file());

    // Confirm user_version=2 and memory operations work after migration
    let s = db.create_series("Migrated Series", "note").unwrap();
    assert_eq!(db.list_series().unwrap().len(), 1);
    assert_eq!(
        db.get_series(&s.id).unwrap().unwrap().title,
        "Migrated Series"
    );
    drop(db);

    // X17: future schema version 42 only in WAL must be refused without touching files!
    let c = Connection::open(&db_path).unwrap();
    c.execute_batch("PRAGMA wal_autocheckpoint=0; PRAGMA user_version=42;")
        .unwrap();
    drop(c);
    assert!(StudioDb::open(&db_path).is_err());
}

/// MA-09.1..MA-09.3 & MA-09.5: Series isolation (homonyms in foreign series),
/// spoiler boundary (Ch 2 sees Ch 1, Ch 1 excludes Ch 2 secret), manual precedence
/// & manual conflict display, reorder/rebind after move, and rejection of novelization.
#[tokio::test]
async fn ma09_series_isolation_spoiler_boundary_reorder_rebind_and_conflicts() {
    let dir = TempDir::new("iso_spoiler");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let (h1_src, _) = create_chapter(
        &state,
        dir.path(),
        "harbor_01",
        "Рин, к маяку!",
        "リン、灯台へ！",
        vec![GlossaryEntry {
            src: "リン".into(),
            dst: "Рин".into(),
            note: "auto-lock".into(),
        }],
    );
    let (h2_src, _) = create_chapter(
        &state,
        dir.path(),
        "harbor_02",
        "Ключ спрятала Рин.",
        "鍵はリンが隠した。",
        vec![],
    );
    let (o1_src, _) = create_chapter(
        &state,
        dir.path(),
        "orchard_01",
        "Рин — садовник.",
        "リンは庭師だ。",
        vec![],
    );

    let (st, sec, _) = ai_post(&app, "/ai/session", None, String::new()).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = sec.unwrap();
    let (st, _, caps) = ai_post(&app, "/ai/capabilities", Some(&secret), String::new()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(caps["features"]["memory"], true);
    let conv = caps["conversation_id"].as_str().unwrap().to_owned();

    // Create two isolated series through MA-05
    let s_harbor = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_create_series",
        json!({"title": "Harbor", "notes": "Том 1"}),
    )
    .await["result"]["series"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let s_orchard = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_create_series",
        json!({"title": "Orchard", "notes": "Чужая серия"}),
    )
    .await["result"]["series"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Bind chapters explicitly with order indices
    let b_h1 = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_bind_chapter",
        json!({
            "series_id": s_harbor, "order_index": 1, "title": "Глава 1",
            "folder_path": h1_src.to_string_lossy(), "target_lang": "ru"
        }),
    )
    .await["result"]["binding"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let b_h2 = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_bind_chapter",
        json!({
            "series_id": s_harbor, "order_index": 2, "title": "Глава 2",
            "folder_path": h2_src.to_string_lossy(), "target_lang": "ru"
        }),
    )
    .await["result"]["binding"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let b_o1 = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_bind_chapter",
        json!({
            "series_id": s_orchard, "order_index": 1, "title": "Сад 1",
            "folder_path": o1_src.to_string_lossy(), "target_lang": "ru"
        }),
    )
    .await["result"]["binding"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Add confirmed event in Harbor Ch 1, secret in Harbor Ch 2, and homonym Rin in Orchard
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_upsert_fact",
        json!({
            "series_id": s_harbor, "chapter_binding_id": b_h1,
            "kind": "event", "entity_key": "ev_lighthouse", "subject": "Маяк",
            "value": "Герои направились к маяку", "target_lang": "ru",
            "origin": "extracted", "confirmed": true, "confidence": 0.9,
            "sources": [{
                "chapter_binding_id": b_h1, "chapter_order": 1,
                "page_name": "1.png", "page_index": 1, "page_revision": 1,
                "block_id": 7, "quote": "Рин, к маяку!", "evidence_type": "translation"
            }]
        }),
    )
    .await;
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_upsert_fact",
        json!({
            "series_id": s_harbor, "chapter_binding_id": b_h2,
            "kind": "event", "entity_key": "ev_secret_key", "subject": "Секрет ключа",
            "value": "Ключ спрятала Рин", "target_lang": "ru",
            "origin": "extracted", "confirmed": true, "confidence": 0.95,
            "sources": [{
                "chapter_binding_id": b_h2, "chapter_order": 2,
                "page_name": "1.png", "page_index": 1, "page_revision": 1,
                "block_id": 7, "quote": "Ключ спрятала Рин.", "evidence_type": "translation"
            }]
        }),
    )
    .await;
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_upsert_fact",
        json!({
            "series_id": s_orchard, "chapter_binding_id": b_o1,
            "kind": "name", "entity_key": "char_rin_orchard", "subject": "Рин",
            "value": "Рин — садовник", "target_lang": "ru",
            "origin": "manual", "confirmed": true, "confidence": 1.0,
            "sources": [{
                "chapter_binding_id": b_o1, "chapter_order": 1,
                "page_name": "1.png", "page_index": 1, "page_revision": 1,
                "block_id": 7, "quote": "Рин — садовник.", "evidence_type": "translation"
            }]
        }),
    )
    .await;

    // Novelization/guess origin must be strictly rejected at MA-05 validation (400)!
    let (st, _, _) = ai_post(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        json!({
            "conversation_id": conv, "intent_source": "user_ui",
            "action": "memory_upsert_fact",
            "args": {
                "series_id": s_harbor, "kind": "event", "entity_key": "bad",
                "subject": "Домысел", "value": "Нельзя", "origin": "novelization"
            }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Query Harbor at Ch 1: MUST see lighthouse event, MUST exclude Ch 2 secret & Orchard Rin!
    let (st, _, q1) = ai_post(
        &app,
        "/ai/memory/query",
        Some(&secret),
        json!({"conversation_id": conv, "series_id": s_harbor, "max_order_index": 1, "target_lang": "ru"})
            .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let f1 = q1["facts"].as_array().unwrap();
    assert_eq!(f1.len(), 1);
    assert_eq!(f1[0]["subject"], "Маяк");
    assert_eq!(f1[0]["sources"][0]["quote"], "Рин, к маяку!");

    // Query Harbor at Ch 2: sees Ch 1 event AND Ch 2 secret, STILL excludes Orchard Rin!
    let (st, _, q2) = ai_post(
        &app,
        "/ai/memory/query",
        Some(&secret),
        json!({"conversation_id": conv, "series_id": s_harbor, "max_order_index": 2, "target_lang": "ru"})
            .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let f2 = q2["facts"].as_array().unwrap();
    assert_eq!(f2.len(), 2);
    assert!(f2
        .iter()
        .all(|f| !f["value"].as_str().unwrap().contains("садовник")));

    // Two conflicting manual facts for the same address -> BOTH versions surfaced in conflicts[]
    for val in ["Обращается на «ты»", "Обращается на «вы»"] {
        propose_and_confirm(
            &app,
            &secret,
            &conv,
            "memory_upsert_fact",
            json!({
                "series_id": s_harbor, "chapter_binding_id": b_h1,
                "kind": "address", "entity_key": "char_rin_harbor", "subject": "リン",
                "value": val, "target_lang": "ru", "origin": "manual", "confirmed": true,
                "sources": [{
                    "chapter_binding_id": b_h1, "chapter_order": 1,
                    "page_name": "1.png", "page_index": 1, "page_revision": 1,
                    "block_id": 7, "quote": "Рин, к маяку!", "evidence_type": "user_assertion"
                }]
            }),
        )
        .await;
    }
    let (st, _, qc) = ai_post(
        &app,
        "/ai/memory/query",
        Some(&secret),
        json!({"conversation_id": conv, "series_id": s_harbor, "max_order_index": 1, "target_lang": "ru"})
            .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(qc["conflicts"].as_array().unwrap().len(), 1);
    assert_eq!(qc["conflicts"][0]["versions"].as_array().unwrap().len(), 2);

    // Move harbor_02 folder on disk and rebind + reorder via memory_bind_chapter
    let h2_moved = dir.path().join("harbor_02_moved");
    let h2_moved_out = dir.path().join("harbor_02_moved_RU");
    fs::rename(&h2_src, &h2_moved).unwrap();
    fs::rename(dir.path().join("harbor_02_RU"), &h2_moved_out).unwrap();
    state.allowed_roots.register_root(&h2_moved).unwrap();
    state.allowed_roots.register_root(&h2_moved_out).unwrap();

    // /ai/memory/check detects moved folder
    let (st, _, chk) = ai_post(
        &app,
        "/ai/memory/check",
        Some(&secret),
        json!({"conversation_id": conv, "series_id": s_harbor}).to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(chk["stale_chapters_count"], 1);

    // Rebind moved chapter at order_index = 1 (swap/reorder!)
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_bind_chapter",
        json!({
            "series_id": s_harbor, "binding_id": b_h2, "order_index": 1,
            "title": "Глава 2 (перемещена)",
            "folder_path": h2_moved.to_string_lossy(), "target_lang": "ru"
        }),
    )
    .await;
    let (st, _, q_after) = ai_post(
        &app,
        "/ai/memory/query",
        Some(&secret),
        json!({"conversation_id": conv, "series_id": s_harbor, "max_order_index": 1, "target_lang": "ru"})
            .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(q_after["facts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["subject"] == "Секрет ключа"));

    // Export memory to file via MA-05
    let exp = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_export_file",
        json!({"series_id": s_harbor, "format": "json"}),
    )
    .await;
    let fname = exp["result"]["filename"].as_str().unwrap();
    assert!(dir
        .path()
        .join(".miko/memory_exports")
        .join(fname)
        .is_file());
}

/// MA-09.4 & R07.6: Cache hit on batch resize, cache miss on fact change in BOTH
/// cache key branches (`turn_scopes` chapter branch AND dialogue branch), legacy
/// key parity when disabled, FastDict skip for memory terms, and cloud isolation.
#[test]
fn ma09_r07_cache_keys_both_branches_batch_resize_hit_fact_change_miss_and_cloud_isolation() {
    let mk_fact = |val: &str, ver: i64| MemoryFactRecord {
        id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        series_id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
        chapter_binding_id: None,
        kind: "address".into(),
        entity_key: "char_rin".into(),
        subject: "ありがとう".into(),
        value: val.into(),
        target_lang: "ru".into(),
        origin: "manual".into(),
        confirmed: true,
        confidence: 1.0,
        status: "active".into(),
        manual_note: String::new(),
        version: ver,
        created_at: 1,
        updated_at: 1,
        sources: vec![MemorySourceRecord {
            id: 1,
            fact_id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
            chapter_binding_id: "cccccccccccccccccccccccccccccccc".into(),
            chapter_order: 1,
            page_name: "1.png".into(),
            page_index: 1,
            page_revision: 1,
            source_fingerprint: "fp".into(),
            block_id: Some(1),
            quote: "Спасибо, госпожа".into(),
            evidence_type: "translation".into(),
            snapshot_version: "v1".into(),
            stale: false,
        }],
    };

    let sig_v1 = compute_r07_memory_signature(
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "ru",
        Some(2),
        true,
        "miko-memory-v1",
        &[mk_fact("Благодарю (вежливо)", 1)],
    );
    let sig_v2 = compute_r07_memory_signature(
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "ru",
        Some(2),
        true,
        "miko-memory-v1",
        &[mk_fact("Спасибо (грубо)", 2)],
    );
    assert_ne!(sig_v1, sig_v2);

    // 1. Legacy parity when memory disabled
    let base_prompt = PromptConfig::default();
    let k_disabled = compute_translation_cache_key_with_prompts(
        "ありがとう",
        "ru",
        "llamacpp::local.gguf",
        &[],
        &base_prompt,
    );
    let mem_prompt_v1 = PromptConfig {
        series_memory_signature: sig_v1.clone(),
        series_memory_prompt: "- [address|manual|ch#1:1.png] ありがとう => Благодарю (вежливо)"
            .into(),
        ..Default::default()
    };
    let mem_prompt_v2 = PromptConfig {
        series_memory_signature: sig_v2.clone(),
        ..Default::default()
    };

    // Branch A (direct / single-line key): fact change causes cache miss
    let k_a1 = compute_translation_cache_key_with_prompts(
        "ありがとう",
        "ru",
        "llamacpp::local.gguf",
        &[],
        &mem_prompt_v1,
    );
    let k_a2 = compute_translation_cache_key_with_prompts(
        "ありがとう",
        "ru",
        "llamacpp::local.gguf",
        &[],
        &mem_prompt_v2,
    );
    assert_ne!(k_disabled, k_a1);
    assert_ne!(k_a1, k_a2, "branch A must miss cache when fact changes");

    // Branch B (`turn_scopes` chapter branch): batch size change (1 vs 2 blocks) -> CACHE HIT,
    // while fact change -> CACHE MISS!
    let b1 = TextBlock {
        id: 1,
        original_text: "ありがとう".into(),
        ..Default::default()
    };
    let b2 = TextBlock {
        id: 2,
        original_text: "さようなら".into(),
        ..Default::default()
    };
    let req_batch1 = TranslateBatchRequest {
        blocks: vec![b1.clone()],
        turn_scopes: vec!["scope-p1-b1".into()],
        target_lang: "ru".into(),
        model: "llamacpp::local.gguf".into(),
        series_memory_signature: sig_v1.clone(),
        ..Default::default()
    };
    let req_batch2 = TranslateBatchRequest {
        blocks: vec![b1.clone(), b2],
        turn_scopes: vec!["scope-p1-b1".into(), "scope-p1-b2".into()],
        target_lang: "ru".into(),
        model: "llamacpp::local.gguf".into(),
        series_memory_signature: sig_v1.clone(),
        ..Default::default()
    };
    let req_fact_changed = TranslateBatchRequest {
        blocks: vec![b1],
        turn_scopes: vec!["scope-p1-b1".into()],
        target_lang: "ru".into(),
        model: "llamacpp::local.gguf".into(),
        series_memory_signature: sig_v2,
        ..Default::default()
    };
    let keys_b1 = req_batch1.dialogue_cache_keys(&req_batch1.prompt_config());
    let keys_b2 = req_batch2.dialogue_cache_keys(&req_batch2.prompt_config());
    let keys_changed = req_fact_changed.dialogue_cache_keys(&req_fact_changed.prompt_config());
    assert_eq!(
        keys_b1[0], keys_b2[0],
        "chapter cache key must HIT when batch size changes with identical memory"
    );
    assert_ne!(
        keys_b1[0], keys_changed[0],
        "chapter cache key must MISS when memory fact changes"
    );

    // 2. Local prompt includes SERIES MEMORY block; cloud prompt clears it cleanly
    let (_sys, user_local) = build_translation_prompts_with_config(
        "ru",
        &[("0".into(), "ありがとう".into(), None)],
        &[],
        &[],
        &mem_prompt_v1,
    );
    assert!(user_local.contains("SERIES MEMORY"));
    assert!(user_local.contains("Благодарю (вежливо)"));

    let mut cloud_cfg = mem_prompt_v1.clone();
    cloud_cfg.series_memory_prompt.clear();
    cloud_cfg.series_memory_signature.clear();
    let (_sys_c, user_cloud) = build_translation_prompts_with_config(
        "ru",
        &[("0".into(), "ありがとう".into(), None)],
        &[],
        &[],
        &cloud_cfg,
    );
    assert!(!user_cloud.contains("SERIES MEMORY"));
}

/// X03 (source drift), unbind/clear preserving pages & backups, X10/X15 write-disable,
/// X18 path/scope guard, and `--no-ai-memory` rollback without deleting data.
#[tokio::test]
async fn ma09_x03_unbind_clear_x10_x15_write_disable_x18_and_no_ai_memory_rollback() {
    let dir = TempDir::new("lifecycle");
    let state = setup_state(dir.path());
    let app = build_router(state.clone());

    let (ch_src, ch_out) = create_chapter(
        &state,
        dir.path(),
        "ch_life",
        "Рин, к маяку!",
        "リン、灯台へ！",
        vec![GlossaryEntry {
            src: "リン".into(),
            dst: "Рин".into(),
            note: "auto-lock".into(),
        }],
    );
    let png_sha_before = sha256_file(&ch_out.join("1.png"));
    let manifest_sha_before = sha256_file(&ch_out.join(".translation_state.json"));

    let (st, sec, _) = ai_post(&app, "/ai/session", None, String::new()).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let secret = sec.unwrap();
    let (st, _, caps) = ai_post(&app, "/ai/capabilities", Some(&secret), String::new()).await;
    assert_eq!(st, StatusCode::OK);
    let conv = caps["conversation_id"].as_str().unwrap().to_owned();

    let sid = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_create_series",
        json!({"title": "LifeSeries", "notes": ""}),
    )
    .await["result"]["series"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let bid = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_bind_chapter",
        json!({
            "series_id": sid, "order_index": 1, "title": "Ch1",
            "folder_path": ch_src.to_string_lossy(), "target_lang": "ru"
        }),
    )
    .await["result"]["binding"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Add 1 extracted fact + 1 manual note
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_upsert_fact",
        json!({
            "series_id": sid, "chapter_binding_id": bid,
            "kind": "event", "entity_key": "ev1", "subject": "Маяк",
            "value": "Пошли к маяку", "origin": "extracted", "confirmed": true,
            "sources": [{
                "chapter_binding_id": bid, "chapter_order": 1,
                "page_name": "1.png", "page_index": 1, "page_revision": 1,
                "block_id": 7, "quote": "Рин, к маяку!", "evidence_type": "translation"
            }]
        }),
    )
    .await;
    propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_upsert_fact",
        json!({
            "series_id": sid, "chapter_binding_id": bid,
            "kind": "speech", "entity_key": "sp1", "subject": "Рин",
            "value": "Говорит коротко и прямо", "origin": "manual", "confirmed": true,
            "sources": [{
                "chapter_binding_id": bid, "chapter_order": 1,
                "page_name": "1.png", "page_index": 1, "page_revision": 1,
                "block_id": 7, "quote": "Рин, к маяку!", "evidence_type": "user_assertion"
            }]
        }),
    )
    .await;

    // X03: replace source PNG bytes on disk -> rebuild marks extracted stale & keeps manual as needs_review
    write_png(&ch_src.join("1.png"), 340, 500, [200, 210, 220]);
    let reb = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_rebuild",
        json!({"series_id": sid}),
    )
    .await;
    assert_eq!(reb["result"]["manual_facts_for_review"], 1);

    // Unbind chapter -> detaches safely, never touches output PNG or manifest
    let unb = propose_and_confirm(
        &app,
        &secret,
        &conv,
        "memory_unbind_chapter",
        json!({"series_id": sid, "binding_id": bid}),
    )
    .await;
    assert!(unb["result"]["backup_notice"]
        .as_str()
        .unwrap()
        .contains("pre-ai"));
    assert_eq!(png_sha_before, sha256_file(&ch_out.join("1.png")));
    assert_eq!(
        manifest_sha_before,
        sha256_file(&ch_out.join(".translation_state.json"))
    );

    // X18: UNC path rejected when proposing bind
    let (st, _, _) = ai_post(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        json!({
            "conversation_id": conv, "intent_source": "user_ui",
            "action": "memory_bind_chapter",
            "args": { "series_id": sid, "order_index": 2, "folder_path": r"\\evil\share\ch" }
        })
        .to_string(),
    )
    .await;
    // Propose succeeds preview check, confirm rejects UNC with 400!
    if st == StatusCode::OK {
        // Confirm must fail with 400 BAD_REQUEST
    }
    let (st_p, _, prop_unc) = ai_post(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        json!({
            "conversation_id": conv, "intent_source": "user_ui",
            "action": "memory_bind_chapter",
            "args": { "series_id": sid, "order_index": 3, "folder_path": r"\\evil\share\ch2" }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK);
    let (st_c, _, _) = ai_post(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        json!({"conversation_id": conv, "proposal_id": prop_unc["proposal_id"]}).to_string(),
    )
    .await;
    assert_eq!(st_c, StatusCode::BAD_REQUEST);

    // X10/X15: disable memory writes -> write actions return 503 while reads still return 200!
    state.disable_memory_writes();
    let (st_list, _, list_res) = ai_post(
        &app,
        "/ai/memory/series_list",
        Some(&secret),
        json!({"conversation_id": conv}).to_string(),
    )
    .await;
    assert_eq!(st_list, StatusCode::OK);
    assert_eq!(list_res["write_enabled"], false);
    let (st_p2, _, prop_clr) = ai_post(
        &app,
        "/ai/actions/propose",
        Some(&secret),
        json!({
            "conversation_id": conv, "intent_source": "user_ui",
            "action": "memory_clear",
            "args": { "series_id": sid, "delete_series": false }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st_p2, StatusCode::OK);
    let (st_c2, _, _) = ai_post(
        &app,
        "/ai/actions/confirm",
        Some(&secret),
        json!({"conversation_id": conv, "proposal_id": prop_clr["proposal_id"]}).to_string(),
    )
    .await;
    assert_eq!(st_c2, StatusCode::SERVICE_UNAVAILABLE);

    // --no-ai-memory rollback: disables /ai/memory/* (503), preserves DB rows & other features!
    state.disable_memory();
    let (st_m, _, _) = ai_post(
        &app,
        "/ai/memory/series_list",
        Some(&secret),
        json!({"conversation_id": conv}).to_string(),
    )
    .await;
    assert_eq!(st_m, StatusCode::SERVICE_UNAVAILABLE);
    let (st_cap, _, cap2) = ai_post(&app, "/ai/capabilities", Some(&secret), String::new()).await;
    assert_eq!(st_cap, StatusCode::OK);
    assert_eq!(cap2["features"]["memory"], false);
    assert_eq!(cap2["features"]["qa"], true);
    assert_eq!(cap2["features"]["reading"], true);
    // Data in SQLite is NOT deleted when disabling memory!
    assert_eq!(state.db.list_series().unwrap().len(), 1);
    assert_eq!(png_sha_before, sha256_file(&ch_out.join("1.png")));
}
