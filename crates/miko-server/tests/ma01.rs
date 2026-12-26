use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use miko_server::{build_router, AppState};
use serde_json::Value;
use std::{fs, sync::Arc};
use tower::ServiceExt;
struct Sandbox(std::path::PathBuf);
impl Sandbox {
    fn new() -> Self {
        let mut id = [0; 16];
        getrandom::fill(&mut id).unwrap();
        let root = std::env::temp_dir().join(format!("miko-ma01-{}", hex::encode(id)));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
const ORIGIN: &str = "http://127.0.0.1:8178";
const A: &str = "11111111111111111111111111111111";
const B: &str = "22222222222222222222222222222222";
const SECRET: &str = "x-miko-session";
fn call(method: &str, tab: &str, secret: Option<&str>) -> Request<Body> {
    let mut b = Request::post(format!("/ai/{method}"))
        .header("host", "127.0.0.1:8178")
        .header("origin", ORIGIN)
        .header("referer", format!("{ORIGIN}/ui"))
        .header("sec-fetch-site", "same-origin")
        .header("x-miko-tab", tab);
    if let Some(v) = secret {
        b = b.header(SECRET, v);
    }
    b.body(Body::empty()).unwrap()
}
async fn send(s: &Arc<AppState>, req: Request<Body>, code: u16) -> (String, Value) {
    let resp = build_router(s.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::from_u16(code).unwrap());
    let token = resp
        .headers()
        .get(SECRET)
        .map(|v| v.to_str().unwrap().to_string())
        .unwrap_or_default();
    if code < 400 {
        assert_eq!(resp.headers()["cache-control"], "no-store");
    }
    let bytes = to_bytes(resp.into_body(), 32768).await.unwrap();
    assert!(!String::from_utf8_lossy(&bytes).contains("PRIVATE_SENTINEL"));
    if !token.is_empty() {
        assert!(!String::from_utf8_lossy(&bytes).contains(&token));
    }
    (token, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn tab_scope_rotation_and_no_implicit_fallback() {
    let dir = Sandbox::new();
    let s = AppState::init_in_memory(dir.path().into()).unwrap();
    for name in ["host", "origin", "referer", "sec-fetch-site", "x-miko-tab"] {
        let mut req = call("session", A, None);
        req.headers_mut().remove(name);
        send(&s, req, 403).await;
    }
    for (name, value) in [
        ("origin", "http://127.0.0.1:8123"),
        ("referer", "http://127.0.0.1:8178/settings"),
        ("origin", "chrome-extension://abc"),
        ("host", "example.org"),
    ] {
        let mut req = call("session", A, None);
        req.headers_mut().insert(name, value.parse().unwrap());
        send(&s, req, 403).await;
    }
    send(&s, call("session?scope=PRIVATE_SENTINEL", A, None), 403).await;
    let mut malformed = call("session", A, None);
    *malformed.body_mut() = Body::from("PRIVATE_SENTINEL");
    send(&s, malformed, 400).await;
    let (a, _) = send(&s, call("session", A, None), 204).await;
    let (b, _) = send(&s, call("session", B, None), 204).await;
    assert!(a.len() == 64 && a != b);
    send(&s, call("capabilities", B, Some(&a)), 401).await;
    send(&s, call("session", A, Some(&b)), 401).await;
    send(&s, call("capabilities", A, None), 401).await;
    let (new, _) = send(&s, call("session", A, Some(&a)), 204).await;
    send(&s, call("capabilities", A, Some(&a)), 401).await;
    let (_, info) = send(&s, call("capabilities", A, Some(&new)), 200).await;
    assert_eq!(info["reason"], "select_gguf");
    assert_eq!(info["scope"], "none");
    assert_eq!(info["features"]["chat"], false);
    send(&s, call("capabilities", B, Some(&b)), 200).await;
    s.config.write().unwrap().selected_model = "llamacpp::../PRIVATE_SENTINEL.gguf".into();
    send(&s, call("capabilities", A, Some(&new)), 409).await;
    let (token, _) = send(&s, call("session", A, Some(&new)), 204).await;
    assert_eq!(
        send(&s, call("capabilities", A, Some(&token)), 200).await.1["reason"],
        "missing_model"
    );
    let other = AppState::init_in_memory(dir.path().into()).unwrap();
    send(&other, call("capabilities", A, Some(&token)), 401).await;
}

#[tokio::test]
async fn capabilities_pin_catalog_profile_without_starting_engine() {
    let dir = Sandbox::new();
    let s = AppState::init_in_memory(dir.path().into()).unwrap();
    let models = dir.path().join("models/gguf");
    let tools = dir.path().join("tools/llama_cpp");
    fs::create_dir_all(&models).unwrap();
    fs::create_dir_all(&tools).unwrap();
    fs::write(
        tools.join(if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        }),
        b"not executable",
    )
    .unwrap();
    fs::File::create(models.join("model.gguf"))
        .unwrap()
        .set_len(51 * 1024 * 1024)
        .unwrap();
    {
        let mut c = s.config.write().unwrap();
        c.selected_model = "llamacpp::model.gguf".into();
        c.local_num_ctx = 4096;
    }
    let (a, _) = send(&s, call("session", A, None), 204).await;
    let (_, data) = send(&s, call("capabilities", A, Some(&a)), 200).await;
    assert_eq!(data["profile"]["model"], "model.gguf");
    assert_eq!(data["profile"]["context"], 4096);
    assert_eq!(data["profile"]["policy"], "local_only");
    assert_eq!(data["loaded"], false);
    s.config.write().unwrap().local_num_ctx = 8192;
    send(&s, call("capabilities", A, Some(&a)), 409).await;
    assert!(s.translator.llamacpp().device_status().owner.is_none());
}

use miko_core::{
    storage::operations::{Outcome, Resource},
    StudioDb,
};
use rusqlite::Connection;

fn old_db(d: &Sandbox) -> (std::path::PathBuf, Connection) {
    let folder = d.path().join(".miko");
    fs::create_dir(&folder).unwrap();
    let file = folder.join("miko_studio.db");
    drop(StudioDb::open(&file).unwrap());
    let c = Connection::open(&file).unwrap();
    c.execute_batch("PRAGMA wal_autocheckpoint=0; DROP TABLE IF EXISTS ai_step; DROP TABLE IF EXISTS ai_workflow; DROP TABLE IF EXISTS ai_fact_source; DROP TABLE IF EXISTS ai_fact; DROP TABLE IF EXISTS ai_series_chapter; DROP TABLE IF EXISTS ai_series; DROP TABLE ai_device; DROP TABLE ai_operation; PRAGMA user_version=0;
        PRAGMA wal_checkpoint(TRUNCATE);
        INSERT INTO glossary_entries VALUES('global','ONE','один','');
        INSERT INTO folder_recovery VALUES(1,'run','{}',2,3);").unwrap();
    (file, c)
}

#[test]
fn wal_migration_recovery_and_persistent_interruption() {
    let d = Sandbox::new();
    let (file, c) = old_db(&d);
    let manifest = d.path().join(".translation_state.json");
    fs::write(&manifest, br#"{"pages":{}}"#).unwrap();
    fs::copy(&manifest, d.path().join(".translation_state.json.bak")).unwrap();
    let db = StudioDb::open(&file).unwrap();
    assert_eq!(db.load_glossary("global").unwrap()[0].dst, "один");
    assert_eq!(db.folder_recovery().unwrap().unwrap()["done"], 2);
    let backup = fs::read_dir(file.parent().unwrap())
        .unwrap()
        .flatten()
        .find(|f| f.file_name().to_string_lossy().starts_with("pre-ai-v0"))
        .unwrap()
        .path();
    assert!(backup.join("inventory.json").exists());
    assert_eq!(
        fs::read(&manifest).unwrap(),
        fs::read(backup.join(".translation_state.json.bak")).unwrap()
    );
    let restored = Sandbox::new();
    fs::create_dir(restored.path().join(".miko")).unwrap();
    let dest = restored.path().join(".miko/miko_studio.db");
    fs::copy(backup.join("miko_studio.db"), &dest).unwrap();
    for name in [".translation_state.json", ".translation_state.json.bak"] {
        fs::copy(backup.join(name), restored.path().join(name)).unwrap();
    }
    let copy = StudioDb::open(&dest).unwrap();
    assert_eq!(copy.load_glossary("global").unwrap()[0].dst, "один");
    assert_eq!(
        copy.folder_recovery().unwrap(),
        db.folder_recovery().unwrap()
    );
    let id = db.operations.begin(Resource::Ollama, 0).unwrap();
    drop(db);
    drop(c);
    let db = StudioDb::open(&file).unwrap();
    assert_eq!(db.operations.current().unwrap().unwrap().id, id);
    assert!(db.operations.begin(Resource::Onnx, 0).is_err());
    db.operations.finish(&id, Outcome::Unknown).unwrap();
    drop(db);
    let db = StudioDb::open(&file).unwrap();
    assert_eq!(db.operations.current().unwrap().unwrap().state, "unknown");
    db.operations.finish(&id, Outcome::Stopped).unwrap();
    assert!(db.operations.current().unwrap().is_none());
}

#[test]
fn future_schema_only_in_wal_untouched_even_in_cli() {
    let d = Sandbox::new();
    let (file, c) = old_db(&d);
    c.execute_batch("PRAGMA user_version=42; CREATE TABLE future(data);INSERT INTO future VALUES('PRIVATE_SENTINEL');").unwrap();
    let wal = file.with_file_name("miko_studio.db-wal");
    let before = (fs::read(&file).unwrap(), fs::read(&wal).unwrap());
    assert_eq!(&before.0[60..64], &[0; 4]);
    assert!(AppState::init(d.path().into()).is_err());
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_miko-studio-rs"))
        .arg("--base-dir")
        .arg(d.path())
        .arg("--self-check")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("PRIVATE_SENTINEL"));
    assert!(!d.path().join("config.json").exists());
    assert_eq!(fs::read(file).unwrap(), before.0);
    assert_eq!(fs::read(wal).unwrap(), before.1);
    assert_eq!(
        c.query_row("SELECT count(*) FROM future", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        1
    );
}

#[test]
fn orphaned_wal_prevents_empty_replacement() {
    let d = Sandbox::new();
    let file = d.path().join("miko_studio.db");
    let wal = d.path().join("miko_studio.db-wal");
    fs::write(&wal, b"PRIVATE_SENTINEL").unwrap();
    assert!(StudioDb::open(&file).is_err());
    assert!(!file.exists());
    assert_eq!(fs::read(&wal).unwrap(), b"PRIVATE_SENTINEL");
}

#[test]
fn backup_failure_corrupt_database_and_write_failure_are_closed() {
    let d = Sandbox::new();
    let (file, c) = old_db(&d);
    fs::write(d.path().join(".translation_state.json"), b"{").unwrap();
    assert!(StudioDb::open(&file).is_err());
    assert_eq!(
        c.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        0
    );
    assert_eq!(
        c.query_row("SELECT count(*) FROM glossary_entries", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        1
    );
    fs::write(d.path().join(".translation_state.json"), b"{}").unwrap();
    let db = StudioDb::open(&file).unwrap();
    c.execute_batch("CREATE TRIGGER disk_full BEFORE INSERT ON ai_device BEGIN SELECT RAISE(ABORT,'no space');END;").unwrap();
    assert!(db.operations.begin(Resource::Gguf, 1).is_err());
    assert!(db.operations.latest().unwrap().is_none());
    drop(c);
    drop(db);
    let other = Sandbox::new();
    let path = other.path().join("bad.db");
    fs::write(&path, [0x88; 1024]).unwrap();
    assert!(StudioDb::open(&path).is_err());
    assert_eq!(fs::read(path).unwrap(), vec![0x88; 1024]);
}

#[tokio::test]
async fn restart_blocks_warmup_sync_onnx_and_stale_review() {
    let d = Sandbox::new();
    let file = d.path().join(".miko/miko_studio.db");
    let db = StudioDb::open(&file).unwrap();
    let id = db
        .operations
        .begin(Resource::Gguf, std::process::id())
        .unwrap();
    drop(db);
    let state = AppState::init(d.path().into()).unwrap();
    let (a, _) = send(&state, call("session", A, None), 204).await;
    let (b, _) = send(&state, call("session", B, None), 204).await;
    let caps = send(&state, call("capabilities", A, Some(&a)), 200).await.1;
    assert_eq!(caps["device"]["state"], "unknown");
    assert_eq!(caps["device"]["review"], id);
    let request = |tab: &str, token: &str| {
        let mut r = call("reconcile", tab, Some(token));
        r.headers_mut().insert("x-miko-review", id.parse().unwrap());
        r
    };
    send(&state, request(B, &a), 401).await;
    send(&state, request(B, &b), 409).await;
    let (new, _) = send(&state, call("session", A, Some(&a)), 204).await;
    send(&state, request(A, &new), 409).await;
    send(&state, call("capabilities", A, Some(&new)), 200).await;
    // The process is still running. Even the correct review cannot release it.
    send(&state, request(A, &new), 409).await;
    let runtime = state.translator.llamacpp().clone();
    assert!(runtime.ensure_running("absent", 4096, 0).await.is_err());
    let rejected =
        tokio::task::spawn_blocking(move || runtime.acquire_device_blocking("ONNX").check_ready())
            .await
            .unwrap();
    assert!(rejected.is_err());
    assert_eq!(state.db.operations.current().unwrap().unwrap().id, id);
    for (route, body) in [
        ("/pull_model", r#"{"model":"ollama::ma01-synthetic"}"#),
        ("/delete_model", r#"{"model_id":"ollama::ma01-synthetic"}"#),
        ("/hf/import_ollama", r#"{"rel_path":"ma01-synthetic.gguf"}"#),
    ] {
        let req = Request::post(route)
            .header("host", "127.0.0.1:8178")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/ui"))
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        send(&state, req, 409).await;
    }
    for args in [
        ["--verify-onnx-cuda", ""],
        ["--ocr", "missing.png"],
        ["--clean", "missing.png"],
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_miko-studio-rs"))
            .arg("--base-dir")
            .arg(d.path())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("сверки") || err.contains("Conflict"), "{err}");
    }
    assert_eq!(state.db.operations.current().unwrap().unwrap().id, id);
    assert!(!d.path().join(".miko/onnx-verification.json").exists());
}

#[test]
fn broken_receipt_keeps_the_slot_and_malformed_link_prevents_reopen() {
    let d = Sandbox::new();
    let path = d.path().join("miko_studio.db");
    let db = StudioDb::open(&path).unwrap();
    let id = db
        .operations
        .begin(Resource::Onnx, std::process::id())
        .unwrap();
    let conn = Connection::open(&path).unwrap();
    conn.execute_batch(
        "CREATE TRIGGER full BEFORE DELETE ON ai_device BEGIN SELECT RAISE(ABORT,'busy'); END;",
    )
    .unwrap();
    assert!(db.operations.finish(&id, Outcome::Done).is_err());
    assert_eq!(db.operations.current().unwrap().unwrap().state, "running");
    conn.execute_batch("DROP TRIGGER full; DELETE FROM ai_device;")
        .unwrap();
    drop(db);
    assert!(StudioDb::open(&path).is_err());
}
