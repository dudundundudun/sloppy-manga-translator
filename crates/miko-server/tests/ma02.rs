//! No model invocation. The active translation holds the device throughout.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use miko_server::{build_router, AppState};
use serde_json::{json, Value};
use std::{fs, sync::Arc, time::Duration};
use tower::ServiceExt;

#[path = "ma02/reading.rs"]
mod reading;

const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const ORIGIN: &str = "http://127.0.0.1:8123";
struct Bench(Arc<AppState>);
impl Bench {
    fn new() -> Self {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).unwrap();
        let base = std::env::temp_dir().join(format!("miko-ma02-{}", hex::encode(bytes)));
        fs::create_dir(&base).unwrap();
        let tools = base.join("tools/llama_cpp");
        fs::create_dir_all(&tools).unwrap();
        fs::write(
            tools.join(if cfg!(windows) {
                "llama-server.exe"
            } else {
                "llama-server"
            }),
            b"stub",
        )
        .unwrap();
        fs::create_dir_all(base.join("models/gguf")).unwrap();
        fs::File::create(base.join("models/gguf/test.gguf"))
            .unwrap()
            .set_len(51 * 1024 * 1024)
            .unwrap();
        let state = AppState::init_in_memory(base).unwrap();
        state.config.write().unwrap().selected_model = "llamacpp::test.gguf".into();
        Self(state)
    }
    async fn send(&self, method: &str, tab: &str, secret: &str, data: Value, code: u16) -> Value {
        let mut b = Request::post(format!("/ai/{method}"))
            .header("host", "127.0.0.1:8123")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/"))
            .header("sec-fetch-site", "same-origin")
            .header("x-miko-tab", tab)
            .header("content-type", "application/json");
        if !secret.is_empty() {
            b = b.header("x-miko-session", secret)
        }
        let req = b
            .body(if data.is_null() {
                Body::empty()
            } else {
                Body::from(data.to_string())
            })
            .unwrap();
        let r = build_router(self.0.clone()).oneshot(req).await.unwrap();
        assert_eq!(r.status().as_u16(), code, "{method}");
        assert_eq!(r.headers()["cache-control"], "no-store");
        if method == "session" && code == 204 {
            return json!(r.headers()["x-miko-session"].to_str().unwrap());
        }
        let raw = tokio::time::timeout(Duration::from_secs(2), to_bytes(r.into_body(), 65536))
            .await
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&raw).unwrap();
        assert!(!text.contains("PRIVATE_"));
        if method == "chat/stream" && code == 200 {
            return serde_json::from_str(text.trim().strip_prefix("data:").unwrap()).unwrap();
        }
        serde_json::from_slice(&raw).unwrap_or_default()
    }
    async fn session(&self, tab: &str) -> (String, Value) {
        let token = self
            .send("session", tab, "", Value::Null, 204)
            .await
            .as_str()
            .unwrap()
            .to_owned();
        let details = self
            .send("capabilities", tab, &token, Value::Null, 200)
            .await;
        (token, details["conversation_id"].clone())
    }
}
impl Drop for Bench {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0.base_dir);
    }
}

#[tokio::test]
async fn replay_scope_snapshot_and_cancel_do_not_interrupt_translation() {
    let b = Bench::new();
    let mgr = b.0.translator.llamacpp();
    let _lock = mgr.acquire_device("Перевод").await;
    let (a, c) = b.session(A).await;
    let (other, d) = b.session(B).await;
    assert_ne!(c, d);
    let start = json!({"conversation_id":c,"request_id":A,"text":"PRIVATE_ONLY_A"});
    let (first, again) = tokio::join!(
        b.send("chat/start", A, &a, start.clone(), 202),
        b.send("chat/start", A, &a, start.clone(), 202)
    );
    assert_eq!(first["job_id"], again["job_id"]);
    let mut changed = start.clone();
    changed["text"] = json!("different");
    b.send("chat/start", A, &a, changed, 409).await;
    let addr = json!({"conversation_id":c,"request_id":A,"job_id":first["job_id"]});
    let mut stream = addr.clone();
    stream["seq"] = json!(0);
    let recovered = b
        .send(
            "chat/status",
            A,
            &a,
            json!({"conversation_id":c,"request_id":A}),
            200,
        )
        .await;
    assert_eq!(first, recovered);
    for path in [
        "chat/start",
        "chat/status",
        "chat/cancel",
        "chat/stream",
        "chat/reset",
    ] {
        let data = match path {
            "chat/start" => start.clone(),
            "chat/reset" => json!({"conversation_id":c}),
            "chat/stream" => stream.clone(),
            _ => addr.clone(),
        };
        b.send(path, B, &a, data.clone(), 401).await;
        b.send(path, B, &other, data, 409).await;
    }
    let mut wrong = addr.clone();
    wrong["job_id"] = json!(B);
    b.send("chat/cancel", A, &a, wrong, 404).await;
    b.send(
        "chat/cancel",
        A,
        &a,
        json!({"conversation_id":c,"request_id":A}),
        400,
    )
    .await;
    let mut future = stream.clone();
    future["seq"] = json!(999);
    b.send("chat/stream", A, &a, future, 409).await;
    tokio::task::yield_now().await;
    assert_eq!(mgr.device_status().queued.len(), 1);
    b.send("chat/cancel", A, &a, addr.clone(), 200).await;
    tokio::task::yield_now().await;
    let event = b.send("chat/stream", A, &a, stream, 200).await;
    assert_eq!(event["phase"], "cancelled");
    assert!(event["seq"].as_u64().unwrap() > 1);
    assert_eq!(
        b.send("chat/cancel", A, &a, addr.clone(), 200).await["seq"],
        event["seq"]
    );
    assert_eq!(
        b.send("chat/start", A, &a, start, 202).await["phase"],
        "cancelled"
    );
    assert!(mgr.device_status().queued.is_empty());
    assert_eq!(mgr.device_status().owner.as_deref(), Some("Перевод"));
    assert!(b.0.db.operations.latest().unwrap().is_none());
    let new = b
        .send("chat/reset", A, &a, json!({"conversation_id":c}), 200)
        .await;
    assert_ne!(new["conversation_id"], c);
    b.send("chat/status", A, &a, addr, 409).await;
}

#[tokio::test]
async fn changed_model_while_queued_and_reset_revoke_only_the_pinned_job() {
    let b = Bench::new();
    let mgr = b.0.translator.llamacpp();
    let lease = mgr.acquire_device("Перевод").await;
    let (secret, id) = b.session(A).await;
    let start = json!({"conversation_id":id,"request_id":A,"text":"PRIVATE_LOCAL"});
    let job = b.send("chat/start", A, &secret, start, 202).await;
    let addr = json!({"conversation_id":id,"request_id":A,"job_id":job["job_id"]});
    tokio::task::yield_now().await;
    assert_eq!(mgr.device_status().queued.len(), 1);
    b.0.config.write().unwrap().selected_model = "ollama::other".into();
    b.send("chat/status", A, &secret, addr.clone(), 409).await;
    drop(lease);
    tokio::task::yield_now().await;
    b.0.config.write().unwrap().selected_model = "llamacpp::test.gguf".into();
    let terminal = b.send("chat/status", A, &secret, addr, 200).await;
    assert_eq!(terminal["error"], "profile");
    assert_eq!(terminal["phase"], "failed");
    assert!(b.0.db.operations.latest().unwrap().is_none());

    let _lease = mgr.acquire_device("Перевод").await;
    b.send(
        "chat/start",
        A,
        &secret,
        json!({"conversation_id":id,"request_id":B,"text":"PRIVATE_AGAIN"}),
        202,
    )
    .await;
    tokio::task::yield_now().await;
    b.send("chat/reset", A, &secret, json!({"conversation_id":id}), 200)
        .await;
    tokio::task::yield_now().await;
    assert!(mgr.device_status().queued.is_empty());
    assert_eq!(mgr.device_status().owner.as_deref(), Some("Перевод"));
}

#[tokio::test]
async fn chat_requires_a_studio_document_and_unambiguous_fields() {
    let b = Bench::new();
    let (token, c) = b.session(A).await;
    let payload = json!({"conversation_id":c,"request_id":A,"text":"PRIVATE_LOCAL"}).to_string();
    for (uri, origin, body, code) in [
        (
            "/ai/chat/start",
            "chrome-extension://test",
            payload.clone(),
            403,
        ),
        ("/ai/chat/start?x=1", ORIGIN, payload.clone(), 403),
        (
            "/ai/chat/start",
            ORIGIN,
            payload.replacen('{', r#"{"text":"two","#, 1),
            400,
        ),
        ("/ai/chat/start", ORIGIN, "x".repeat(32 * 1024 + 1), 413),
    ] {
        let request = Request::post(uri)
            .header("host", "127.0.0.1:8123")
            .header("origin", origin)
            .header("referer", format!("{ORIGIN}/ui"))
            .header("sec-fetch-site", "same-origin")
            .header("x-miko-tab", A)
            .header("x-miko-session", &token)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let response = build_router(b.0.clone()).oneshot(request).await.unwrap();
        assert_eq!(response.status().as_u16(), code);
    }
    assert!(b.0.db.operations.latest().unwrap().is_none());
}

#[tokio::test]
async fn invalid_inputs_rotation_settings_and_disabled_mode_are_closed() {
    let b = Bench::new();
    let mgr = b.0.translator.llamacpp();
    let _guard = mgr.acquire_device("owner").await;
    let (token, c) = b.session(A).await;
    let mut start = json!({"conversation_id":c,"request_id":A,"text":" "});
    b.send("chat/start", A, &token, start.clone(), 400).await;
    start["text"] = json!("x".repeat(16385));
    b.send("chat/start", A, &token, start.clone(), 413).await;
    start["text"] = json!("PRIVATE_A");
    for key in [
        "model",
        "tools",
        "messages",
        "source_dir",
        "url",
        "images",
        "role",
    ] {
        let mut extra = start.clone();
        extra[key] = json!("PRIVATE_ARG");
        b.send("chat/start", A, &token, extra, 400).await;
    }
    b.0.config.write().unwrap().local_num_ctx = 16384;
    b.send("chat/start", A, &token, start.clone(), 409).await;
    let fresh = b.send("session", A, &token, Value::Null, 204).await;
    b.send("chat/start", A, &token, start.clone(), 401).await;
    let token = fresh.as_str().unwrap();
    let data = b.send("capabilities", A, token, Value::Null, 200).await;
    assert_eq!(data["features"]["chat"], true);
    assert_eq!(data["features"]["read_chapter"], false);
    start["conversation_id"] = data["conversation_id"].clone();
    b.send("chat/start", A, token, start.clone(), 202).await;
    tokio::task::yield_now().await;
    b.0.disable_chat();
    tokio::task::yield_now().await;
    assert!(mgr.device_status().queued.is_empty());
    b.send("chat/start", A, token, start, 503).await;
    assert_eq!(
        b.send("capabilities", A, token, Value::Null, 200).await["features"]["chat"],
        false
    );
}
