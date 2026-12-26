//! Session, capabilities, explicit recovery and isolated text conversations.
pub(super) mod actions;
pub(super) mod artist;
pub(super) mod chat;
pub(super) mod comfyui;
pub(super) mod editorial;
pub(super) mod history;
pub(super) mod layers;
pub(super) mod memory;
pub(super) mod qa;
pub(super) mod reading;
pub(super) mod redraw;
pub(super) mod sfx;
pub(super) mod smart;
pub(super) mod story;
pub(super) mod upscale;
pub(super) mod vision;
pub(super) mod workflows;

pub(crate) async fn after_translation(
    state: std::sync::Arc<AppState>,
    folder: String,
    lang: String,
    run_id: String,
    background: bool,
) -> Option<&'static str> {
    story::after_translation(state, folder, lang, run_id, background).await
}
use crate::AppState;
use axum::{
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use miko_core::security::{is_studio_document, reject_unc_path};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

const SECRET: &str = "x-miko-session";
const TAB: &str = "x-miko-tab";
const TTL: Duration = Duration::from_secs(1800);

fn one<'a>(headers: &'a HeaderMap, key: &str) -> Option<&'a str> {
    let mut values = headers.get_all(key).iter();
    let value = values.next()?.to_str().ok()?;
    values.next().is_none().then_some(value)
}

pub(super) fn trusted(h: &HeaderMap) -> bool {
    let (Some(host), Some(origin), Some(referer), Some(tab)) = (
        one(h, "host"),
        one(h, "origin"),
        one(h, "referer"),
        one(h, TAB),
    ) else {
        return false;
    };
    is_studio_document(host, origin, referer)
        && tab.len() == 32
        && tab.bytes().all(|b| b.is_ascii_hexdigit())
        && one(h, "sec-fetch-site") == Some("same-origin")
        && (!h.contains_key(SECRET) || one(h, SECRET).is_some())
}

#[derive(Clone, Serialize, PartialEq)]
struct Profile {
    #[serde(skip)]
    requested_context: u32,
    model: String,
    context: u32,
    cpu_moe: u32,
    reserve_mib: u32,
    template: &'static str,
    policy: &'static str,
    projector: Option<String>,
    #[serde(skip)]
    files: Vec<(u64, SystemTime)>,
}

type Selection = Result<Profile, &'static str>;

fn selection(state: &AppState) -> Selection {
    let (id, ctx, cpu_moe, reserve_mib) = {
        let cfg = state.config.read().map_err(|_| "settings")?;
        (
            cfg.selected_model.clone(),
            cfg.local_num_ctx,
            cfg.llamacpp_n_cpu_moe,
            cfg.llamacpp_reserve_mib,
        )
    };
    let rel = id.strip_prefix("llamacpp::").ok_or("select_gguf")?;
    let manager = state.translator.llamacpp();
    let dir = manager.gguf_dir().ok_or("missing_model")?;
    let root = dir.canonicalize().map_err(|_| "missing_model")?;
    let base = state.base_dir.canonicalize().map_err(|_| "missing_model")?;
    if !state.allowed_roots.is_within_allowed_roots(&dir)
        || root != base.join("models/gguf")
        || reject_unc_path(Some(rel), "model").is_err()
        || rel.contains([':', '\\'])
        || rel.starts_with('/')
        || rel.split('/').any(|part| matches!(part, "" | "." | ".."))
        || !manager.list_local_gguf_models().iter().any(|m| m.id == id)
    {
        return Err("missing_model");
    }
    let (_, _, mut paths) = manager
        .resolve_gguf_path(&id)
        .map_err(|_| "missing_model")?;
    paths.sort();
    let mut files = Vec::new();
    for path in paths {
        let p = path.canonicalize().map_err(|_| "missing_model")?;
        let local = dir.join(p.strip_prefix(&root).map_err(|_| "missing_model")?);
        if !state.allowed_roots.is_within_allowed_roots(&local) {
            return Err("missing_model");
        }
        let meta = p.metadata().map_err(|_| "missing_model")?;
        files.push((meta.len(), meta.modified().map_err(|_| "missing_model")?));
    }
    if manager.find_binary().is_none() {
        return Err("missing_runtime");
    }
    let context = miko_translator::inference_profile_for_model(&id, (ctx >= 1024).then_some(ctx))
        .default_num_ctx;
    Ok(Profile {
        requested_context: ctx,
        model: rel.into(),
        context,
        cpu_moe,
        reserve_mib,
        template: "gguf",
        policy: "local_only",
        projector: None,
        files,
    })
}

// The session itself is the owner. A rotation drops the whole previous scope.
struct Session {
    conversation: chat::Conversation,
    pub(super) story: story::StorySession,
    pub(super) actions: actions::ActionSession,
    pub(super) vision: vision::VisionSession,
    pub(super) qa: qa::QaSession,
    pub(super) redraw: redraw::RedrawSession,
    pub(super) smart: smart::SmartSession,
    pub(super) workflows: workflows::WorkflowSession,
    pub(super) comfy: comfyui::ComfySession,
    review: Option<String>,
    origin: String,
    secret: String,
    expires: Instant,
    selection: Selection,
}
#[derive(Default)]
pub(super) struct Sessions {
    tabs: Mutex<HashMap<String, Session>>,
    chat_disabled: std::sync::atomic::AtomicBool,
    reading_disabled: std::sync::atomic::AtomicBool,
    actions_disabled: std::sync::atomic::AtomicBool,
    editorial_disabled: std::sync::atomic::AtomicBool,
    vision_disabled: std::sync::atomic::AtomicBool,
    qa_disabled: std::sync::atomic::AtomicBool,
    memory_disabled: std::sync::atomic::AtomicBool,
    memory_write_disabled: std::sync::atomic::AtomicBool,
    layers_editor_disabled: std::sync::atomic::AtomicBool,
    smart_redraw_disabled: std::sync::atomic::AtomicBool,
    workflows_disabled: std::sync::atomic::AtomicBool,
    comfyui_disabled: std::sync::atomic::AtomicBool,
    pub(super) workflows: workflows::WorkflowRuntime,
    pub(super) comfy: comfyui::ComfyRuntime,
    workflow_owned_story_triggers: Mutex<std::collections::HashSet<String>>,
    pending_redraw_artifacts: Mutex<std::collections::HashSet<String>>,
    cleanup: std::sync::OnceLock<()>,
}

impl AppState {
    pub fn disable_layers_editor(&self) {
        self.ai_sessions
            .layers_editor_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.redraw.clear();
            session.smart.clear();
            session.actions.revoke_redraw();
        }
    }

    pub fn layers_editor_enabled(&self) -> bool {
        !self
            .ai_sessions
            .layers_editor_disabled
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_smart_redraw(&self) {
        self.ai_sessions
            .smart_redraw_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.smart.clear();
            session.actions.revoke_smart();
        }
    }

    pub fn smart_redraw_enabled(&self) -> bool {
        !self
            .ai_sessions
            .smart_redraw_disabled
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_workflows(&self) {
        self.ai_sessions
            .workflows_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        self.ai_sessions.workflows.cancel_all();
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.workflows.clear();
        }
    }

    pub fn workflows_enabled(&self) -> bool {
        !self
            .ai_sessions
            .workflows_disabled
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_comfyui(&self) {
        self.ai_sessions
            .comfyui_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.comfy.clear();
        }
    }

    pub fn comfyui_adapter_enabled(&self) -> bool {
        !self
            .ai_sessions
            .comfyui_disabled
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn workflow_story_key(folder: &str, lang: &str) -> String {
        format!(
            "{}|{}",
            crate::chapter_book::snapshot::path_key(folder),
            lang.trim().to_ascii_lowercase()
        )
    }

    pub fn claim_workflow_story_owner(&self, folder: &str, lang: &str) {
        let key = Self::workflow_story_key(folder, lang);
        if let Ok(mut g) = self.ai_sessions.workflow_owned_story_triggers.lock() {
            g.insert(key);
        }
    }

    pub fn release_workflow_story_owner(&self, folder: &str, lang: &str) {
        let key = Self::workflow_story_key(folder, lang);
        if let Ok(mut g) = self.ai_sessions.workflow_owned_story_triggers.lock() {
            g.remove(&key);
        }
    }

    pub fn is_story_trigger_owned_by_workflow(&self, folder: &str, lang: &str) -> bool {
        let key = Self::workflow_story_key(folder, lang);
        self.ai_sessions
            .workflow_owned_story_triggers
            .lock()
            .is_ok_and(|g| g.contains(&key))
    }

    pub fn pin_pending_redraw_artifact(&self, filename: &str) {
        if let Ok(mut g) = self.ai_sessions.pending_redraw_artifacts.lock() {
            g.insert(filename.to_string());
        }
    }

    pub fn unpin_pending_redraw_artifact(&self, filename: &str) {
        if let Ok(mut g) = self.ai_sessions.pending_redraw_artifacts.lock() {
            g.remove(filename);
        }
    }

    pub fn pending_redraw_artifacts_snapshot(&self) -> std::collections::HashSet<String> {
        self.ai_sessions
            .pending_redraw_artifacts
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
    pub fn disable_memory(&self) {
        self.ai_sessions
            .memory_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.actions.revoke_memory();
        }
    }

    pub fn disable_memory_writes(&self) {
        self.ai_sessions
            .memory_write_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.actions.revoke_memory();
        }
    }

    pub(super) fn memory_enabled(&self) -> bool {
        self.reading_enabled()
            && !self
                .ai_sessions
                .memory_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(super) fn memory_write_enabled(&self) -> bool {
        self.memory_enabled()
            && !self
                .ai_sessions
                .memory_write_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_qa(&self) {
        self.ai_sessions
            .qa_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.qa.clear();
        }
    }

    pub(super) fn qa_enabled(&self) -> bool {
        self.reading_enabled()
            && !self
                .ai_sessions
                .qa_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_vision(&self) {
        self.ai_sessions
            .vision_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.vision.clear();
        }
    }

    pub(super) fn vision_enabled(&self) -> bool {
        self.reading_enabled()
            && !self
                .ai_sessions
                .vision_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_editorial(&self) {
        self.ai_sessions
            .editorial_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.actions.revoke_editorial();
        }
    }

    pub(super) fn editorial_enabled(&self) -> bool {
        self.actions_enabled()
            && !self
                .ai_sessions
                .editorial_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_actions(&self) {
        self.ai_sessions
            .actions_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.actions.revoke();
        }
    }

    pub(super) fn actions_enabled(&self) -> bool {
        self.reading_enabled()
            && !self
                .ai_sessions
                .actions_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_reading(&self) {
        self.ai_sessions
            .reading_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        self.ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, session| session.conversation.reading.is_none());
    }

    fn reading_enabled(&self) -> bool {
        self.chat_enabled()
            && !self
                .ai_sessions
                .reading_disabled
                .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn disable_chat(&self) {
        self.ai_sessions
            .chat_disabled
            .store(true, std::sync::atomic::Ordering::Release);
        let mut sessions = self
            .ai_sessions
            .tabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for session in sessions.values_mut() {
            session.conversation.clear();
        }
    }

    fn chat_enabled(&self) -> bool {
        !self
            .ai_sessions
            .chat_disabled
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

fn valid(old: &Session, h: &HeaderMap) -> bool {
    one(h, SECRET) == Some(old.secret.as_str())
        && one(h, "origin") == Some(old.origin.as_str())
        && old.expires > Instant::now()
}

pub(super) async fn session(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, StatusCode> {
    if !body.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let tab = one(&h, TAB).ok_or(StatusCode::FORBIDDEN)?;
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let secret = hex::encode(bytes);
    let selection = selection(&state);
    state.ai_sessions.cleanup.get_or_init(|| {
        let weak = Arc::downgrade(&state);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(30)).await;
                let Some(state) = weak.upgrade() else { break };
                state
                    .ai_sessions
                    .tabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|_, session| session.expires > Instant::now());
            }
        });
    });
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    sessions.retain(|_, v| v.expires > Instant::now());
    match sessions.get(tab) {
        Some(old) if !valid(old, &h) => return Err(StatusCode::UNAUTHORIZED),
        None if h.contains_key(SECRET) => return Err(StatusCode::UNAUTHORIZED),
        None if sessions.len() >= 64 => return Err(StatusCode::TOO_MANY_REQUESTS),
        _ => {}
    }
    let mut response = StatusCode::NO_CONTENT.into_response();
    let mut token = HeaderValue::from_str(&secret).map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    token.set_sensitive(true);
    response.headers_mut().insert(SECRET, token);
    sessions.insert(
        tab.into(),
        Session {
            conversation: chat::Conversation::new()?,
            story: story::StorySession::default(),
            actions: actions::ActionSession::default(),
            vision: vision::VisionSession::default(),
            qa: qa::QaSession::default(),
            redraw: redraw::RedrawSession::default(),
            smart: smart::SmartSession::default(),
            workflows: workflows::WorkflowSession::default(),
            comfy: comfyui::ComfySession::default(),
            review: None,
            origin: one(&h, "origin").unwrap().into(),
            secret,
            expires: Instant::now() + TTL,
            selection,
        },
    );
    Ok(response)
}

fn authorize(state: &AppState, h: &HeaderMap) -> Result<Selection, StatusCode> {
    let tab = one(h, TAB).ok_or(StatusCode::UNAUTHORIZED)?;
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let old = sessions
        .get_mut(tab)
        .filter(|v| valid(v, h))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    old.expires = Instant::now() + TTL;
    Ok(old.selection.clone())
}

pub(super) async fn capabilities(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, StatusCode> {
    if !body.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let pinned = authorize(&state, &h)?;
    if pinned != selection(&state) {
        return Err(StatusCode::CONFLICT);
    }
    let manager = state.translator.llamacpp();
    let device = manager.device_status();
    let runtime = manager.runtime_profile();
    let active = runtime
        .as_ref()
        .filter(|(model, _, _, _)| pinned.as_ref().is_ok_and(|p| *model == p.model));
    let loaded =
        active.is_some_and(|(_, ctx, _, _)| pinned.as_ref().is_ok_and(|p| p.context == *ctx));
    let latest = state
        .db
        .operations
        .latest()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let pending = state
        .db
        .operations
        .current()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let comfy_pending = state
        .db
        .operations
        .unresolved_comfy_intent()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let comfy_waiting = comfy_pending.as_ref().filter(|c| {
        c.stage == miko_core::storage::operations::ComfyIntentStage::Unknown
            || !state.ai_sessions.comfy.is_active(&c.id)
    });
    let waiting = pending
        .as_ref()
        .filter(|r| r.state == "unknown" || device.owner.is_none());
    let phase = if waiting.is_some() || comfy_waiting.is_some() {
        "unknown"
    } else if device.owner.is_some() || state.ai_sessions.comfy.has_any_active() {
        "running"
    } else if !device.queued.is_empty() {
        "queued"
    } else {
        latest.as_ref().map_or("idle", |r| r.state.as_str())
    };
    let last = waiting.or(latest.as_ref());
    let device_kind = if comfy_waiting.is_some() {
        Some("comfyui")
    } else {
        last.map(|r| r.kind.as_str())
    };
    let review = waiting
        .map(|r| r.id.clone())
        .or_else(|| comfy_waiting.map(|c| c.id.clone()));
    let tab = one(&h, TAB).ok_or(StatusCode::UNAUTHORIZED)?;
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let session = sessions
        .get_mut(tab)
        .filter(|s| valid(s, &h))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    session.review = review.clone();
    let conversation_id = session.conversation.id.clone();
    let scope = session
        .conversation
        .reading
        .as_ref()
        .map_or("none", |r| r.kind());
    drop(sessions);
    let vision_info = if !state.vision_enabled() {
        json!({
            "state": "incompatible",
            "label": "Отключено",
            "enabled": false,
            "verified": false,
            "projector_file": Value::Null,
            "mismatched_projectors": [],
            "probe_error": "Визуальный режим отключён при запуске (--no-ai-vision)",
        })
    } else if let Ok(ref p) = pinned {
        let model_id = format!("llamacpp::{}", p.model);
        let pair = manager.inspect_vision_pair(&model_id);
        let mut v = serde_json::to_value(&pair).unwrap_or(Value::Null);
        if let Some(obj) = v.as_object_mut() {
            obj.insert("enabled".into(), json!(true));
        }
        v
    } else {
        json!({
            "state": "not_loaded",
            "label": "Не загружено",
            "enabled": true,
            "verified": false,
            "projector_file": Value::Null,
            "mismatched_projectors": [],
            "probe_error": "Выберите локальную GGUF-модель",
        })
    };
    let vision_ready = state.vision_enabled()
        && vision_info["verified"].as_bool() == Some(true)
        && vision_info["state"].as_str() == Some("available");
    let comfy_cfg_enabled = state.config.read().is_ok_and(|c| c.comfyui_enabled);
    Ok(Json(json!({
        "profile": pinned.as_ref().ok(), "reason": pinned.as_ref().err(),
        "selected": pinned.is_ok(), "loaded":loaded, "scope":scope,
        "runtime":active.map(|(_,ctx,kv,projector)|json!({"context":ctx,"kv":kv,"projector":projector})),
        "vision": vision_info,
        "device":{"state":phase,"kind":device_kind,"review":review},
        "conversation_id":conversation_id, "chat_enabled":state.chat_enabled(),
        "features":{"profile":true,"chat":state.chat_enabled() && pinned.is_ok() && waiting.is_none() && comfy_waiting.is_none(),
            "history":state.chat_enabled(),
            "vision":vision_ready,"reading":state.reading_enabled(),"read_chapter":state.reading_enabled() && scope!="none",
            "actions":state.actions_enabled(),"editorial":state.editorial_enabled(),"qa":state.qa_enabled(),"memory":state.memory_enabled(),
            "layers_read":true,"layers_editor":state.layers_editor_enabled(),"redraw":state.layers_editor_enabled(),
            "smart_redraw":state.layers_editor_enabled() && state.smart_redraw_enabled(),
            "sfx":state.layers_editor_enabled() && state.smart_redraw_enabled(),
            "upscale":state.smart_redraw_enabled(),"workflows":state.workflows_enabled(),
            "comfyui_adapter":state.comfyui_adapter_enabled(),
            "comfyui":state.comfyui_adapter_enabled() && comfy_cfg_enabled,"write":false},
        "queue":{"busy":device.owner.is_some() || state.ai_sessions.comfy.has_any_active(),"waiting":device.queued.len()}
    }))
    .into_response())
}

// Only an explicit confirmation for the current technical operation may
// recheck the device. This never resumes a job or returns its contents.
pub(super) async fn reconcile(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: axum::body::Bytes,
) -> Result<StatusCode, StatusCode> {
    if !body.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let tab = one(&h, TAB).ok_or(StatusCode::UNAUTHORIZED)?;
    let id = one(&h, "x-miko-review").ok_or(StatusCode::BAD_REQUEST)?;
    if authorize(&state, &h)? != selection(&state) {
        return Err(StatusCode::CONFLICT);
    }
    {
        let mut sessions = state
            .ai_sessions
            .tabs
            .lock()
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
        let session = sessions
            .get_mut(tab)
            .filter(|s| valid(s, &h))
            .ok_or(StatusCode::UNAUTHORIZED)?;
        if session.review.as_deref() != Some(id) {
            return Err(StatusCode::CONFLICT);
        }
        session.review = None;
    }
    state
        .translator
        .llamacpp()
        .reconcile(id)
        .await
        .map_err(|_| StatusCode::CONFLICT)?;
    Ok(StatusCode::NO_CONTENT)
}
