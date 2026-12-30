mod ai;
mod batch_plan;
pub mod bootstrap;
mod chapter_book;
pub mod compat;
pub mod device_process;
mod folder_index;
pub mod folder_job;
pub mod fonts;
mod job_progress;
pub mod llm_hub;
pub mod page_store;
mod readings;
pub mod redraw_store;
mod resources;
pub use resources::start as start_resource_monitor;
pub mod studio;
mod translation;
mod updates;
pub mod verification;
mod web_jobs;
pub mod win_dialog;

pub const EMBEDDED_WEB_STUDIO_HTML: &str = include_str!("../../../web_studio.html");
pub const EMBEDDED_MASCOT_PNG: &[u8] = include_bytes!("../../../mascot.png");
pub const EMBEDDED_MASCOT_FOX_PNG: &[u8] = include_bytes!("../../../mascot_fox.png");
pub const EMBEDDED_MASCOT_FOX_SPRITES_PNG: &[u8] =
    include_bytes!("../../../mascot_fox_sprites.png");
pub const EMBEDDED_CONFIG_EXAMPLE_JSON: &str = include_str!("../../../config.example.json");

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use miko_cleaner::{CleanOptions, RustCleanerEngine};
use miko_core::security::{
    is_trusted_host_header, is_trusted_local_origin, is_trusted_referer, mask_api_key,
    reject_unc_path, AllowedRoots, PRIVILEGED_ENDPOINTS,
};
use miko_core::{AppConfig, CanonOverride, FolderJobState, GlossaryEntry, StudioDb, TextBlock};
use miko_ocr::{OcrOptions, RustOcrEngine};
use miko_ort::{scan_onnx_inventory, OrtInventory};
use miko_renderer::{list_available_fonts, FontInfo, RustRendererEngine};
use miko_translator::{
    build_translation_prompts_with_config, compute_translation_cache_key_with_prompts,
    export_glossary_to_sakura_text, export_glossary_to_tsv, is_refusal_response, merge_glossaries,
    normalize_glossary_entries, LocalGgufEntry, PromptConfig, RustTranslator,
    DEFAULT_ANTI_CENSORSHIP_PREAMBLE, DEFAULT_SYSTEM_STYLE_PROMPT, RECOMMENDED_LOCAL_MODELS,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{watch, Notify};

pub const APP_VERSION_RS: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug)]
struct OpenJobRecord {
    source_dir: PathBuf,
    target_lang: String,
    revision: String,
    request_id: String,
    status: String,
    created_at: Instant,
}

pub struct AppState {
    ai_sessions: ai::Sessions,
    pub base_dir: PathBuf,
    pub persist_config: bool,
    pub started_at: Instant,
    pub startup_ms: u128,
    resources: RwLock<Value>,
    chapter_memory: Mutex<resources::ChapterMemory>,
    memory_event: Arc<Mutex<Option<&'static str>>>,
    pub db: StudioDb,
    pub config: RwLock<AppConfig>,
    pub folder_job: RwLock<FolderJobState>,
    pub download_slot: Arc<tokio::sync::Mutex<()>>,
    pub folder_slot: Arc<tokio::sync::Mutex<()>>,
    web_jobs: web_jobs::Registry,
    open_jobs: Mutex<std::collections::HashMap<String, OpenJobRecord>>,
    pub folder_tx: watch::Sender<u64>,
    pub allowed_roots: AllowedRoots,
    pub available_fonts: RwLock<Vec<FontInfo>>,
    pub ort_inventory: RwLock<OrtInventory>,
    pub bootstrap_state: RwLock<bootstrap::BootstrapProgress>,
    pub bootstrap_cancel_flag: Arc<AtomicBool>,
    pub ollama_pull_state: RwLock<bootstrap::OllamaPullProgress>,
    pub hf_cancel_flag: Arc<AtomicBool>,
    pub llamacpp_install_state: RwLock<llm_hub::LlamaInstallProgress>,
    pub ocr_engine: Arc<Mutex<Option<RustOcrEngine>>>,
    pub cleaner_engine: Arc<Mutex<Option<RustCleanerEngine>>>,
    pub censor_detector: Arc<Mutex<Option<miko_cleaner::CensorSegDetector>>>,
    pub translator: Arc<RustTranslator>,
    pub renderer: Arc<RustRendererEngine>,
    pub folder_stop_flag: Arc<AtomicBool>,
    pub folder_stop_notify: Arc<Notify>,
    pub folder_pause_flag: Arc<AtomicBool>,
    pub folder_pause_after_page: Arc<AtomicBool>,
    pub folder_abort_step: Arc<Notify>,
    pub folder_dynamic_model: RwLock<Option<String>>,
    pub picker_busy: Arc<AtomicBool>,
    pub picker_child_pid: Mutex<Option<u32>>,
    pub shutdown_notify: Notify,
}

impl AppState {
    pub fn init(base_dir: PathBuf) -> Result<Arc<Self>, Box<dyn std::error::Error + Send + Sync>> {
        let t0 = Instant::now();
        let db_path = base_dir.join(".miko").join("miko_studio.db");
        let db = StudioDb::open(&db_path)?;
        if let Err(err) = db.purge_refusal_cache(is_refusal_response) {
            tracing::warn!("Не удалось обновить кэш переводов: {err}");
        }
        let cfg = AppConfig::load_defaults_from_config_json(&base_dir);
        if !cfg.glossary.is_empty() && db.load_glossary("global")?.is_empty() {
            let _ = db.replace_glossary("global", &cfg.glossary);
        }
        let fonts = list_available_fonts(&base_dir.join("fonts"));
        let ort_inventory = scan_onnx_inventory(&base_dir.join("models").join("onnx"));
        let allowed_roots = AllowedRoots::new();
        let _ = allowed_roots.register_root(&base_dir);
        let save_dir = PathBuf::from(&cfg.web_save_dir);
        if save_dir.exists() {
            let _ = allowed_roots.register_root(&save_dir);
        }
        let (folder_tx, _) = watch::channel(0u64);
        let startup_ms = t0.elapsed().as_millis();
        let renderer = Arc::new(RustRendererEngine::new(base_dir.join("fonts")));
        let translator = Arc::new(RustTranslator::with_base_dir(None, Some(base_dir.clone())));
        translator
            .llamacpp()
            .set_reserve_mib(cfg.llamacpp_reserve_mib);
        translator.set_local_runtime_options(cfg.local_num_ctx, cfg.llamacpp_n_cpu_moe);

        let state = Arc::new(Self {
            ai_sessions: Default::default(),
            base_dir,
            persist_config: true,
            started_at: t0,
            startup_ms,
            resources: Default::default(),
            chapter_memory: Default::default(),
            memory_event: Default::default(),
            db,
            config: RwLock::new(cfg),
            folder_job: RwLock::new(FolderJobState::default()),
            download_slot: Default::default(),
            folder_slot: Arc::new(tokio::sync::Mutex::new(())),
            web_jobs: Default::default(),
            open_jobs: Default::default(),
            folder_tx,
            allowed_roots,
            available_fonts: RwLock::new(fonts),
            ort_inventory: RwLock::new(ort_inventory),
            bootstrap_state: RwLock::new(bootstrap::BootstrapProgress::default()),
            bootstrap_cancel_flag: Arc::new(AtomicBool::new(false)),
            ollama_pull_state: RwLock::new(bootstrap::OllamaPullProgress::default()),
            hf_cancel_flag: Arc::new(AtomicBool::new(false)),
            llamacpp_install_state: RwLock::new(llm_hub::LlamaInstallProgress::default()),
            ocr_engine: Default::default(),
            cleaner_engine: Default::default(),
            censor_detector: Default::default(),
            translator,
            renderer,
            folder_stop_flag: Arc::new(AtomicBool::new(false)),
            folder_stop_notify: Arc::new(Notify::new()),
            folder_pause_flag: Arc::new(AtomicBool::new(false)),
            folder_pause_after_page: Arc::new(AtomicBool::new(false)),
            folder_abort_step: Arc::new(Notify::new()),
            folder_dynamic_model: RwLock::new(None),
            picker_busy: Arc::new(AtomicBool::new(false)),
            picker_child_pid: Mutex::new(None),
            shutdown_notify: Notify::new(),
        });
        state.bind_onnx_release();
        Ok(state)
    }

    pub fn init_in_memory(
        base_dir: PathBuf,
    ) -> Result<Arc<Self>, Box<dyn std::error::Error + Send + Sync>> {
        let t0 = Instant::now();
        let db = StudioDb::open_in_memory()?;
        let cfg = AppConfig::default_with_base(&base_dir);
        let fonts = list_available_fonts(&base_dir.join("fonts"));
        let ort_inventory = scan_onnx_inventory(&base_dir.join("models").join("onnx"));
        let allowed_roots = AllowedRoots::new();
        let _ = allowed_roots.register_root(&base_dir);
        let (folder_tx, _) = watch::channel(0u64);
        let startup_ms = t0.elapsed().as_millis();
        let renderer = Arc::new(RustRendererEngine::new(base_dir.join("fonts")));
        let translator = Arc::new(RustTranslator::with_base_dir(None, Some(base_dir.clone())));
        translator
            .llamacpp()
            .set_reserve_mib(cfg.llamacpp_reserve_mib);
        translator.set_local_runtime_options(cfg.local_num_ctx, cfg.llamacpp_n_cpu_moe);
        let state = Arc::new(Self {
            ai_sessions: Default::default(),
            base_dir,
            persist_config: false,
            started_at: t0,
            startup_ms,
            resources: Default::default(),
            chapter_memory: Default::default(),
            memory_event: Default::default(),
            db,
            config: RwLock::new(cfg),
            folder_job: RwLock::new(FolderJobState::default()),
            download_slot: Default::default(),
            folder_slot: Arc::new(tokio::sync::Mutex::new(())),
            web_jobs: Default::default(),
            open_jobs: Default::default(),
            folder_tx,
            allowed_roots,
            available_fonts: RwLock::new(fonts),
            ort_inventory: RwLock::new(ort_inventory),
            bootstrap_state: RwLock::new(bootstrap::BootstrapProgress::default()),
            bootstrap_cancel_flag: Arc::new(AtomicBool::new(false)),
            ollama_pull_state: RwLock::new(bootstrap::OllamaPullProgress::default()),
            hf_cancel_flag: Arc::new(AtomicBool::new(false)),
            llamacpp_install_state: RwLock::new(llm_hub::LlamaInstallProgress::default()),
            ocr_engine: Default::default(),
            cleaner_engine: Default::default(),
            censor_detector: Default::default(),
            translator,
            renderer,
            folder_stop_flag: Arc::new(AtomicBool::new(false)),
            folder_stop_notify: Arc::new(Notify::new()),
            folder_pause_flag: Arc::new(AtomicBool::new(false)),
            folder_pause_after_page: Arc::new(AtomicBool::new(false)),
            folder_abort_step: Arc::new(Notify::new()),
            folder_dynamic_model: RwLock::new(None),
            picker_busy: Arc::new(AtomicBool::new(false)),
            picker_child_pid: Mutex::new(None),
            shutdown_notify: Notify::new(),
        });
        state.bind_onnx_release();
        Ok(state)
    }

    pub fn persist_config_if_enabled(&self, cfg: &AppConfig) {
        if self.persist_config {
            if let Err(err) = cfg.save_to_config_json(&self.base_dir) {
                tracing::warn!("Не удалось сохранить config.json: {}", err);
            }
        }
    }

    pub fn get_available_fonts(&self) -> Vec<FontInfo> {
        self.available_fonts
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn refresh_fonts(&self) -> Vec<FontInfo> {
        let fresh = list_available_fonts(&self.base_dir.join("fonts"));
        if let Ok(mut g) = self.available_fonts.write() {
            *g = fresh.clone();
        }
        fresh
    }

    pub fn get_ort_inventory(&self) -> OrtInventory {
        self.ort_inventory
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn refresh_ort_inventory(&self) -> OrtInventory {
        let fresh = scan_onnx_inventory(&self.base_dir.join("models").join("onnx"));
        if let Ok(mut g) = self.ort_inventory.write() {
            *g = fresh.clone();
        }
        fresh
    }

    pub fn append_file_log(&self, line: &str) {
        if self.persist_config {
            compat::append_log_to_disk(&self.base_dir, line);
        }
    }
}

pub fn prompt_config_from_app(cfg: &AppConfig) -> PromptConfig {
    PromptConfig {
        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
        anti_censorship: cfg.anti_censorship_prompt,
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
        custom_system_prompt: cfg.custom_system_prompt.clone(),
        custom_context_prompt: cfg.custom_context_prompt.clone(),
        adult_canon_en: cfg.adult_canon_en,
        ..Default::default()
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

async fn local_security_middleware(req: Request<Body>, next: Next) -> Response {
    let path = req.uri().path();
    let is_priv = PRIVILEGED_ENDPOINTS
        .iter()
        .any(|&p| path == p || path.starts_with(&format!("{p}/")));

    let headers = req.headers();
    if !is_trusted_host_header(header_str(headers, "host")) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Недопустимый заголовок Host"})),
        )
            .into_response();
    }
    if is_priv
        && (!is_trusted_local_origin(header_str(headers, "origin"))
            || !is_trusted_referer(header_str(headers, "referer")))
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Доступ с внешнего Origin/Referer запрещен"})),
        )
            .into_response();
    }
    if path.starts_with("/ai/") {
        if req.uri().query().is_some() || !ai::trusted(headers) {
            return StatusCode::FORBIDDEN.into_response();
        }
        let mut response = next.run(req).await;
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
        return response;
    }
    next.run(req).await
}

async fn serve_ui(State(state): State<Arc<AppState>>) -> Response {
    let html_path = state.base_dir.join("web_studio.html");
    let body = match tokio::fs::read_to_string(&html_path).await {
        Ok(b) => b,
        Err(_) => EMBEDDED_WEB_STUDIO_HTML.to_string(),
    };
    (
        [(header::CACHE_CONTROL, "no-store, no-cache, must-revalidate")],
        Html(body),
    )
        .into_response()
}

async fn serve_mascot(State(state): State<Arc<AppState>>) -> Response {
    let mascot_path = state.base_dir.join("mascot.png");
    match tokio::fs::read(&mascot_path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "image/png")], bytes).into_response(),
        Err(_) => ([(header::CONTENT_TYPE, "image/png")], EMBEDDED_MASCOT_PNG).into_response(),
    }
}

async fn serve_mascot_fox(State(state): State<Arc<AppState>>) -> Response {
    let p = state.base_dir.join("mascot_fox.png");
    match tokio::fs::read(&p).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "image/png")], bytes).into_response(),
        Err(_) => (
            [(header::CONTENT_TYPE, "image/png")],
            EMBEDDED_MASCOT_FOX_PNG,
        )
            .into_response(),
    }
}

async fn serve_mascot_fox_sprites(State(state): State<Arc<AppState>>) -> Response {
    let p = state.base_dir.join("mascot_fox_sprites.png");
    match tokio::fs::read(&p).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "image/png")], bytes).into_response(),
        Err(_) => (
            [(header::CONTENT_TYPE, "image/png")],
            EMBEDDED_MASCOT_FOX_SPRITES_PNG,
        )
            .into_response(),
    }
}

#[derive(Serialize)]
struct HealthGpuInfo {
    cuda_available: bool,
    cuda_ep_compiled: bool,
    directml_ep_compiled: bool,
    onnx_ready_count: usize,
    device_name: String,
    runtime_note: &'static str,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    engines_ready: bool,
    runtime: &'static str,
    version: &'static str,
    gpu: HealthGpuInfo,
    ollama_model: String,
    active_model: String,
    selected_model: String,
    models: Vec<Value>,
    recommended_models: Vec<Value>,
    cloud_presets: Vec<Value>,
    unsloth_url: String,
    unsloth_api_key: &'static str,
    masked_api_key: String,
    has_unsloth_key: bool,
    auto_save_web_pages: bool,
    auto_export_chapter_book: bool,
    auto_story_after_translation: bool,
    auto_story_types: Vec<String>,
    web_save_dir: String,
    text_filter_mode: String,
    skip_sighs: bool,
    skip_sfx: bool,
    detect_free_text: bool,
    min_text_length: u32,
    min_font_size: u32,
    max_font_size: u32,
    font_scale_pct: u32,
    default_font: String,
    uppercase: bool,
    overflow_mode: String,
    batch_pages: u32,
    translation_profile: String,
    translation_profiles: Vec<Value>,
    pipeline_mode: String,
    pipeline_modes: Vec<Value>,
    use_image_context: bool,
    local_fallback_model_multilang: String,
    anti_censorship_prompt: bool,
    anti_censorship_custom_prompt: String,
    custom_system_prompt: String,
    custom_context_prompt: String,
    prompt_preset_id: String,
    adult_canon_en: bool,
    chapter_prepass: bool,
    name_lock: bool,
    fast_dict_enabled: bool,
    jmnedict_enabled: bool,
    fast_dict_stats: miko_translator::FastDictStats,
    jmnedict_stats: miko_translator::JmnedictStats,
    qa_linter_mode: String,
    lookahead_lines: u32,
    canon_version: String,
    canon_entries_count: usize,
    default_system_prompt: &'static str,
    default_anti_censorship_prompt: &'static str,
    preflight_nsfw_split: bool,
    cloud_only_no_local_fallback: bool,
    cloud_fallback_model: String,
    ultra_proofread_mode: String,
    local_num_ctx: u32,
    llamacpp_reserve_mib: u32,
    llamacpp_n_cpu_moe: u32,
    comfyui_enabled: bool,
    comfyui_host: String,
    comfyui_port: u16,
    comfyui_checkpoint: String,
    comfyui_profile_id: String,
    has_hf_token: bool,
    masked_hf_token: String,
    ui_settings: Value,
    glossary: Vec<GlossaryEntry>,
    glossary_count: usize,
    supported_source_langs: Vec<&'static str>,
    ocr_capabilities: miko_ocr::OcrCapabilities,
    default_target_lang: &'static str,
    supported_target_langs: [&'static str; 3],
    easyocr_installed: bool,
    ocr_engine_updated: bool,
    inpaint_backend: &'static str,
    font: Option<String>,
    available_fonts: Vec<FontInfo>,
    font_status: Value,
    folder_job: FolderJobState,
    open_job_v1: bool,
}

fn build_ui_model_entries(
    cfg: &AppConfig,
    ollama_tags: &[String],
    gguf_models: &[LocalGgufEntry],
) -> Vec<Value> {
    let mut entries: Vec<Value> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    fn push_entry(
        entries: &mut Vec<Value>,
        seen: &mut std::collections::HashSet<String>,
        id: String,
        name: String,
    ) {
        if seen.insert(id.clone()) {
            entries.push(json!({
                "id": id,
                "name": name,
                "installed": true,
            }));
        }
    }

    for g in gguf_models {
        push_entry(
            &mut entries,
            &mut seen,
            g.id.clone(),
            format!("⚡ [llama.cpp] {} ({} ГБ)", g.filename, g.size_gb),
        );
    }

    for tag in ollama_tags {
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            continue;
        }
        let full_id = if trimmed.starts_with("ollama::") {
            trimmed.to_string()
        } else {
            format!("ollama::{trimmed}")
        };
        let short = full_id.strip_prefix("ollama::").unwrap_or(&full_id);
        let label = format!("🦙 [Ollama] {short}");
        push_entry(&mut entries, &mut seen, full_id, label);
    }

    if !cfg.local_fallback_model_multilang.trim().is_empty()
        && cfg.local_fallback_model_multilang != "auto"
    {
        let fb = cfg.local_fallback_model_multilang.trim();
        let full_id = if fb.contains("::") {
            fb.to_string()
        } else {
            format!("ollama::{fb}")
        };
        let label = if let Some(rest) = full_id.strip_prefix("llamacpp::") {
            format!("⚡ [llama.cpp] {rest}")
        } else {
            let short = full_id.strip_prefix("ollama::").unwrap_or(&full_id);
            format!("🦙 [Ollama] {short}")
        };
        push_entry(&mut entries, &mut seen, full_id, label);
    }

    let is_local_only = cfg
        .translation_profile
        .trim()
        .eq_ignore_ascii_case("local_only");
    if !cfg.selected_model.trim().is_empty() && cfg.selected_model != "auto" {
        let sel = cfg.selected_model.trim().to_string();
        let is_cloud_sel = sel.starts_with("unsloth::")
            || sel.starts_with("cloud::")
            || sel.starts_with("openai::");
        if !(is_local_only && is_cloud_sel && !entries.is_empty()) {
            let label = if let Some(rest) = sel.strip_prefix("unsloth::") {
                format!("☁️ [Cloud API] {rest}")
            } else if let Some(rest) = sel.strip_prefix("llamacpp::") {
                format!("⚡ [llama.cpp] {rest}")
            } else if let Some(rest) = sel.strip_prefix("ollama::") {
                format!("🦙 [Ollama] {rest}")
            } else {
                sel.clone()
            };
            push_entry(&mut entries, &mut seen, sel, label);
        }
    }

    entries
}

async fn health_check(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let job = state
        .folder_job
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let global_glossary = state
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let fonts = state.refresh_fonts();
    let inv = state.get_ort_inventory();
    let sys_gpu = bootstrap::detect_system_gpu();
    let dev_badge = if inv.cuda_ep_compiled && sys_gpu.has_nvidia {
        "CUDA GPU".to_string()
    } else if sys_gpu.has_nvidia {
        "NVIDIA GPU".to_string()
    } else {
        "CPU Mode".to_string()
    };
    let fonts_dir = state.base_dir.join("fonts");
    let font_status = fonts::build_font_status(&fonts_dir, &fonts);
    let first_font = cfg
        .resolve_default_font_path(&state.base_dir)
        .or_else(|| {
            miko_renderer::resolve_font_for_text(
                &fonts_dir,
                &miko_renderer::FontCache::new(),
                None,
                "Hello World",
            )
        })
        .map(|p| {
            let s = p.to_string_lossy();
            s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
        })
        .or_else(|| {
            fonts
                .first()
                .map(|f| f.path.strip_prefix(r"\\?\").unwrap_or(&f.path).to_string())
        });
    let glossary_count = global_glossary.len();
    let gguf_models = state.translator.llamacpp().list_local_gguf_models();
    let ui_models = build_ui_model_entries(&cfg, &[], &gguf_models);

    let ocr_capabilities = miko_ocr::OcrCapabilities::inspect(&state.base_dir);
    let ready = verification::ready_count(&state.base_dir);
    Json(HealthResponse {
        status: "ready",
        engines_ready: ready >= bootstrap::REQUIRED_ONNX_MODELS.len()
            && inv.ort_dylib_path.is_some(),
        runtime: "rust",
        version: APP_VERSION_RS,
        gpu: HealthGpuInfo {
            cuda_available: inv.cuda_ep_compiled,
            cuda_ep_compiled: inv.cuda_ep_compiled,
            directml_ep_compiled: inv.directml_ep_compiled,
            onnx_ready_count: ready,
            device_name: dev_badge,
            runtime_note: "Phase 5 Full Rust Studio (Batch Folder + SSE + OCR + Cleaner + Translator + Renderer)",
        },
        ollama_model: cfg.selected_model.clone(),
        active_model: cfg.selected_model.clone(),
        selected_model: cfg.selected_model,
        models: ui_models,
        recommended_models: RECOMMENDED_LOCAL_MODELS
            .iter()
            .map(|m| serde_json::to_value(m).unwrap_or(Value::Null))
            .collect(),
        cloud_presets: Vec::new(),
        unsloth_url: cfg.unsloth_url,
        unsloth_api_key: "",
        masked_api_key: mask_api_key(Some(&cfg.unsloth_api_key)),
        has_unsloth_key: !cfg.unsloth_api_key.trim().is_empty(),
        auto_save_web_pages: cfg.auto_save_web_pages,
        auto_export_chapter_book: cfg.auto_export_chapter_book,
        auto_story_after_translation: cfg.auto_story_after_translation,
        auto_story_types: cfg.auto_story_types.clone(),
        web_save_dir: cfg.web_save_dir,
        text_filter_mode: cfg.text_filter_mode,
        skip_sighs: cfg.skip_sighs,
        skip_sfx: cfg.skip_sfx,
        detect_free_text: cfg.detect_free_text,
        min_text_length: cfg.min_text_length,
        min_font_size: cfg.min_font_size,
        max_font_size: cfg.max_font_size,
        font_scale_pct: cfg.font_scale_pct,
        default_font: cfg.default_font,
        uppercase: cfg.uppercase,
        overflow_mode: cfg.overflow_mode,
        batch_pages: cfg.batch_pages,
        translation_profile: cfg.translation_profile,
        translation_profiles: Vec::new(),
        pipeline_mode: cfg.pipeline_mode,
        pipeline_modes: Vec::new(),
        use_image_context: cfg.use_image_context,
        local_fallback_model_multilang: cfg.local_fallback_model_multilang,
        anti_censorship_prompt: cfg.anti_censorship_prompt,
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt,
        custom_system_prompt: cfg.custom_system_prompt,
        custom_context_prompt: cfg.custom_context_prompt,
        prompt_preset_id: cfg.prompt_preset_id,
        adult_canon_en: cfg.adult_canon_en,
        chapter_prepass: cfg.chapter_prepass,
        name_lock: cfg.name_lock,
        fast_dict_enabled: cfg.fast_dict_enabled,
        jmnedict_enabled: cfg.jmnedict_enabled,
        fast_dict_stats: miko_translator::builtin_fast_dict().stats(),
        jmnedict_stats: miko_translator::builtin_jmnedict_db().stats(),
        qa_linter_mode: cfg.qa_linter_mode,
        lookahead_lines: cfg.lookahead_lines,
        canon_version: miko_translator::builtin_canon_en().version.clone(),
        canon_entries_count: miko_translator::builtin_canon_en().entries.len(),
        default_system_prompt: DEFAULT_SYSTEM_STYLE_PROMPT,
        default_anti_censorship_prompt: DEFAULT_ANTI_CENSORSHIP_PREAMBLE,
        preflight_nsfw_split: cfg.preflight_nsfw_split,
        cloud_only_no_local_fallback: cfg.cloud_only_no_local_fallback,
        cloud_fallback_model: cfg.cloud_fallback_model,
        ultra_proofread_mode: cfg.ultra_proofread_mode,
        local_num_ctx: cfg.local_num_ctx,
        llamacpp_reserve_mib: cfg.llamacpp_reserve_mib,
        llamacpp_n_cpu_moe: cfg.llamacpp_n_cpu_moe,
        comfyui_enabled: cfg.comfyui_enabled && state.comfyui_adapter_enabled(),
        comfyui_host: cfg.comfyui_host,
        comfyui_port: cfg.comfyui_port,
        comfyui_checkpoint: cfg.comfyui_checkpoint,
        comfyui_profile_id: cfg.comfyui_profile_id,
        has_hf_token: !cfg.hf_token.trim().is_empty(),
        masked_hf_token: mask_api_key(Some(&cfg.hf_token)),
        ui_settings: cfg.ui_settings,
        glossary: global_glossary,
        glossary_count,
        supported_source_langs: if ocr_capabilities.japanese{vec!["auto","ja"]}else{vec![]},
        ocr_capabilities,
        default_target_lang: "en",
        supported_target_langs: ["en", "ru", "romaji"],
        easyocr_installed: false,
        ocr_engine_updated: true,
        inpaint_backend: "Rust Harmonic + Neural Seg (Phase 3)",
        font: first_font,
        available_fonts: fonts,
        font_status,
        folder_job: job,
        open_job_v1: true,
    })
}

#[derive(Debug, Deserialize, Default)]
struct ModelsQuery {
    refresh: Option<bool>,
}

async fn get_models(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ModelsQuery>,
) -> Json<Value> {
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let ollama_tags = state.translator.list_ollama_models().await;
    let gguf_models = state.translator.llamacpp().list_local_gguf_models();
    let mut models = build_ui_model_entries(&cfg, &ollama_tags, &gguf_models);

    let cloud_url = cfg.unsloth_url.trim().trim_end_matches('/').to_string();
    let mut unsloth_status = json!({
        "is_cloud": !cloud_url.is_empty(),
        "url": cloud_url,
        "detected_models": [],
        "error": Value::Null,
    });

    if q.refresh == Some(true) && !cloud_url.is_empty() {
        let endpoint = format!("{cloud_url}/models");
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(7))
            .connect_timeout(Duration::from_secs(5));
        if miko_core::security::is_loopback_http_url(&endpoint) {
            builder = builder.no_proxy();
        }
        let Ok(client) = builder.build() else {
            return Json(json!({"status":"error","detail":"Не удалось создать клиент API"}));
        };
        let mut req = client.get(&endpoint);
        if !cfg.unsloth_api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.unsloth_api_key.trim());
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(val) = resp.json::<Value>().await {
                    let mut det: Vec<String> = Vec::new();
                    if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                                let clean = id.trim();
                                let key = cfg.unsloth_api_key.trim();
                                if !clean.is_empty() && (key.is_empty() || !clean.contains(key)) {
                                    det.push(clean.to_string());
                                }
                            }
                        }
                    }
                    let mut existing: std::collections::HashSet<String> = models
                        .iter()
                        .filter_map(|m| m.get("id").and_then(|v| v.as_str()).map(str::to_string))
                        .collect();
                    for cid in &det {
                        let full_id = format!("unsloth::{cid}");
                        if existing.insert(full_id.clone()) {
                            models.push(json!({
                                "id": full_id,
                                "name": format!("☁️ [Cloud API] {cid}"),
                                "provider": "unsloth",
                                "installed": true,
                            }));
                        }
                    }
                    unsloth_status["detected_models"] = json!(det);
                }
            }
            Ok(resp) => {
                let code = resp.status().as_u16();
                // Gateways can reflect credentials or user data in error bodies.
                unsloth_status["error"] = json!(format!("HTTP {code}"));
            }
            Err(_) => {
                unsloth_status["error"] = json!("Нет ответа шлюза");
            }
        }
    }

    Json(json!({
        "status": "ok",
        "runtime": "rust",
        "active_model": cfg.selected_model,
        "unsloth_url": cfg.unsloth_url,
        "unsloth_status": unsloth_status,
        "models": models,
    }))
}

async fn get_folder_status(State(state): State<Arc<AppState>>) -> Json<FolderJobState> {
    let job = state
        .folder_job
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(job)
}

async fn stream_folder_status(
    State(state): State<Arc<AppState>>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let rx = state.folder_tx.subscribe();
    let stream = futures_util::stream::unfold(
        (state, rx, false),
        |(st, mut rx, sent_initial)| async move {
            if sent_initial {
                let is_active = st.folder_job.read().is_ok_and(|j| {
                    matches!(j.status.as_str(), "starting" | "running" | "stopping")
                });
                let wait = if is_active {
                    Duration::from_secs(1)
                } else {
                    Duration::from_secs(5)
                };
                let _ = tokio::time::timeout(wait, rx.changed()).await;
            }
            let snap = st
                .folder_job
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let data = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
            let ev = Event::default().event("status").data(data);
            Some((Ok(ev), (st, rx, true)))
        },
    );
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(5)))
}

#[derive(Debug, Deserialize)]
struct GlossaryQuery {
    folder_path: Option<String>,
}

async fn get_glossary(
    State(state): State<Arc<AppState>>,
    Query(q): Query<GlossaryQuery>,
) -> Response {
    if let Some(ref fp) = q.folder_path {
        if let Err(err) = reject_unc_path(Some(fp), "folder_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let global_list = state.db.load_glossary("global").unwrap_or_default();
    let folder_scope = q
        .folder_path
        .as_deref()
        .map(|s| format!("folder:{}", s.trim().to_ascii_lowercase()))
        .unwrap_or_default();
    let folder_list = if folder_scope.is_empty() {
        Vec::new()
    } else {
        state.db.load_glossary(&folder_scope).unwrap_or_default()
    };
    let (file_list, file_sources) = q
        .folder_path
        .as_deref()
        .map(|fp| {
            let dir = crate::folder_job::unwrap_source_folder(Path::new(fp.trim()));
            crate::translation::load_folder_glossary_files(&state, &dir)
        })
        .unwrap_or_default();
    let with_files = merge_glossaries(&global_list, &file_list);
    let merged = merge_glossaries(&with_files, &folder_list);
    Json(json!({
        "status": "ok",
        "global_glossary": global_list,
        "folder_glossary": folder_list,
        "file_glossary": file_list,
        "file_glossary_sources": file_sources,
        "merged_glossary": merged,
        "sakura_text": export_glossary_to_sakura_text(&merged),
        "tsv_text": export_glossary_to_tsv(&merged),
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct GlossarySavePayload {
    global_glossary: Option<Vec<GlossaryEntry>>,
    folder_glossary: Option<Vec<GlossaryEntry>>,
    folder_path: Option<String>,
    import_text: Option<String>,
    import_filename: Option<String>,
    import_scope: Option<String>,
    merge_import: Option<bool>,
}

async fn save_glossary(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<GlossarySavePayload>,
) -> Response {
    if let Some(ref fp) = payload.folder_path {
        if let Err(err) = reject_unc_path(Some(fp), "folder_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let mut imported_count = 0usize;
    if let Some(ref raw_import) = payload.import_text {
        let hint = payload.import_filename.as_deref().unwrap_or("");
        let parsed = miko_translator::parse_glossary_file_content(raw_import, hint);
        imported_count = parsed.len();
        if !parsed.is_empty() {
            let scope = payload
                .import_scope
                .as_deref()
                .unwrap_or("both")
                .trim()
                .to_ascii_lowercase();
            let merge_mode = payload.merge_import.unwrap_or(true);
            if scope == "global" || scope == "both" {
                let next_global = if merge_mode {
                    let cur = state.db.load_glossary("global").unwrap_or_default();
                    merge_glossaries(&cur, &parsed)
                } else {
                    parsed.clone()
                };
                if let Err(e) = state.db.replace_glossary("global", &next_global) {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"detail": e.to_string()})),
                    )
                        .into_response();
                }
                if let Ok(mut cfg) = state.config.write() {
                    cfg.glossary = next_global;
                    state.persist_config_if_enabled(&cfg);
                }
            }
            if (scope == "folder" || scope == "both") && payload.folder_path.is_some() {
                if let Some(ref fp) = payload.folder_path {
                    let db_scope = format!("folder:{}", fp.trim().to_ascii_lowercase());
                    let next_folder = if merge_mode {
                        let cur = state.db.load_glossary(&db_scope).unwrap_or_default();
                        merge_glossaries(&cur, &parsed)
                    } else {
                        parsed
                    };
                    if let Err(e) = state.db.replace_glossary(&db_scope, &next_folder) {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({"detail": e.to_string()})),
                        )
                            .into_response();
                    }
                }
            }
        }
    }
    if let Some(ref g) = payload.global_glossary {
        let norm = normalize_glossary_entries(g);
        if let Err(e) = state.db.replace_glossary("global", &norm) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": e.to_string()})),
            )
                .into_response();
        }
        if let Ok(mut cfg) = state.config.write() {
            cfg.glossary = norm;
            state.persist_config_if_enabled(&cfg);
        }
    }
    if let (Some(ref fg), Some(ref fp)) = (&payload.folder_glossary, &payload.folder_path) {
        let scope = format!("folder:{}", fp.trim().to_ascii_lowercase());
        let norm_f = normalize_glossary_entries(fg);
        if let Err(e) = state.db.replace_glossary(&scope, &norm_f) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": e.to_string()})),
            )
                .into_response();
        }
    }
    let global_list = state.db.load_glossary("global").unwrap_or_default();
    let folder_list = payload
        .folder_path
        .as_deref()
        .map(|fp| {
            let scope = format!("folder:{}", fp.trim().to_ascii_lowercase());
            state.db.load_glossary(&scope).unwrap_or_default()
        })
        .unwrap_or_default();
    let (file_list, file_sources) = payload
        .folder_path
        .as_deref()
        .map(|fp| {
            let dir = crate::folder_job::unwrap_source_folder(Path::new(fp.trim()));
            crate::translation::load_folder_glossary_files(&state, &dir)
        })
        .unwrap_or_default();
    let with_files = merge_glossaries(&global_list, &file_list);
    let merged = merge_glossaries(&with_files, &folder_list);
    Json(json!({
        "status": "ok",
        "imported_count": imported_count,
        "global_glossary": global_list,
        "folder_glossary": folder_list,
        "file_glossary": file_list,
        "file_glossary_sources": file_sources,
        "merged_glossary": merged,
        "sakura_text": export_glossary_to_sakura_text(&merged),
        "tsv_text": export_glossary_to_tsv(&merged),
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct SettingsPayload {
    model: Option<String>,
    selected_model: Option<String>,
    unsloth_url: Option<String>,
    unsloth_api_key: Option<String>,
    clear_api_key: Option<bool>,
    pipeline_mode: Option<String>,
    translation_profile: Option<String>,
    use_image_context: Option<bool>,
    local_fallback_model_multilang: Option<String>,
    anti_censorship_prompt: Option<bool>,
    anti_censorship_custom_prompt: Option<String>,
    custom_system_prompt: Option<String>,
    custom_context_prompt: Option<String>,
    prompt_preset_id: Option<String>,
    adult_canon_en: Option<bool>,
    chapter_prepass: Option<bool>,
    name_lock: Option<bool>,
    fast_dict_enabled: Option<bool>,
    jmnedict_enabled: Option<bool>,
    qa_linter_mode: Option<String>,
    lookahead_lines: Option<u32>,
    preflight_nsfw_split: Option<bool>,
    cloud_only_no_local_fallback: Option<bool>,
    cloud_fallback_model: Option<String>,
    ultra_proofread_mode: Option<String>,
    local_num_ctx: Option<u32>,
    llamacpp_reserve_mib: Option<u32>,
    llamacpp_n_cpu_moe: Option<u32>,
    comfyui_enabled: Option<bool>,
    comfyui_host: Option<String>,
    comfyui_port: Option<u16>,
    comfyui_checkpoint: Option<String>,
    comfyui_profile_id: Option<String>,
    hf_token: Option<String>,
    clear_hf_token: Option<bool>,
    text_filter_mode: Option<String>,
    skip_sighs: Option<bool>,
    skip_sfx: Option<bool>,
    detect_free_text: Option<bool>,
    min_text_length: Option<u32>,
    min_font_size: Option<u32>,
    max_font_size: Option<u32>,
    font_scale_pct: Option<u32>,
    default_font: Option<String>,
    uppercase: Option<bool>,
    overflow_mode: Option<String>,
    batch_pages: Option<u32>,
    auto_save_web_pages: Option<bool>,
    auto_export_chapter_book: Option<bool>,
    auto_story_after_translation: Option<bool>,
    auto_story_types: Option<Vec<String>>,
    web_save_dir: Option<String>,
    ui_settings: Option<Value>,
}

async fn update_settings(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SettingsPayload>,
) -> Response {
    if let Some(ref sd) = payload.web_save_dir {
        if let Err(err) = reject_unc_path(Some(sd), "web_save_dir") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Some(ref qm) = payload.qa_linter_mode {
        let m = qm.trim().to_ascii_lowercase();
        if !matches!(m.as_str(), "off" | "fix" | "fix_and_retry") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": "Неизвестный режим автопроверки перевода (допустимо: Выключена [off], Исправлять опечатки [fix] или Исправлять и перепереводить [fix_and_retry])"})),
            )
                .into_response();
        }
    }
    let mut stored = state.config.write().unwrap_or_else(|e| e.into_inner());
    let mut cfg = stored.clone();
    if let Err(detail) = cfg.update_provider(
        payload.unsloth_url.as_deref(),
        payload.unsloth_api_key.as_deref(),
        payload.clear_api_key == Some(true),
    ) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": detail }))).into_response();
    }
    if let Some(m) = payload.selected_model.or(payload.model) {
        if !m.trim().is_empty() {
            cfg.selected_model = m.trim().to_string();
        }
    }
    if let Some(pm) = payload.pipeline_mode {
        cfg.pipeline_mode = pm;
    }
    if let Some(tp) = payload.translation_profile {
        cfg.translation_profile = tp;
    }
    if let Some(v) = payload.use_image_context {
        cfg.use_image_context = v;
    }
    if let Some(fb) = payload.local_fallback_model_multilang {
        if !fb.trim().is_empty() {
            cfg.local_fallback_model_multilang = fb.trim().to_string();
        }
    }
    if let Some(v) = payload.anti_censorship_prompt {
        cfg.anti_censorship_prompt = v;
    }
    if let Some(v) = payload.anti_censorship_custom_prompt {
        cfg.anti_censorship_custom_prompt = v;
    }
    if let Some(v) = payload.custom_system_prompt {
        cfg.custom_system_prompt = v;
    }
    if let Some(v) = payload.custom_context_prompt {
        cfg.custom_context_prompt = v;
    }
    if let Some(v) = payload.prompt_preset_id {
        if !v.trim().is_empty() {
            cfg.prompt_preset_id = v.trim().to_string();
        }
    }
    if let Some(v) = payload.adult_canon_en {
        cfg.adult_canon_en = v;
    }
    if let Some(v) = payload.chapter_prepass {
        cfg.chapter_prepass = v;
    }
    if let Some(v) = payload.name_lock {
        cfg.name_lock = v;
    }
    if let Some(v) = payload.fast_dict_enabled {
        cfg.fast_dict_enabled = v;
    }
    if let Some(v) = payload.jmnedict_enabled {
        cfg.jmnedict_enabled = v;
    }
    if let Some(v) = payload.qa_linter_mode {
        cfg.qa_linter_mode = v.trim().to_ascii_lowercase();
    }
    if let Some(v) = payload.lookahead_lines {
        cfg.lookahead_lines = v.clamp(0, 8);
    }
    if let Some(v) = payload.preflight_nsfw_split {
        cfg.preflight_nsfw_split = v;
    }
    if let Some(v) = payload.cloud_only_no_local_fallback {
        cfg.cloud_only_no_local_fallback = v;
    }
    if let Some(v) = payload.cloud_fallback_model {
        cfg.cloud_fallback_model = v;
    }
    if let Some(v) = payload.ultra_proofread_mode {
        cfg.ultra_proofread_mode = v;
    }
    if let Some(v) = payload.llamacpp_reserve_mib {
        cfg.llamacpp_reserve_mib = v.clamp(1024, 8192);
    }
    if let Some(v) = payload.local_num_ctx {
        cfg.local_num_ctx = v.clamp(1024, 32768);
    }
    if let Some(v) = payload.llamacpp_n_cpu_moe {
        cfg.llamacpp_n_cpu_moe = v.clamp(0, 128);
    }
    if payload.comfyui_enabled.is_some()
        || payload.comfyui_host.is_some()
        || payload.comfyui_port.is_some()
    {
        let next_h = payload.comfyui_host.as_deref().unwrap_or(&cfg.comfyui_host);
        let next_p = payload.comfyui_port.unwrap_or(cfg.comfyui_port);
        match miko_core::validate_comfyui_endpoint(next_h, next_p) {
            Ok((nh, np)) => {
                cfg.comfyui_host = nh;
                cfg.comfyui_port = np;
                if let Some(en) = payload.comfyui_enabled {
                    cfg.comfyui_enabled = en;
                }
            }
            Err(err) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": err }))).into_response();
            }
        }
    }
    if let Some(ref ck) = payload.comfyui_checkpoint {
        match miko_core::validate_comfyui_checkpoint_id(ck) {
            Ok(clean) => cfg.comfyui_checkpoint = clean,
            Err(err) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": err }))).into_response();
            }
        }
    }
    if let Some(ref pr) = payload.comfyui_profile_id {
        if pr.trim() == "sdxl_inpaint_v1" {
            cfg.comfyui_profile_id = "sdxl_inpaint_v1".into();
        }
    }
    if payload.clear_hf_token == Some(true) {
        cfg.hf_token.clear();
    } else if let Some(tok) = payload.hf_token {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            cfg.hf_token = trimmed.to_string();
        }
    }
    if let Some(tfm) = payload.text_filter_mode {
        cfg.text_filter_mode = tfm;
    }
    if let Some(v) = payload.skip_sighs {
        cfg.skip_sighs = v;
    }
    if let Some(v) = payload.skip_sfx {
        cfg.skip_sfx = v;
    }
    if let Some(v) = payload.detect_free_text {
        cfg.detect_free_text = v;
    }
    if let Some(v) = payload.min_text_length {
        cfg.min_text_length = v.clamp(1, 50);
    }
    if let Some(v) = payload.min_font_size {
        cfg.min_font_size = v.clamp(6, 200);
    }
    if let Some(v) = payload.max_font_size {
        cfg.max_font_size = v.clamp(8, 300);
    }
    if let Some(v) = payload.font_scale_pct {
        cfg.font_scale_pct = v.clamp(65, 160);
    }
    if let Some(df) = payload.default_font {
        cfg.default_font = df.trim().to_string();
    }
    if let Some(v) = payload.uppercase {
        cfg.uppercase = v;
    }
    if let Some(v) = payload.overflow_mode {
        cfg.overflow_mode = v;
    }
    if let Some(v) = payload.batch_pages {
        cfg.batch_pages = AppConfig::batch_size(v);
    }
    if let Some(v) = payload.auto_save_web_pages {
        cfg.auto_save_web_pages = v;
    }
    if let Some(v) = payload.auto_export_chapter_book {
        cfg.auto_export_chapter_book = v;
    }
    if let Some(v) = payload.auto_story_after_translation {
        cfg.auto_story_after_translation = v;
    }
    if let Some(types) = payload.auto_story_types {
        cfg.auto_story_types = types
            .into_iter()
            .map(|item| item.trim().to_ascii_lowercase())
            .filter(|item| {
                matches!(
                    item.as_str(),
                    "annotation"
                        | "synopsis"
                        | "retelling"
                        | "novelization"
                        | "characters"
                        | "timeline"
                        | "tags"
                        | "motives"
                        | "script"
                )
            })
            .take(9)
            .collect();
    }
    if let Some(v) = payload.web_save_dir {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            cfg.web_save_dir = trimmed.to_string();
            let p = PathBuf::from(trimmed);
            if p.exists() {
                let _ = state.allowed_roots.register_root(&p);
            }
        }
    }
    if let Some(ui) = payload.ui_settings {
        if ui.is_object() {
            cfg.ui_settings = ui;
        }
    }

    if state.persist_config && cfg.save_to_config_json(&state.base_dir).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail":"Настройки не сохранены. Проверьте доступ к config.json."})),
        )
            .into_response();
    }
    state
        .translator
        .set_local_runtime_options(cfg.local_num_ctx, cfg.llamacpp_n_cpu_moe);
    state
        .translator
        .llamacpp()
        .set_reserve_mib(cfg.llamacpp_reserve_mib);
    *stored = cfg;
    let cfg = &*stored;

    Json(json!({
        "status": "ok",
        "selected_model": cfg.selected_model,
        "unsloth_url": cfg.unsloth_url,
        "local_fallback_model_multilang": cfg.local_fallback_model_multilang,
        "pipeline_mode": cfg.pipeline_mode,
        "translation_profile": cfg.translation_profile,
        "batch_pages": cfg.batch_pages,
        "default_font": cfg.default_font,
        "font_scale_pct": cfg.font_scale_pct,
        "uppercase": cfg.uppercase,
        "anti_censorship_prompt": cfg.anti_censorship_prompt,
        "anti_censorship_custom_prompt": cfg.anti_censorship_custom_prompt,
        "custom_system_prompt": cfg.custom_system_prompt,
        "custom_context_prompt": cfg.custom_context_prompt,
        "prompt_preset_id": cfg.prompt_preset_id,
        "adult_canon_en": cfg.adult_canon_en,
        "chapter_prepass": cfg.chapter_prepass,
        "name_lock": cfg.name_lock,
        "fast_dict_enabled": cfg.fast_dict_enabled,
        "jmnedict_enabled": cfg.jmnedict_enabled,
        "qa_linter_mode": cfg.qa_linter_mode,
        "lookahead_lines": cfg.lookahead_lines,
        "has_unsloth_key": !cfg.unsloth_api_key.trim().is_empty(),
        "masked_api_key": mask_api_key(Some(&cfg.unsloth_api_key)),
        "local_num_ctx": cfg.local_num_ctx,
        "llamacpp_reserve_mib": cfg.llamacpp_reserve_mib,
        "llamacpp_n_cpu_moe": cfg.llamacpp_n_cpu_moe,
        "comfyui_enabled": cfg.comfyui_enabled && state.comfyui_adapter_enabled(),
        "comfyui_host": cfg.comfyui_host,
        "comfyui_port": cfg.comfyui_port,
        "comfyui_checkpoint": cfg.comfyui_checkpoint,
        "comfyui_profile_id": cfg.comfyui_profile_id,
        "has_hf_token": !cfg.hf_token.trim().is_empty(),
        "masked_hf_token": mask_api_key(Some(&cfg.hf_token)),
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct PromptPreviewPayload {
    target_lang: Option<String>,
    anti_censorship_prompt: Option<bool>,
    anti_censorship_custom_prompt: Option<String>,
    custom_system_prompt: Option<String>,
    custom_context_prompt: Option<String>,
    adult_canon_en: Option<bool>,
    folder_path: Option<String>,
    sample_lines: Option<Vec<String>>,
}

async fn post_prompt_preview(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<PromptPreviewPayload>,
) -> Response {
    if let Some(ref fp) = payload.folder_path {
        if let Err(err) = reject_unc_path(Some(fp), "folder_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let global_g = state
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let folder_g = payload
        .folder_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|fp| {
            let src_dir = folder_job::unwrap_source_folder(Path::new(fp.trim()));
            state
                .db
                .load_glossary(&format!(
                    "folder:{}",
                    src_dir.to_string_lossy().trim().to_ascii_lowercase()
                ))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let mut merged = merge_glossaries(&global_g, &folder_g);

    let t_lang = payload.target_lang.unwrap_or_else(|| "ru".to_string());
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let prompt_cfg = PromptConfig {
        anti_censorship: payload
            .anti_censorship_prompt
            .unwrap_or(cfg.anti_censorship_prompt),
        anti_censorship_custom_prompt: payload
            .anti_censorship_custom_prompt
            .unwrap_or(cfg.anti_censorship_custom_prompt),
        custom_system_prompt: payload
            .custom_system_prompt
            .unwrap_or(cfg.custom_system_prompt),
        custom_context_prompt: payload
            .custom_context_prompt
            .unwrap_or(cfg.custom_context_prompt),
        adult_canon_en: payload.adult_canon_en.unwrap_or(cfg.adult_canon_en),
        canon_overrides,
        ..Default::default()
    };

    let raw_samples = payload.sample_lines.unwrap_or_default();
    let items: Vec<(String, String, Option<usize>)> = if raw_samples.is_empty() {
        let demo_name = merged.first().map(|g| g.src.as_str()).unwrap_or("先輩");
        vec![
            (
                "0".to_string(),
                format!("{demo_name}… まさか本気で言ってるの！？"),
                Some(46),
            ),
            (
                "1".to_string(),
                "ああ… もう誰にも邪魔はさせない。".to_string(),
                Some(52),
            ),
        ]
    } else {
        raw_samples
            .into_iter()
            .take(6)
            .enumerate()
            .map(|(i, s)| (i.to_string(), s, Some(48)))
            .collect()
    };

    if merged.is_empty() {
        merged.push(GlossaryEntry {
            src: "先輩".to_string(),
            dst: if t_lang.eq_ignore_ascii_case("en") {
                "Senpai".to_string()
            } else {
                "Сэмпай".to_string()
            },
            note: "пример из глоссария".to_string(),
        });
    }

    let sample_ctx = vec![if t_lang.eq_ignore_ascii_case("en") {
        "待ってくれ！ => Hold on!".to_string()
    } else {
        "待ってくれ！ => Постой!".to_string()
    }];

    let (sys_p, user_p) =
        build_translation_prompts_with_config(&t_lang, &items, &merged, &sample_ctx, &prompt_cfg);
    let sample_key = compute_translation_cache_key_with_prompts(
        &items[0].1,
        &t_lang,
        &cfg.selected_model,
        &merged,
        &prompt_cfg,
    );

    Json(json!({
        "status": "ok",
        "system_prompt": sys_p,
        "user_prompt": user_p,
        "cache_key_sample": sample_key,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct TestPromptPayload {
    text: String,
    target_lang: Option<String>,
    model: Option<String>,
    anti_censorship_prompt: Option<bool>,
    anti_censorship_custom_prompt: Option<String>,
    custom_system_prompt: Option<String>,
    custom_context_prompt: Option<String>,
    adult_canon_en: Option<bool>,
    folder_path: Option<String>,
}

async fn post_test_prompt(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TestPromptPayload>,
) -> Response {
    if let Some(ref fp) = payload.folder_path {
        if let Err(err) = reject_unc_path(Some(fp), "folder_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let src_text = payload.text.trim().to_string();
    if src_text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Введите тестовую фразу для проверки промпта"})),
        )
            .into_response();
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .translation_snapshot();
    let global_g = state
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let folder_g = payload
        .folder_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|fp| {
            let src_dir = folder_job::unwrap_source_folder(Path::new(fp.trim()));
            state
                .db
                .load_glossary(&format!(
                    "folder:{}",
                    src_dir.to_string_lossy().trim().to_ascii_lowercase()
                ))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let merged = merge_glossaries(&global_g, &folder_g);

    let t_lang = payload.target_lang.unwrap_or_else(|| "ru".to_string());
    let model = payload
        .model
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let prompt_cfg = PromptConfig {
        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
        anti_censorship: payload
            .anti_censorship_prompt
            .unwrap_or(cfg.anti_censorship_prompt),
        anti_censorship_custom_prompt: payload
            .anti_censorship_custom_prompt
            .unwrap_or_else(|| cfg.anti_censorship_custom_prompt.clone()),
        custom_system_prompt: payload
            .custom_system_prompt
            .unwrap_or_else(|| cfg.custom_system_prompt.clone()),
        custom_context_prompt: payload
            .custom_context_prompt
            .unwrap_or_else(|| cfg.custom_context_prompt.clone()),
        adult_canon_en: payload.adult_canon_en.unwrap_or(cfg.adult_canon_en),
        canon_overrides,
        ..Default::default()
    };

    let preview_items = vec![("0".to_string(), src_text.clone(), Some(58))];
    let (sys_p, user_p) =
        build_translation_prompts_with_config(&t_lang, &preview_items, &merged, &[], &prompt_cfg);

    match state
        .translator
        .translate_single_text_with_prompts(
            &src_text,
            &t_lang,
            &model,
            &cfg.local_fallback_model_multilang,
            cfg.cloud_only_no_local_fallback,
            &cfg.unsloth_url,
            &cfg.unsloth_api_key,
            &merged,
            &prompt_cfg,
            false,
            None,
        )
        .await
    {
        Ok((translated, batch_res)) => Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": batch_res.active_model,
            "detected_lang": batch_res.detected_lang,
            "elapsed_ms": batch_res.elapsed_ms,
            "censored_fallback": batch_res.censored_fallback,
            "system_prompt": sys_p,
            "user_prompt": user_p,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "detail": e.to_string(),
                "system_prompt": sys_p,
                "user_prompt": user_p,
            })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ModelStackPayload {
    action: Option<String>,
    preset_id: Option<String>,
    stack: Option<Value>,
}

async fn get_model_stack(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(json!({
        "status": "ok",
        "active_model": cfg.selected_model,
        "default_model_stack": {
            "translation_model": cfg.selected_model,
            "fallback_model": cfg.local_fallback_model_multilang,
            "pipeline_mode": cfg.pipeline_mode,
            "translation_profile": cfg.translation_profile,
        },
        "built_in_presets": [],
        "saved_model_stacks": [],
    }))
}

async fn post_model_stack(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ModelStackPayload>,
) -> Json<Value> {
    let mut cfg = state.config.write().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = payload.stack.as_ref().and_then(|v| v.as_object()) {
        if let Some(tm) = st.get("translation_model").and_then(|v| v.as_str()) {
            if !tm.trim().is_empty() {
                cfg.selected_model = tm.trim().to_string();
            }
        }
        if let Some(fb) = st.get("fallback_model").and_then(|v| v.as_str()) {
            if !fb.trim().is_empty() {
                cfg.local_fallback_model_multilang = fb.trim().to_string();
            }
        }
        if let Some(pm) = st.get("pipeline_mode").and_then(|v| v.as_str()) {
            cfg.pipeline_mode = pm.trim().to_string();
        }
        if let Some(tp) = st.get("translation_profile").and_then(|v| v.as_str()) {
            cfg.translation_profile = tp.trim().to_string();
        }
    } else if let Some(pid) = payload.preset_id.as_deref() {
        if pid.contains("flash") || pid == "cloud_fast" {
            cfg.selected_model = "unsloth::deepseek-v4-flash".to_string();
        }
    }
    let _ = payload.action;
    state.persist_config_if_enabled(&cfg);
    let applied = json!({
        "translation_model": cfg.selected_model,
        "fallback_model": cfg.local_fallback_model_multilang,
        "pipeline_mode": cfg.pipeline_mode,
        "translation_profile": cfg.translation_profile,
    });
    Json(json!({
        "status": "ok",
        "active_model": cfg.selected_model,
        "applied_stack": applied,
        "default_model_stack": applied,
    }))
}

async fn get_diagnostics(State(state): State<Arc<AppState>>) -> Json<Value> {
    let metrics = state.db.metrics().unwrap_or_default();
    let inv = state.get_ort_inventory();
    Json(json!({
        "status": "ok",
        "runtime": "rust",
        "version": APP_VERSION_RS,
        "startup_ms": state.startup_ms,
        "uptime_ms": state.started_at.elapsed().as_millis(),
        "fonts_count": state.get_available_fonts().len(),
        "onnx_ready_count": verification::ready_count(&state.base_dir),
        "onnx_models": inv.models,
        "device": state.translator.llamacpp().device_status(),
        "cuda_ep_compiled": inv.cuda_ep_compiled,
        "directml_ep_compiled": inv.directml_ep_compiled,
        "sqlite": {
            "translation_cache_rows": metrics.translation_cache_rows,
            "glossary_rows": metrics.glossary_rows,
            "page_state_rows": metrics.page_state_rows,
            "canon_override_rows": metrics.canon_override_rows,
        }
    }))
}

#[derive(Debug, Deserialize)]
struct CanonSavePayload {
    #[serde(default)]
    overrides: Vec<CanonOverride>,
}

async fn get_canon_en(State(state): State<Arc<AppState>>) -> Json<Value> {
    let base = miko_translator::builtin_canon_en();
    let overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let merged = miko_translator::merge_overrides(base, &overrides);
    let builtin_list: Vec<CanonOverride> = base
        .entries
        .iter()
        .map(miko_translator::canon_entry_to_override)
        .collect();
    Json(json!({
        "status": "ok",
        "version": merged.version,
        "builtin_version": base.version,
        "builtin": builtin_list,
        "overrides": overrides,
        "merged_count": merged.entries.len(),
    }))
}

async fn post_canon_en(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CanonSavePayload>,
) -> Response {
    for ov in &payload.overrides {
        if let Err(err_msg) = miko_translator::validate_canon_override(ov) {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": err_msg }))).into_response();
        }
    }
    if let Err(e) = state.db.replace_canon_overrides("en", &payload.overrides) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response();
    }
    let base = miko_translator::builtin_canon_en();
    let saved = state.db.load_canon_overrides("en").unwrap_or_default();
    let merged = miko_translator::merge_overrides(base, &saved);
    Json(json!({
        "status": "ok",
        "version": merged.version,
        "overrides": saved,
        "merged_count": merged.entries.len(),
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ChapterAnalysisQuery {
    folder_path: String,
    target_lang: Option<String>,
}

async fn get_chapter_analysis(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ChapterAnalysisQuery>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&q.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": err.to_string() })),
        )
            .into_response();
    }
    let source_dir = folder_job::unwrap_source_folder(Path::new(q.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Папка вне разрешённых директорий" })),
        )
            .into_response();
    }
    let t_lang = q.target_lang.unwrap_or_else(|| "en".to_string());
    let output_dir = folder_job::output_dir_for_folder(&source_dir, &t_lang);
    let manifest = folder_job::load_manifest(&output_dir);

    let mut all_blocks: Vec<TextBlock> = Vec::new();
    if let Some(pre_obj) = manifest.get("ocr_prepass").and_then(|v| v.as_object()) {
        let mut keys: Vec<&String> = pre_obj.keys().collect();
        keys.sort_by(|a, b| folder_job::natural_cmp(a, b));
        for k in keys {
            if let Some(arr) = pre_obj[k].get("blocks").and_then(|v| v.as_array()) {
                if let Ok(parsed) =
                    serde_json::from_value::<Vec<TextBlock>>(Value::Array(arr.clone()))
                {
                    all_blocks.extend(parsed);
                }
            }
        }
    }
    if all_blocks.is_empty() {
        if let Some(pages_obj) = manifest.get("pages").and_then(|v| v.as_object()) {
            let mut keys: Vec<&String> = pages_obj.keys().collect();
            keys.sort_by(|a, b| folder_job::natural_cmp(a, b));
            for k in keys {
                if let Some(arr) = pages_obj[k].get("blocks").and_then(|v| v.as_array()) {
                    if let Ok(parsed) =
                        serde_json::from_value::<Vec<TextBlock>>(Value::Array(arr.clone()))
                    {
                        all_blocks.extend(parsed);
                    }
                }
            }
        }
    }

    let series_hint = miko_translator::extract_series_hint_from_path(&source_dir);
    let overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let canon_db =
        miko_translator::merge_overrides(miko_translator::builtin_canon_en(), &overrides);
    let mut analysis = miko_translator::ChapterAnalysis::build(
        &all_blocks,
        series_hint.as_deref(),
        &canon_db,
        miko_translator::builtin_fandom_db(),
    );
    if let Some(saved_lock) = manifest
        .get("name_lock")
        .cloned()
        .and_then(|v| serde_json::from_value::<Vec<GlossaryEntry>>(v).ok())
    {
        if !saved_lock.is_empty() {
            analysis.name_lock = saved_lock;
        }
    }
    let brief = analysis.chapter_brief(600);

    Json(json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "chapter_brief": brief,
        "analysis": analysis,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct OcrRustPayload {
    image_path: String,
    detect_free_text: Option<bool>,
    text_filter_mode: Option<String>,
    #[serde(flatten)]
    source: miko_ocr::SourceOptions,
    skip_sfx: Option<bool>,
    skip_sighs: Option<bool>,
    min_text_length: Option<usize>,
}

async fn run_ocr_rust(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<OcrRustPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.image_path), "image_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let img_p = Path::new(payload.image_path.trim());
    if !img_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Файл изображения не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(img_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь вне разрешённых директорий"})),
        )
            .into_response();
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let opts = OcrOptions {
        detect_free_text: payload.detect_free_text.unwrap_or(cfg.detect_free_text),
        text_filter_mode: payload
            .text_filter_mode
            .unwrap_or_else(|| cfg.text_filter_mode.clone()),
        min_text_length: payload
            .min_text_length
            .unwrap_or((cfg.min_text_length as usize).max(1)),
        rtl: payload.source.resolve().rtl,
        skip_sfx: payload.skip_sfx.unwrap_or(cfg.skip_sfx),
        skip_sighs: payload.skip_sighs.unwrap_or(cfg.skip_sighs),
        ..Default::default()
    };
    let img_owned = img_p.to_path_buf();
    let st_clone = state.clone();

    let res = tokio::task::spawn_blocking(move || {
        st_clone.with_ocr_engine("Студия · OCR", move |eng| {
            eng.process_image_path(&img_owned, &opts)
                .map_err(|e| e.to_string())
        })
    })
    .await;

    match res {
        Ok(Ok(page)) => Json(json!({
            "status": "ok",
            "runtime": "rust",
            "width": page.width,
            "height": page.height,
            "timings": page.timings,
            "ocr": payload.source.resolve(),
            "blocks": page.blocks,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct CleanRustPayload {
    image_path: String,
    blocks: Option<Vec<TextBlock>>,
    out_path: Option<String>,
    dilate_size: Option<u8>,
    use_neural_segmenter: Option<bool>,
    use_cache: Option<bool>,
}

async fn run_clean_rust(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CleanRustPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.image_path), "image_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if let Some(ref op) = payload.out_path {
        if let Err(err) = reject_unc_path(Some(op), "out_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let img_p = Path::new(payload.image_path.trim());
    if !img_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Файл изображения не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(img_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь вне разрешённых директорий"})),
        )
            .into_response();
    }
    if let Some(ref op) = payload.out_path {
        let out_p = Path::new(op.trim());
        let check_target = out_p
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(out_p);
        if !state.allowed_roots.is_within_allowed_roots(check_target) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail": "Выходной путь вне разрешённых директорий"})),
            )
                .into_response();
        }
    }

    let img_owned = img_p.to_path_buf();
    let out_owned = payload.out_path.as_ref().map(|s| PathBuf::from(s.trim()));
    let supplied_blocks = payload.blocks;
    let opts = CleanOptions {
        dilate_size: payload.dilate_size.unwrap_or(9).clamp(1, 28),
        use_neural_segmenter: payload.use_neural_segmenter.unwrap_or(true),
        use_cache: payload.use_cache.unwrap_or(true),
        ..Default::default()
    };
    let st_clone = state.clone();

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let rgb = image::open(&img_owned)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let mtime = std::fs::metadata(&img_owned)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let blocks = match supplied_blocks {
            Some(b) if !b.is_empty() => b,
            _ => {
                let rgb_ocr = rgb.clone();
                st_clone.with_ocr_engine("Студия · OCR", move |eng| {
                    eng.process_rgb_image(&rgb_ocr, &OcrOptions::default())
                        .map(|r| r.blocks)
                        .map_err(|e| e.to_string())
                })?
            }
        };

        let src_str = img_owned.to_string_lossy().to_string();
        let mut clean_opts = opts;
        clean_opts.shrink_cuda_arena = true;
        let blocks_for_clean = blocks.clone();
        let clean_res =
            st_clone.with_cleaner_engine("Студия · очистка", move |eng| {
                eng.clean_image(&rgb, &blocks_for_clean, &clean_opts, Some(&src_str), mtime)
                    .map_err(|e| e.to_string())
            })?;

        if let Some(ref op) = out_owned {
            clean_res
                .cleaned
                .save(op)
                .map_err(|e| format!("Ошибка сохранения результата: {e}"))?;
        }

        Ok(json!({
            "status": "ok",
            "runtime": "rust",
            "width": clean_res.cleaned.width(),
            "height": clean_res.cleaned.height(),
            "blocks_cleaned": clean_res.blocks_cleaned,
            "mask_nonzero": clean_res.mask_nonzero,
            "timings": clean_res.timings,
            "out_path": out_owned.map(|p| p.to_string_lossy().to_string()),
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

async fn shutdown_server(State(state): State<Arc<AppState>>) -> Json<Value> {
    state.shutdown_notify.notify_waiters();
    Json(json!({"status": "shutting_down"}))
}

#[derive(Debug, Deserialize)]
struct CreateOpenJobPayload {
    folder_path: String,
    #[serde(default)]
    target_lang: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    request_id: Option<String>,
}

const OPEN_JOB_TTL: Duration = Duration::from_secs(600);

fn normalize_open_job_lang(raw: Option<&str>) -> String {
    match raw.unwrap_or("ru").trim().to_ascii_lowercase().as_str() {
        "en" => "en".to_string(),
        "romaji" => "romaji".to_string(),
        _ => "ru".to_string(),
    }
}

fn is_valid_open_job_token(token: &str) -> bool {
    let len = token.len();
    (32..=128).contains(&len)
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

async fn create_open_job(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CreateOpenJobPayload>,
) -> Response {
    let cleaned = payload
        .folder_path
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim();
    if cleaned.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Не указан путь к папке с мангой"})),
        )
            .into_response();
    }
    if let Err(err) = reject_unc_path(Some(cleaned), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let mut raw_dir = PathBuf::from(cleaned);
    if raw_dir.is_file() {
        if let Some(parent) = raw_dir.parent() {
            raw_dir = parent.to_path_buf();
        }
    }
    let src_dir = folder_job::unwrap_source_folder(&raw_dir);
    if !src_dir.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": format!("Папка не найдена: {}", src_dir.display())})),
        )
            .into_response();
    }
    if let Err(err) = state.allowed_roots.register_root(&src_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if raw_dir != src_dir && raw_dir.is_dir() {
        let _ = state.allowed_roots.register_root(&raw_dir);
    }

    let mut rand_bytes = [0u8; 24];
    if let Err(err) = getrandom::fill(&mut rand_bytes) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": format!("Не удалось сгенерировать токен: {err}")})),
        )
            .into_response();
    }
    let token = hex::encode(rand_bytes);
    let target_lang = normalize_open_job_lang(payload.target_lang.as_deref());
    let revision = payload.revision.unwrap_or_default().trim().to_string();
    let request_id = payload.request_id.unwrap_or_default().trim().to_string();

    if let Ok(mut guard) = state.open_jobs.lock() {
        guard.retain(|_, rec| rec.created_at.elapsed() <= OPEN_JOB_TTL);
        if guard.len() >= 64 {
            if let Some(oldest_key) = guard
                .iter()
                .min_by_key(|(_, rec)| rec.created_at)
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(
            token.clone(),
            OpenJobRecord {
                source_dir: src_dir,
                target_lang,
                revision,
                request_id: request_id.clone(),
                status: "pending".to_string(),
                created_at: Instant::now(),
            },
        );
    }

    Json(json!({
        "status": "created",
        "single_use": true,
        "token": token,
        "request_id": request_id,
    }))
    .into_response()
}

async fn get_open_job_status(
    State(state): State<Arc<AppState>>,
    AxumPath(token): AxumPath<String>,
) -> Response {
    if !is_valid_open_job_token(&token) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Недопустимый токен открытия"})),
        )
            .into_response();
    }
    let record = match state.open_jobs.lock() {
        Ok(mut guard) => {
            guard.retain(|_, rec| rec.created_at.elapsed() <= OPEN_JOB_TTL);
            guard.get(&token).cloned()
        }
        Err(_) => None,
    };
    let Some(rec) = record else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Токен открытия не найден или истёк"})),
        )
            .into_response();
    };
    Json(json!({
        "status": rec.status,
        "request_id": rec.request_id,
        "target_lang": rec.target_lang,
        "revision": rec.revision,
        "source_dir": rec.source_dir.to_string_lossy(),
    }))
    .into_response()
}

async fn consume_open_job(
    State(state): State<Arc<AppState>>,
    AxumPath(token): AxumPath<String>,
) -> Response {
    if !is_valid_open_job_token(&token) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Недопустимый токен открытия"})),
        )
            .into_response();
    }
    let consumed = match state.open_jobs.lock() {
        Ok(mut guard) => {
            guard.retain(|_, rec| rec.created_at.elapsed() <= OPEN_JOB_TTL);
            match guard.get_mut(&token) {
                None => Err((StatusCode::NOT_FOUND, "Ссылка открытия устарела или не найдена")),
                Some(rec) if rec.status != "pending" => {
                    Err((StatusCode::GONE, "Ссылка открытия уже использована"))
                }
                Some(rec) => {
                    rec.status = "opened".to_string();
                    Ok((rec.source_dir.clone(), rec.target_lang.clone()))
                }
            }
        }
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, "Внутренняя ошибка состояния")),
    };
    let (source_dir, target_lang) = match consumed {
        Ok(pair) => pair,
        Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
    };
    if let Err(err) = state.allowed_roots.register_root(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    Json(folder_index::inspect_folder(
        &state,
        &source_dir,
        &target_lang,
        true,
    ))
    .into_response()
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(serve_ui))
        .route(
            "/ai/session",
            post(ai::session).layer(axum::extract::DefaultBodyLimit::max(64)),
        )
        .route(
            "/ai/capabilities",
            post(ai::capabilities).layer(axum::extract::DefaultBodyLimit::max(64)),
        )
        .route(
            "/ai/reconcile",
            post(ai::reconcile).layer(axum::extract::DefaultBodyLimit::max(64)),
        )
        .route(
            "/ai/reading/open",
            post(ai::reading::open).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/reading/check",
            post(ai::reading::check).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/start",
            post(ai::chat::start).layer(axum::extract::DefaultBodyLimit::max(32 * 1024)),
        )
        .route(
            "/ai/chat/status",
            post(ai::chat::status).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/stream",
            post(ai::chat::stream).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/cancel",
            post(ai::chat::cancel).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/reset",
            post(ai::chat::reset).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/history/list",
            post(ai::history::list).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/chat/history/get",
            post(ai::history::get).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/chat/history/save",
            post(ai::history::save).layer(axum::extract::DefaultBodyLimit::max(512 * 1024)),
        )
        .route(
            "/ai/chat/history/delete",
            post(ai::history::delete).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/chat/history/resume",
            post(ai::history::resume).layer(axum::extract::DefaultBodyLimit::max(256 * 1024)),
        )
        .route(
            "/ai/story/open",
            post(ai::story::open).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/story/close",
            post(ai::story::close).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/list",
            post(ai::story::list).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/get",
            post(ai::story::get).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/generate",
            post(ai::story::generate).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/story/status",
            post(ai::story::status).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/stream",
            post(ai::story::stream).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/cancel",
            post(ai::story::cancel).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/edit",
            post(ai::story::edit).layer(axum::extract::DefaultBodyLimit::max(2 * 1024 * 1024)),
        )
        .route(
            "/ai/story/copy",
            post(ai::story::copy).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/story/repeat",
            post(ai::story::generate).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/story/export/prepare",
            post(ai::story::export_prepare).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/story/export",
            post(ai::story::export).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/actions/registry",
            post(ai::actions::registry).layer(axum::extract::DefaultBodyLimit::max(64)),
        )
        .route(
            "/ai/actions/parse",
            post(ai::actions::parse).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/actions/read",
            post(ai::actions::read_action).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/actions/propose",
            post(ai::actions::propose).layer(axum::extract::DefaultBodyLimit::max(8192)),
        )
        .route(
            "/ai/actions/confirm",
            post(ai::actions::confirm).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/actions/cancel",
            post(ai::actions::cancel).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/actions/status",
            post(ai::actions::status).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/editorial/draft",
            post(ai::editorial::draft).layer(axum::extract::DefaultBodyLimit::max(8192)),
        )
        .route(
            "/ai/editorial/preview_replace",
            post(ai::editorial::preview_replace)
                .layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/editorial/preview_glossary",
            post(ai::editorial::preview_glossary)
                .layer(axum::extract::DefaultBodyLimit::max(32 * 1024)),
        )
        .route(
            "/ai/vision/verify",
            post(ai::vision::verify).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/vision/attach",
            post(ai::vision::attach).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/vision/list",
            post(ai::vision::list).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/vision/remove",
            post(ai::vision::remove).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/vision/ask",
            post(ai::vision::ask).layer(axum::extract::DefaultBodyLimit::max(8192)),
        )
        .route(
            "/ai/vision/story_observe",
            post(ai::vision::story_observe).layer(axum::extract::DefaultBodyLimit::max(8192)),
        )
        .route(
            "/ai/qa/report",
            post(ai::qa::report).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/qa/check",
            post(ai::qa::check).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/qa/ignore",
            post(ai::qa::ignore).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/memory/series_list",
            post(ai::memory::series_list).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/memory/query",
            post(ai::memory::query).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/memory/check",
            post(ai::memory::check).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/memory/export",
            post(ai::memory::export_preview).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/layers/list",
            post(ai::layers::list).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/layers/export",
            post(ai::layers::export_artifact).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/layers/restore",
            post(ai::layers::restore_revision).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/layers/recover",
            post(ai::layers::recover_output).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/layers/gc",
            post(ai::layers::gc).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/redraw/methods",
            post(ai::redraw::methods).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/redraw/preview_mask",
            post(ai::redraw::preview_mask).layer(axum::extract::DefaultBodyLimit::max(512 * 1024)),
        )
        .route(
            "/ai/redraw/start",
            post(ai::redraw::start).layer(axum::extract::DefaultBodyLimit::max(512 * 1024)),
        )
        .route(
            "/ai/redraw/status",
            post(ai::redraw::status).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/redraw/preview",
            post(ai::redraw::preview).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/redraw/cancel",
            post(ai::redraw::cancel).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/redraw/artist/vision_hint",
            post(ai::artist::vision_hint).layer(axum::extract::DefaultBodyLimit::max(2_097_152)),
        )
        .route(
            "/ai/redraw/benchmark",
            post(ai::artist::benchmark).layer(axum::extract::DefaultBodyLimit::max(2_097_152)),
        )
        .route(
            "/ai/redraw/candidates/scan",
            post(ai::smart::candidates_scan).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/redraw/candidates/update",
            post(ai::smart::candidates_update).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/redraw/profiles",
            post(ai::smart::profiles).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/redraw/gallery/start",
            post(ai::smart::gallery_start).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/redraw/gallery/status",
            post(ai::smart::gallery_status).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/redraw/gallery/cancel",
            post(ai::smart::gallery_cancel).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/sfx/preview",
            post(ai::sfx::preview).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/upscale/preview",
            post(ai::upscale::preview).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/workflows/presets",
            post(ai::workflows::presets).layer(axum::extract::DefaultBodyLimit::max(1024)),
        )
        .route(
            "/ai/workflows/templates",
            post(ai::workflows::templates).layer(axum::extract::DefaultBodyLimit::max(32 * 1024)),
        )
        .route(
            "/ai/workflows/preview",
            post(ai::workflows::preview).layer(axum::extract::DefaultBodyLimit::max(32 * 1024)),
        )
        .route(
            "/ai/workflows/confirm",
            post(ai::workflows::confirm).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/workflows/list",
            post(ai::workflows::list).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/workflows/status",
            post(ai::workflows::status).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/workflows/decide",
            post(ai::workflows::decide).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route(
            "/ai/workflows/stop",
            post(ai::workflows::stop).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/workflows/reconcile",
            post(ai::workflows::reconcile).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/workflows/resume",
            post(ai::workflows::resume).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/comfyui/config",
            post(ai::comfyui::config).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/comfyui/check",
            post(ai::comfyui::check).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/comfyui/preview",
            post(ai::comfyui::preview).layer(axum::extract::DefaultBodyLimit::max(256 * 1024)),
        )
        .route(
            "/ai/comfyui/start",
            post(ai::comfyui::start).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/ai/comfyui/status",
            post(ai::comfyui::status).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/comfyui/cancel",
            post(ai::comfyui::cancel).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/comfyui/calibrate",
            post(ai::comfyui::calibrate).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route(
            "/ai/comfyui/reconcile",
            post(ai::comfyui::reconcile).layer(axum::extract::DefaultBodyLimit::max(2048)),
        )
        .route("/ui", get(serve_ui))
        .route("/mascot.png", get(serve_mascot))
        .route("/mascot_fox.png", get(serve_mascot_fox))
        .route("/mascot_fox_sprites.png", get(serve_mascot_fox_sprites))
        .route("/health", get(health_check))
        .route("/resources", get(resources::status))
        .route("/models", get(get_models))
        .route(
            "/folder_recovery",
            get(folder_job::folder_recovery).post(folder_job::dismiss_recovery),
        )
        .route("/folder_status", get(get_folder_status))
        .route("/folder_stream", get(stream_folder_status))
        .route("/glossary", get(get_glossary).post(save_glossary))
        .route("/canon/en", get(get_canon_en).post(post_canon_en))
        .route("/chapter_analysis", get(get_chapter_analysis))
        .route("/settings", post(update_settings))
        .route("/prompt_preview", post(post_prompt_preview))
        .route("/test_prompt", post(post_test_prompt))
        .route("/model_stack", get(get_model_stack).post(post_model_stack))
        .route("/ocr_rust", post(run_ocr_rust))
        .route("/clean_rust", post(run_clean_rust))
        .route("/local_image", get(studio::local_image))
        .route("/folder_inspect", post(folder_job::folder_inspect))
        .route("/open_folder_path", post(folder_job::open_folder_path))
        .route(
            "/open_job",
            post(create_open_job).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)),
        )
        .route("/open_job/:token", get(get_open_job_status))
        .route("/open_job/:token/consume", post(consume_open_job))
        .route("/pick_folder", post(folder_job::pick_folder))
        .route("/pick_file", post(folder_job::pick_file))
        .route(
            "/pick_web_save_folder",
            post(folder_job::pick_web_save_folder),
        )
        .route("/open_folder", post(folder_job::open_folder))
        .route(
            "/open_web_save_folder",
            post(folder_job::open_web_save_folder),
        )
        .route("/auto_diamond_wrap", post(studio::auto_diamond_wrap))
        .route(
            "/retranslate_single_block",
            post(studio::retranslate_single_block),
        )
        .route(
            "/translate",
            post(studio::translate_page)
                .layer(axum::extract::DefaultBodyLimit::max(34 * 1024 * 1024)),
        )
        .route(
            "/translate/jobs",
            post(web_jobs::submit)
                .get(web_jobs::status)
                .delete(web_jobs::cancel)
                .layer(axum::extract::DefaultBodyLimit::max(web_jobs::MAX_BODY)),
        )
        .route("/translate_page_file", post(studio::translate_page_file))
        .route("/save_edited_page", post(studio::save_edited_page))
        .route("/page_blocks", post(folder_job::page_blocks))
        .route("/page_romaji", post(readings::page_romaji))
        .route(
            "/translate_manual_region",
            post(folder_job::translate_manual_region),
        )
        .route("/translate_folder", post(folder_job::translate_folder))
        .route("/folder_render", post(chapter_book::render_folder))
        .route("/folder_stop", post(folder_job::folder_stop))
        .route("/folder_control", post(folder_job::folder_control))
        .route("/folder_find_replace", post(chapter_book::find))
        .route("/folder_report", get(folder_job::folder_report))
        .route("/chapter_book", get(chapter_book::get))
        .route("/fonts/catalog", get(fonts::get_fonts_catalog))
        .route("/fonts/file", get(fonts::serve_font_file))
        .route("/fonts/open_folder", post(fonts::open_fonts_folder))
        .route("/fonts/delete", post(fonts::delete_font))
        .route("/fonts/install", post(fonts::install_fonts))
        .route("/fonts/upload", post(fonts::upload_font))
        .route("/setup/status", get(bootstrap::get_setup_status))
        .route("/setup/install", post(bootstrap::post_setup_install))
        .route("/setup/cancel", post(bootstrap::post_setup_cancel))
        .route(
            "/setup/install_ollama",
            post(bootstrap::post_install_ollama),
        )
        .route(
            "/setup/install_llamacpp",
            post(llm_hub::post_install_llamacpp),
        )
        .route("/pull_model", post(llm_hub::post_smart_pull_model))
        .route("/pull_status", get(bootstrap::get_pull_status))
        .route("/hf/inspect", post(llm_hub::post_hf_inspect))
        .route("/hf/download", post(llm_hub::post_hf_download))
        .route("/hf/cancel", post(llm_hub::post_hf_cancel))
        .route("/hf/import_ollama", post(llm_hub::post_hf_import_ollama))
        .route("/llamacpp/status", get(llm_hub::get_llamacpp_status))
        .route("/llamacpp/unload", post(llm_hub::post_llamacpp_unload))
        .route("/llamacpp/warmup", post(llm_hub::post_llamacpp_warmup))
        .route("/model_storage", get(compat::get_model_storage))
        .route("/delete_model", post(compat::post_delete_model))
        .route("/ux_telemetry/record", post(compat::telemetry_disabled))
        .route("/ux_telemetry/report", get(compat::telemetry_disabled))
        .route(
            "/ux_telemetry/open_report",
            post(compat::telemetry_disabled),
        )
        .route("/ux_telemetry/clear", post(compat::telemetry_disabled))
        .route("/diagnostics", get(get_diagnostics))
        .route("/diagnostics/report", get(compat::get_diagnostics_report))
        .route(
            "/diagnostics/download_log",
            get(compat::download_diagnostics_log),
        )
        .route(
            "/diagnostics/open_logs",
            post(compat::open_diagnostics_logs),
        )
        .route("/diagnostics/clear", post(compat::clear_diagnostics_logs))
        .route("/open_folder_report", post(compat::open_folder_report))
        .route("/folder_clean_noise", post(compat::folder_clean_noise))
        .route("/shorten_block_text", post(compat::shorten_block_text))
        .route(
            "/chapter_book/import",
            post(chapter_book::import)
                .layer(axum::extract::DefaultBodyLimit::max(16 * 1024 * 1024)),
        )
        .route(
            "/chapter_book/proofread",
            post(chapter_book::proofread)
                .layer(axum::extract::DefaultBodyLimit::max(16 * 1024 * 1024)),
        )
        .route("/chapter_qa_check", post(compat::chapter_qa_check))
        .route("/chapter_qa_autofix", post(compat::chapter_qa_autofix))
        .route("/shutdown", post(shutdown_server))
        .layer(middleware::from_fn(local_security_middleware))
        .with_state(state)
}

#[cfg(test)]
mod ui_model_list_tests {
    use super::*;

    fn sample_gguf(filename: &str, size_gb: f64) -> LocalGgufEntry {
        LocalGgufEntry {
            id: format!("llamacpp::{filename}"),
            rel_path: filename.to_string(),
            filename: filename.to_string(),
            quant: "Q8_0".to_string(),
            family: "gemma4".to_string(),
            size_bytes: (size_gb * 1_073_741_824.0) as u64,
            size_gb,
            is_moe: true,
            recommended_n_cpu_moe: 20,
            fit_tier: "heavy_ram".to_string(),
            fit_badge: "Тяжёлая".to_string(),
            shard_count: 1,
            shard_rel_paths: vec![filename.to_string()],
        }
    }

    #[test]
    fn build_ui_model_entries_omits_unrequested_deepseek_and_preserves_gguf_size() {
        let mut cfg = AppConfig::default_with_base(std::path::Path::new("."));
        cfg.selected_model = "llamacpp::gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf".to_string();
        cfg.translation_profile = "local_only".to_string();
        cfg.local_fallback_model_multilang = "auto".to_string();

        let ggufs = vec![sample_gguf(
            "gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf",
            25.02,
        )];
        let entries = build_ui_model_entries(&cfg, &[], &ggufs);
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0]["id"],
            "llamacpp::gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf"
        );
        assert!(
            entries[0]["name"]
                .as_str()
                .unwrap_or("")
                .contains("25.02 ГБ"),
            "active GGUF entry must preserve its size label"
        );
        assert!(
            !entries.iter().any(|e| {
                e["id"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("deepseek")
            }),
            "must not inject unrequested DeepSeek entries"
        );

        // Even if selected_model still holds cloud DeepSeek while local_only is active and local GGUFs exist, omit DeepSeek
        cfg.selected_model = "unsloth::deepseek-v4-flash".to_string();
        let local_only_entries = build_ui_model_entries(&cfg, &[], &ggufs);
        assert!(
            !local_only_entries
                .iter()
                .any(|e| e["id"] == "unsloth::deepseek-v4-flash"),
            "local_only with local models must not expose cloud DeepSeek entry"
        );

        // FolderJobState default message uses current package version, not stale v7.0
        let default_job = FolderJobState::default();
        assert!(
            default_job.message.contains(env!("CARGO_PKG_VERSION")),
            "expected version {} in '{}'",
            env!("CARGO_PKG_VERSION"),
            default_job.message
        );
    }

    #[tokio::test]
    async fn open_job_lifecycle_single_use_and_health_flag() {
        use axum::http::Method;
        use tower::ServiceExt;

        let tmp = std::env::temp_dir().join(format!(
            "miko-open-job-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let manga_dir = tmp.join("[Author] Sample Manga");
        std::fs::create_dir_all(&manga_dir).unwrap();
        let img = image::RgbImage::from_pixel(16, 16, image::Rgb([200, 100, 50]));
        img.save(manga_dir.join("001.png")).unwrap();

        let state = AppState::init_in_memory(tmp.clone()).unwrap();
        let app = build_router(state);

        // 1) /health advertises open_job_v1 = true
        let h_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/health")
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(h_res.status(), StatusCode::OK);
        let h_bytes = axum::body::to_bytes(h_res.into_body(), 4 << 20)
            .await
            .unwrap();
        let h_json: Value = serde_json::from_slice(&h_bytes).unwrap();
        assert_eq!(h_json["open_job_v1"], true);

        // 2) POST /open_job creates a single-use token
        let create_body = serde_json::to_vec(&json!({
            "folder_path": manga_dir.to_string_lossy(),
            "target_lang": "ru",
            "revision": "rev-123",
            "request_id": "req-abc"
        }))
        .unwrap();
        let c_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/open_job")
                    .header("host", "127.0.0.1:8000")
                    .header("content-type", "application/json")
                    .body(Body::from(create_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(c_res.status(), StatusCode::OK);
        let c_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(c_res.into_body(), 1 << 20)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(c_json["status"], "created");
        assert_eq!(c_json["single_use"], true);
        assert_eq!(c_json["request_id"], "req-abc");
        let token = c_json["token"].as_str().unwrap().to_string();
        assert!(token.len() >= 32);

        // 3) GET /open_job/:token reports pending before consume
        let s1_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(format!("/open_job/{token}"))
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(s1_res.status(), StatusCode::OK);
        let s1_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(s1_res.into_body(), 1 << 20)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(s1_json["status"], "pending");
        assert_eq!(s1_json["target_lang"], "ru");

        // 4) POST /open_job/:token/consume returns inspected folder & marks opened
        let cons_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/open_job/{token}/consume"))
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cons_res.status(), StatusCode::OK);
        let cons_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(cons_res.into_body(), 1 << 20)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cons_json["status"], "ok");
        assert_eq!(cons_json["total_pages"], 1);
        assert_eq!(cons_json["target_lang"], "ru");

        // 5) GET /open_job/:token now reports opened, and second consume returns 410 Gone
        let s2_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(format!("/open_job/{token}"))
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(s2_res.status(), StatusCode::OK);
        let s2_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(s2_res.into_body(), 1 << 20)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(s2_json["status"], "opened");

        let cons2_res = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/open_job/{token}/consume"))
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cons2_res.status(), StatusCode::GONE);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
