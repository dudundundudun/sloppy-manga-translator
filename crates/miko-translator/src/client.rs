use crate::canon::{builtin_canon_en, is_explicit_nsfw_line, match_pure_moan_en, merge_overrides};
use crate::llamacpp::LlamaCppManager;
use crate::local_models::inference_profile_for_model;
use crate::prompts::{
    build_translation_prompts_with_config, compute_translation_cache_key_with_prompts,
    detect_source_language, is_refusal_response, kana_to_romaji,
    parse_flat_json_translations_for_lang, restore_source_ellipses, PromptConfig,
};
use crate::qa_lint::{lint_pair, QaIssue, QaMode, QaResult};
use crate::EndpointCircuitBreaker;
use miko_core::{CanonOverride, GlossaryEntry, StudioDb, TextBlock};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TranslatorError {
    #[error("Ошибка HTTP-запроса к LLM: {0}")]
    Http(#[from] reqwest::Error),
    #[error("LLM-сервер вернул статус {status}: {body}")]
    ApiStatus { status: u16, body: String },
    #[error("Цензурный отказ облачной модели")]
    Refused,
    #[error("Не удалось получить переводы (сервер недоступен или вернул отказ)")]
    UnavailableOrRefused,
}

/// Отделяет внутренний префикс провайдера (`unsloth::`, `cloud::`, `openai::`, `ollama::`, `llamacpp::`) от имени модели.
pub fn strip_model_prefix(raw: &str) -> (Option<&str>, &str) {
    let trimmed = raw.trim();
    for pref in ["unsloth", "cloud", "openai", "ollama", "llamacpp"] {
        if let Some(rest) = trimmed.strip_prefix(pref) {
            if let Some(bare) = rest.strip_prefix("::") {
                return (Some(pref), bare.trim());
            }
        }
    }
    (None, trimmed)
}

#[derive(Debug, Clone)]
pub struct TranslateBatchRequest {
    pub blocks: Vec<TextBlock>,
    pub target_lang: String,
    pub model: String,
    pub fallback_model: String,
    pub cloud_only_no_local_fallback: bool,
    pub cloud_url: String,
    pub cloud_api_key: String,
    pub glossary: Vec<GlossaryEntry>,
    pub context_lines: Vec<String>,
    pub anti_censorship: bool,
    pub anti_censorship_custom_prompt: String,
    pub custom_system_prompt: String,
    pub custom_context_prompt: String,
    pub use_cache: bool,
    pub adult_canon_en: bool,
    pub chapter_brief: String,
    pub lookahead_lines: Vec<String>,
    pub qa_linter_mode: QaMode,
    pub canon_overrides: Vec<CanonOverride>,
    pub force_local_nsfw_bypass: bool,
    pub split_nsfw_phrases_to_local: bool,
    pub local_num_ctx: u32,
    pub llamacpp_n_cpu_moe: u32,
}

impl Default for TranslateBatchRequest {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            target_lang: "ru".to_string(),
            model: "unsloth::deepseek-v4-flash".to_string(),
            fallback_model: "auto".to_string(),
            cloud_only_no_local_fallback: false,
            cloud_url: String::new(),
            cloud_api_key: String::new(),
            glossary: Vec::new(),
            context_lines: Vec::new(),
            anti_censorship: true,
            anti_censorship_custom_prompt: String::new(),
            custom_system_prompt: String::new(),
            custom_context_prompt: String::new(),
            use_cache: true,
            adult_canon_en: true,
            chapter_brief: String::new(),
            lookahead_lines: Vec::new(),
            qa_linter_mode: QaMode::FixAndRetry,
            canon_overrides: Vec::new(),
            force_local_nsfw_bypass: false,
            split_nsfw_phrases_to_local: false,
            local_num_ctx: 0,
            llamacpp_n_cpu_moe: 0,
        }
    }
}

impl TranslateBatchRequest {
    pub fn prompt_config(&self) -> PromptConfig {
        PromptConfig {
            anti_censorship: self.anti_censorship,
            anti_censorship_custom_prompt: self.anti_censorship_custom_prompt.clone(),
            custom_system_prompt: self.custom_system_prompt.clone(),
            custom_context_prompt: self.custom_context_prompt.clone(),
            adult_canon_en: self.adult_canon_en,
            chapter_brief: self.chapter_brief.clone(),
            lookahead_lines: self.lookahead_lines.clone(),
            qa_hints: Vec::new(),
            canon_overrides: self.canon_overrides.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TranslateBatchResult {
    pub blocks: Vec<TextBlock>,
    pub active_model: String,
    pub detected_lang: String,
    pub cache_hits: usize,
    pub api_calls: usize,
    pub elapsed_ms: u128,
    pub censored_fallback: bool,
    pub untranslated_count: usize,
    pub qa_issues: Vec<(usize, QaIssue)>,
    pub qa_fixed: usize,
    pub qa_retried: usize,
    pub fallback_warning: Option<String>,
}

/// Нативный async HTTP-переводчик манги (OpenAI-compatible Cloud + Local Ollama + llama.cpp + SQLite WAL).
pub struct RustTranslator {
    http_cloud: reqwest::Client,
    http_local: reqwest::Client,
    ollama_base_url: String,
    llamacpp: Arc<LlamaCppManager>,
    cloud_breaker: EndpointCircuitBreaker,
    ollama_breaker: EndpointCircuitBreaker,
    llamacpp_breaker: EndpointCircuitBreaker,
    /// Если облако цензурит 2 батча подряд в 18+ сцене — на 3 минуты сразу идём в локальную модель без потери 15с на запрос.
    censorship_breaker: EndpointCircuitBreaker,
    default_local_num_ctx: AtomicU32,
    default_llamacpp_n_cpu_moe: AtomicU32,
}

#[derive(Debug, Clone)]
enum LocalTarget {
    Ollama(String),
    LlamaCpp(String),
}

struct UniqueBatchItem {
    src: String,
    budget: Option<usize>,
    block_indices: Vec<usize>,
    is_nsfw: bool,
    translated: Option<(String, String)>,
}

struct ChunkRunConfig<'a> {
    t_lang: &'a str,
    cloud_model: &'a str,
    allow_local: bool,
    is_explicit_ollama: bool,
    is_explicit_llamacpp: bool,
    req_bare: &'a str,
    req: &'a TranslateBatchRequest,
    prompt_cfg: &'a PromptConfig,
    fb_prompt_cfg: &'a PromptConfig,
    canon_db: &'a crate::canon::CanonDb,
    eff_ctx_u32: u32,
    eff_n_moe: u32,
}

struct ChunkRunCounters<'a> {
    active_model: &'a mut String,
    api_calls: &'a mut usize,
    censored_fallback: &'a mut bool,
    qa_issues: &'a mut Vec<(usize, QaIssue)>,
    qa_fixed: &'a mut usize,
    qa_retried: &'a mut usize,
    fallback_warning: &'a mut Option<String>,
    local_target_resolved: &'a mut Option<Option<LocalTarget>>,
    cloud_used_any: &'a mut bool,
    local_used_any: &'a mut Option<String>,
}

fn build_context_window(
    base_ctx: &[String],
    unique_items: &[UniqueBatchItem],
    before_exclusive: usize,
) -> Vec<String> {
    let mut ctx = base_ctx.to_vec();
    for item in &unique_items[..before_exclusive.min(unique_items.len())] {
        if let Some((ref tr, _)) = item.translated {
            let fixed = restore_source_ellipses(&item.src, tr);
            if !fixed.trim().is_empty() {
                ctx.push(format!("{} => {}", item.src, fixed));
            }
        }
    }
    if ctx.len() > 12 {
        let d = ctx.len() - 12;
        ctx.drain(0..d);
    }
    ctx
}

impl LocalTarget {
    fn active_label(&self) -> String {
        match self {
            Self::Ollama(m) => m.clone(),
            Self::LlamaCpp(r) => format!("llamacpp::{r}"),
        }
    }
}

#[derive(Deserialize)]
struct OllamaTagsResp {
    models: Option<Vec<OllamaTagItem>>,
}

#[derive(Deserialize)]
struct OllamaTagItem {
    name: String,
}

impl RustTranslator {
    pub fn new(ollama_base_url: Option<String>) -> Self {
        Self::with_base_dir(ollama_base_url, None)
    }

    pub fn with_base_dir(ollama_base_url: Option<String>, base_dir: Option<PathBuf>) -> Self {
        let base = ollama_base_url
            .unwrap_or_else(|| "http://127.0.0.1:11434".to_string())
            .trim_end_matches('/')
            .to_string();

        let http_cloud = reqwest::Client::builder()
            .timeout(Duration::from_secs(24))
            .connect_timeout(Duration::from_secs(8))
            .pool_idle_timeout(Duration::from_secs(20))
            .tcp_keepalive(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let http_local = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(240))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            http_cloud,
            http_local,
            ollama_base_url: base,
            llamacpp: Arc::new(LlamaCppManager::new(base_dir)),
            cloud_breaker: EndpointCircuitBreaker::new(2, Duration::from_secs(90)),
            ollama_breaker: EndpointCircuitBreaker::new(3, Duration::from_secs(30)),
            llamacpp_breaker: EndpointCircuitBreaker::new(3, Duration::from_secs(30)),
            censorship_breaker: EndpointCircuitBreaker::new(2, Duration::from_secs(180)),
            default_local_num_ctx: AtomicU32::new(4096),
            default_llamacpp_n_cpu_moe: AtomicU32::new(0),
        }
    }

    pub fn llamacpp(&self) -> &Arc<LlamaCppManager> {
        &self.llamacpp
    }

    pub async fn stop_llamacpp_server(&self) -> bool {
        self.llamacpp.stop().await
    }

    /// Обновляет дефолтные параметры локального контекста и MoE-оффлоада из настроек студии.
    pub fn set_local_runtime_options(&self, num_ctx: u32, n_cpu_moe: u32) {
        let safe_ctx = if num_ctx == 0 {
            4096
        } else {
            num_ctx.clamp(1024, 32768)
        };
        self.default_local_num_ctx
            .store(safe_ctx, Ordering::Relaxed);
        self.default_llamacpp_n_cpu_moe
            .store(n_cpu_moe.clamp(0, 128), Ordering::Relaxed);
    }

    pub fn effective_local_num_ctx(&self, req_override: u32) -> u32 {
        if req_override >= 1024 {
            req_override.clamp(1024, 32768)
        } else {
            self.default_local_num_ctx.load(Ordering::Relaxed)
        }
    }

    pub fn effective_llamacpp_n_cpu_moe(&self, req_override: u32) -> u32 {
        if req_override > 0 {
            req_override.clamp(1, 128)
        } else {
            self.default_llamacpp_n_cpu_moe.load(Ordering::Relaxed)
        }
    }

    /// Сбрасывает счётчик 18+ цензуры в начале новой главы.
    pub fn reset_censorship_bypass(&self) {
        self.censorship_breaker.record_success();
    }

    pub fn ollama_base_url(&self) -> &str {
        &self.ollama_base_url
    }

    /// Возвращает список установленных моделей в локальной Ollama (пустой вектор, если выключена).
    pub async fn list_ollama_models(&self) -> Vec<String> {
        let url = format!("{}/api/tags", self.ollama_base_url);
        let Ok(resp) = self
            .http_local
            .get(url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }
        let Ok(parsed) = resp.json::<OllamaTagsResp>().await else {
            return Vec::new();
        };
        parsed
            .models
            .unwrap_or_default()
            .into_iter()
            .map(|m| m.name)
            .collect()
    }

    async fn call_cloud_openai(
        &self,
        cloud_url: &str,
        api_key: &str,
        model: &str,
        sys_prompt: &str,
        user_prompt: &str,
        retry_on_timeout: bool,
    ) -> Result<String, TranslatorError> {
        let endpoint = format!("{}/chat/completions", cloud_url.trim_end_matches('/'));
        let body = json!({
            "model": model,
            "temperature": 0.25,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ]
        });

        let mut last_err: Option<TranslatorError> = None;
        for attempt in 0..2usize {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            let mut req = self.http_cloud.post(&endpoint).json(&body);
            if !api_key.trim().is_empty() {
                req = req.bearer_auth(api_key.trim());
            }
            let resp = match req.send().await {
                Ok(r) => r,
                Err(e) => {
                    let is_timeout_or_conn = e.is_timeout() || e.is_connect();
                    if is_timeout_or_conn && !retry_on_timeout {
                        return Err(TranslatorError::Http(e));
                    }
                    last_err = Some(TranslatorError::Http(e));
                    continue;
                }
            };
            let status = resp.status().as_u16();
            if !resp.status().is_success() {
                let txt = resp.text().await.unwrap_or_default();
                let is_transient = matches!(status, 408 | 429 | 500 | 502 | 503 | 504);
                let err = TranslatorError::ApiStatus { status, body: txt };
                if is_transient && attempt == 0 {
                    last_err = Some(err);
                    continue;
                }
                return Err(err);
            }
            let val: Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => {
                    last_err = Some(TranslatorError::Http(e));
                    continue;
                }
            };
            let content = val["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            // Если ответ вообще не похож на JSON-объект и содержит цензурный отказ — сигнализируем Refused без размыкания circuit breaker!
            if (!content.contains('{') || !content.contains('}')) && is_refusal_response(&content) {
                return Err(TranslatorError::Refused);
            }
            return Ok(content);
        }
        Err(last_err.unwrap_or(TranslatorError::UnavailableOrRefused))
    }

    async fn call_ollama_chat(
        &self,
        model: &str,
        sys_prompt: &str,
        user_prompt: &str,
        num_ctx_override: Option<u32>,
    ) -> Result<String, TranslatorError> {
        let prof = inference_profile_for_model(model, num_ctx_override);
        let endpoint = format!("{}/api/chat", self.ollama_base_url);
        let body = json!({
            "model": model,
            "stream": false,
            "think": false,
            "format": "json",
            "options": {
                "temperature": prof.temperature,
                "top_p": prof.top_p,
                "repeat_penalty": prof.repeat_penalty,
                "num_ctx": prof.default_num_ctx,
                "num_predict": 2560
            },
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ]
        });
        let resp = self.http_local.post(endpoint).json(&body).send().await?;
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            let txt = resp.text().await.unwrap_or_default();
            return Err(TranslatorError::ApiStatus { status, body: txt });
        }
        let val: Value = resp.json().await?;
        Ok(val["message"]["content"].as_str().unwrap_or("").to_string())
    }

    async fn call_llamacpp_chat(
        &self,
        model_ref: &str,
        sys_prompt: &str,
        user_prompt: &str,
        num_ctx: u32,
        n_cpu_moe: u32,
    ) -> Result<String, TranslatorError> {
        let base_url = self
            .llamacpp
            .ensure_running(model_ref, num_ctx, n_cpu_moe)
            .await
            .map_err(|body| TranslatorError::ApiStatus { status: 503, body })?;
        let prof = inference_profile_for_model(model_ref, Some(num_ctx));
        let endpoint = format!("{base_url}/v1/chat/completions");

        for use_strict_json in [true, false] {
            let mut body = json!({
                "model": "local-gguf",
                "temperature": prof.temperature,
                "top_p": prof.top_p,
                "repeat_penalty": prof.repeat_penalty,
                "max_tokens": 2560,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            });
            if use_strict_json {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert(
                        "response_format".into(),
                        json!({"type": "json_object"}),
                    );
                    obj.insert("reasoning_effort".into(), json!("none"));
                    obj.insert(
                        "chat_template_kwargs".into(),
                        json!({"enable_thinking": false}),
                    );
                }
            }
            let resp = self.http_local.post(&endpoint).json(&body).send().await?;
            let status = resp.status().as_u16();
            if resp.status().is_success() {
                let val: Value = resp.json().await?;
                return Ok(val["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string());
            }
            let txt = resp.text().await.unwrap_or_default();
            if use_strict_json && matches!(status, 400 | 422) {
                continue;
            }
            return Err(TranslatorError::ApiStatus { status, body: txt });
        }

        Err(TranslatorError::UnavailableOrRefused)
    }

    async fn call_local_target(
        &self,
        target: &LocalTarget,
        sys_prompt: &str,
        user_prompt: &str,
        num_ctx: u32,
        n_cpu_moe: u32,
    ) -> Result<String, TranslatorError> {
        match target {
            LocalTarget::Ollama(m) => {
                self.call_ollama_chat(m, sys_prompt, user_prompt, Some(num_ctx))
                    .await
            }
            LocalTarget::LlamaCpp(r) => {
                self.call_llamacpp_chat(r, sys_prompt, user_prompt, num_ctx, n_cpu_moe)
                    .await
            }
        }
    }

    fn is_local_target_breaker_open(&self, target: &LocalTarget) -> bool {
        match target {
            LocalTarget::Ollama(_) => self.ollama_breaker.is_open(),
            LocalTarget::LlamaCpp(_) => self.llamacpp_breaker.is_open(),
        }
    }

    fn record_local_target_result(&self, target: &LocalTarget, ok: bool) {
        let br = match target {
            LocalTarget::Ollama(_) => &self.ollama_breaker,
            LocalTarget::LlamaCpp(_) => &self.llamacpp_breaker,
        };
        if ok {
            br.record_success();
        } else {
            br.record_failure();
        }
    }

    async fn resolve_local_target(
        &self,
        is_explicit_ollama: bool,
        is_explicit_llamacpp: bool,
        req_bare: &str,
        fallback_model: &str,
    ) -> (Option<LocalTarget>, Option<String>) {
        if is_explicit_llamacpp && !req_bare.is_empty() {
            return (Some(LocalTarget::LlamaCpp(req_bare.to_string())), None);
        }
        if is_explicit_ollama && !req_bare.is_empty() {
            let _ = self.ensure_ollama_models().await;
            return (Some(LocalTarget::Ollama(req_bare.to_string())), None);
        }

        let (fb_prefix, fb_bare) = strip_model_prefix(fallback_model);
        let has_explicit_pref = !fb_bare.is_empty() && !fb_bare.eq_ignore_ascii_case("auto");

        if matches!(fb_prefix, Some("llamacpp")) && has_explicit_pref {
            if self.llamacpp.is_installed() && self.llamacpp.resolve_gguf_path(fb_bare).is_ok() {
                return (Some(LocalTarget::LlamaCpp(fb_bare.to_string())), None);
            }
        }

        let tags = self.ensure_ollama_models().await;
        if has_explicit_pref && !matches!(fb_prefix, Some("llamacpp")) {
            if let Some(exact) = tags.iter().find(|t| t.eq_ignore_ascii_case(fb_bare)) {
                return (Some(LocalTarget::Ollama(exact.clone())), None);
            }
            let short_pref = fb_bare.split('/').next_back().unwrap_or(fb_bare);
            if !short_pref.is_empty() {
                if let Some(hit) = tags.iter().find(|t| {
                    t.to_ascii_lowercase()
                        .contains(&short_pref.to_ascii_lowercase())
                }) {
                    return (Some(LocalTarget::Ollama(hit.clone())), None);
                }
            }
        }

        let ggufs = if self.llamacpp.is_installed() {
            self.llamacpp.list_local_gguf_models()
        } else {
            Vec::new()
        };

        const PRIORITY_KEYWORDS: &[&str] = &[
            "gemma4-31b",
            "gemma-4-31b",
            "gemma4-26b",
            "gemma-4-26b",
            "qwen3.8",
            "heretic",
            "abliterated",
            "uncensored",
            "gemma4",
            "gemma-4",
            "qwen3.6",
            "shisa-v2.1",
            "shisa",
            "translategemma",
            "gemma3",
            "qwen3.5",
            "qwen3",
            "sugoi",
            "aya",
        ];

        let mut best_target: Option<(usize, LocalTarget)> = None;
        for (rank, kw) in PRIORITY_KEYWORDS.iter().enumerate() {
            if let Some(hit) = tags.iter().find(|t| {
                let low = t.to_ascii_lowercase();
                low.contains(kw) && !low.contains("-vl") && !low.contains("glm-ocr")
            }) {
                best_target = Some((rank, LocalTarget::Ollama(hit.clone())));
                break;
            }
        }
        for (rank, kw) in PRIORITY_KEYWORDS.iter().enumerate() {
            if best_target.as_ref().is_some_and(|(r, _)| *r <= rank) {
                break;
            }
            if let Some(g) = ggufs
                .iter()
                .find(|g| g.rel_path.to_ascii_lowercase().contains(kw))
            {
                best_target = Some((rank, LocalTarget::LlamaCpp(g.rel_path.clone())));
                break;
            }
        }

        let chosen = best_target.map(|(_, t)| t).or_else(|| {
            tags.iter()
                .find(|t| {
                    let low = t.to_ascii_lowercase();
                    !low.contains("-vl") && !low.contains("glm-ocr")
                })
                .or_else(|| tags.first())
                .cloned()
                .map(LocalTarget::Ollama)
                .or_else(|| ggufs.first().map(|g| LocalTarget::LlamaCpp(g.rel_path.clone())))
        });

        let warn_msg = if has_explicit_pref {
            chosen.as_ref().map(|actual| {
                let msg = format!(
                    "Модель {} из пресета не установлена → используется {}",
                    fb_bare,
                    actual.active_label()
                );
                tracing::warn!("{}", msg);
                msg
            })
        } else {
            None
        };
        (chosen, warn_msg)
    }

    /// Проверяет локальную Ollama и при необходимости автоматически поднимает `ollama serve` в фоне.
    pub async fn ensure_ollama_models(&self) -> Vec<String> {
        let initial = self.list_ollama_models().await;
        if !initial.is_empty() {
            return initial;
        }
        // Если порт 11434 вообще не отвечает, пробуем тихо запустить фоновый демон `ollama serve`
        let url = format!("{}/api/tags", self.ollama_base_url);
        let reachable = self
            .http_local
            .get(&url)
            .timeout(Duration::from_millis(800))
            .send()
            .await
            .is_ok();
        if reachable {
            return initial;
        }

        let mut cmd = std::process::Command::new("ollama");
        cmd.arg("serve")
            .env("LLAMA_ARG_CTX_CHECKPOINTS", "0")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        if cmd.spawn().is_ok() {
            for _ in 0..10 {
                tokio::time::sleep(Duration::from_millis(450)).await;
                let tags = self.list_ollama_models().await;
                if !tags.is_empty() {
                    return tags;
                }
            }
        }
        self.list_ollama_models().await
    }

    fn resolve_cloud_model(requested: &str) -> &str {
        let (prefix, bare) = strip_model_prefix(requested);
        if matches!(prefix, Some("ollama") | Some("llamacpp"))
            || bare.is_empty()
            || bare.eq_ignore_ascii_case("auto")
        {
            "deepseek-v4-flash"
        } else {
            bare
        }
    }

    fn is_pure_kana_ascii(text: &str) -> bool {
        text.chars().all(|c| {
            let cp = c as u32;
            (0x3040..=0x30FF).contains(&cp)
                || c.is_ascii()
                || matches!(c, '。' | '、' | '！' | '？' | '「' | '」' | '・' | '…')
        })
    }

    /// Переводит список блоков с детекцией языка, SQLite-кэшем, батчингом и Cloud->Ollama фоллбэком.
    pub async fn translate_blocks(
        &self,
        mut req: TranslateBatchRequest,
        db: Option<&StudioDb>,
    ) -> Result<TranslateBatchResult, TranslatorError> {
        let t0 = Instant::now();
        let prompt_cfg = req.prompt_config();
        let mut fb_prompt_cfg = prompt_cfg.clone();
        fb_prompt_cfg.anti_censorship = true;
        let mut blocks = std::mem::take(&mut req.blocks);
        let t_lang = req.target_lang.trim().to_ascii_lowercase();
        let all_texts: Vec<String> = blocks
            .iter()
            .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
            .map(|b| b.original_text.clone())
            .collect();
        let detected_lang = detect_source_language(&all_texts).to_string();

        let eff_num_ctx = Some(self.effective_local_num_ctx(req.local_num_ctx));
        let (req_prefix, req_bare) = strip_model_prefix(&req.model);
        let is_explicit_ollama = matches!(req_prefix, Some("ollama"));
        let is_explicit_llamacpp = matches!(req_prefix, Some("llamacpp"));
        let is_explicit_local = is_explicit_ollama || is_explicit_llamacpp;
        let has_cloud = !is_explicit_local
            && !req.cloud_url.trim().is_empty()
            && !self.cloud_breaker.is_open();
        let cloud_model = Self::resolve_cloud_model(&req.model).to_string();
        let mut active_model = if has_cloud {
            cloud_model.clone()
        } else if !req_bare.is_empty()
            && !req_bare.eq_ignore_ascii_case("auto")
            && !req_bare.starts_with("deepseek")
        {
            req_bare.to_string()
        } else {
            "gemma4-26b-a4b-heretic-ara:Q6_K".to_string()
        };

        let mut cache_hits = 0usize;
        let mut api_calls = 0usize;
        let mut censored_fallback = false;
        let mut qa_issues: Vec<(usize, QaIssue)> = Vec::new();
        let mut qa_fixed = 0usize;
        let mut qa_retried = 0usize;
        let mut fallback_warning: Option<String> = None;
        let mut missing_indices: Vec<usize> = Vec::new();

        let is_en = t_lang == "en";
        let merged_canon_owned = if is_en && !req.canon_overrides.is_empty() {
            Some(merge_overrides(builtin_canon_en(), &req.canon_overrides))
        } else {
            None
        };
        let canon_db = merged_canon_owned
            .as_ref()
            .unwrap_or_else(|| builtin_canon_en());

        for (idx, blk) in blocks.iter_mut().enumerate() {
            if blk.is_deleted {
                continue;
            }
            let src = blk.original_text.trim().to_string();
            if src.is_empty() {
                continue;
            }

            // Всегда заполняем быстрый romaji для японской каны, если поле пустое
            if blk.romaji_text.trim().is_empty() && Self::is_pure_kana_ascii(&src) {
                blk.romaji_text = kana_to_romaji(&src);
            }

            if t_lang == "romaji" && Self::is_pure_kana_ascii(&src) {
                blk.translated_text = kana_to_romaji(&src);
                blk.romaji_text = blk.translated_text.clone();
                cache_hits += 1;
                continue;
            }

            // Детерминированный перевод чистых стонов/вздохов для EN без обращения к LLM
            if is_en && req.adult_canon_en {
                if let Some(moan_tr) = match_pure_moan_en(canon_db, &src) {
                    blk.translated_text = moan_tr;
                    cache_hits += 1;
                    continue;
                }
            }

            if req.use_cache {
                if let Some(store) = db {
                    let ckey = compute_translation_cache_key_with_prompts(
                        &src,
                        &t_lang,
                        &active_model,
                        &req.glossary,
                        &prompt_cfg,
                    );
                    if let Ok(Some(cached)) = store.get_cached_translation(&ckey) {
                        if !cached.trim().is_empty() {
                            if is_en && req.adult_canon_en && req.qa_linter_mode != QaMode::Off {
                                let qa = lint_pair(&src, &cached, &req.glossary, canon_db);
                                if qa.needs_retry && req.qa_linter_mode == QaMode::FixAndRetry {
                                    // В кэше устаревшая ошибка без автозамены — отправляем на живой переперевод
                                } else {
                                    if qa.issues.iter().any(|i| i.fixed) {
                                        qa_fixed += 1;
                                        let _ = store.put_cached_translation(
                                            &ckey,
                                            &src,
                                            &t_lang,
                                            &qa.text,
                                            &active_model,
                                        );
                                    }
                                    for iss in qa.issues {
                                        qa_issues.push((idx, iss));
                                    }
                                    blk.translated_text = qa.text;
                                    cache_hits += 1;
                                    continue;
                                }
                            } else {
                                blk.translated_text = cached;
                                cache_hits += 1;
                                continue;
                            }
                        }
                    }
                }
            }

            missing_indices.push(idx);
        }

        let mut untranslated_count = 0usize;
        if !missing_indices.is_empty() {
            // Внутрипачковая дедупликация одинаковых фраз (например, на CG-вариациях одной сцены):
            // отправляем в LLM только уникальные реплики с минимальным бюджетом символов и раздаём ответ всем дублям.
            let mut unique_items: Vec<UniqueBatchItem> = Vec::new();
            let mut unique_pos: HashMap<String, usize> = HashMap::new();
            for &b_idx in &missing_indices {
                let b = &blocks[b_idx];
                let src = b.original_text.trim().to_string();
                let bw = (b.bbox[2] - b.bbox[0]).max(20) as usize;
                let bh = (b.bbox[3] - b.bbox[1]).max(20) as usize;
                let raw_budget = (bw * bh) / 380;
                let blk_budget = if bw < 78 && bh >= bw * 2 {
                    raw_budget.clamp(14, 48)
                } else {
                    raw_budget.clamp(18, 95)
                };
                if let Some(&pos) = unique_pos.get(&src) {
                    unique_items[pos].block_indices.push(b_idx);
                    unique_items[pos].budget = Some(
                        unique_items[pos]
                            .budget
                            .map_or(blk_budget, |prev| prev.min(blk_budget)),
                    );
                } else {
                    let is_nsfw = is_explicit_nsfw_line(canon_db, &src);
                    unique_pos.insert(src.clone(), unique_items.len());
                    unique_items.push(UniqueBatchItem {
                        src,
                        budget: Some(blk_budget),
                        block_indices: vec![b_idx],
                        is_nsfw,
                        translated: None,
                    });
                }
            }

            let allow_local = is_explicit_local || !req.cloud_only_no_local_fallback;
            let eff_ctx_u32 = self.effective_local_num_ctx(req.local_num_ctx);
            let eff_n_moe = self.effective_llamacpp_n_cpu_moe(req.llamacpp_n_cpu_moe);
            let phrase_split_active =
                has_cloud && allow_local && req.split_nsfw_phrases_to_local && !req.force_local_nsfw_bypass;

            let mut local_target_resolved: Option<Option<LocalTarget>> = None;
            let mut cloud_used_any = false;
            let mut local_used_any: Option<String> = None;

            let run_cfg = ChunkRunConfig {
                t_lang: &t_lang,
                cloud_model: &cloud_model,
                allow_local,
                is_explicit_ollama,
                is_explicit_llamacpp,
                req_bare,
                req: &req,
                prompt_cfg: &prompt_cfg,
                fb_prompt_cfg: &fb_prompt_cfg,
                canon_db,
                eff_ctx_u32,
                eff_n_moe,
            };

            if phrase_split_active {
                let normal_idxs: Vec<usize> = unique_items
                    .iter()
                    .enumerate()
                    .filter(|(_, it)| !it.is_nsfw)
                    .map(|(i, _)| i)
                    .collect();

                if !normal_idxs.is_empty() {
                    let tot_norm_chunks = normal_idxs.len().div_ceil(30).max(1);
                    for (c_idx, sub_idxs) in normal_idxs.chunks(30).enumerate() {
                        let mut st = ChunkRunCounters {
                            active_model: &mut active_model,
                            api_calls: &mut api_calls,
                            censored_fallback: &mut censored_fallback,
                            qa_issues: &mut qa_issues,
                            qa_fixed: &mut qa_fixed,
                            qa_retried: &mut qa_retried,
                            fallback_warning: &mut fallback_warning,
                            local_target_resolved: &mut local_target_resolved,
                            cloud_used_any: &mut cloud_used_any,
                            local_used_any: &mut local_used_any,
                        };
                        self.process_chunk_indices(
                            &mut unique_items,
                            sub_idxs,
                            c_idx,
                            tot_norm_chunks,
                            !self.cloud_breaker.is_open(),
                            false,
                            false,
                            &run_cfg,
                            &mut st,
                        )
                        .await;
                    }
                }

                let local_idxs: Vec<usize> = unique_items
                    .iter()
                    .enumerate()
                    .filter(|(_, it)| it.translated.is_none())
                    .map(|(i, _)| i)
                    .collect();

                if !local_idxs.is_empty() {
                    censored_fallback = true;
                    if local_target_resolved.is_none() {
                        let (picked, warn) = self
                            .resolve_local_target(false, false, req_bare, &req.fallback_model)
                            .await;
                        if fallback_warning.is_none() {
                            fallback_warning = warn;
                        }
                        local_target_resolved = Some(picked);
                    }
                    let loc_chunk_sz = local_target_resolved
                        .as_ref()
                        .and_then(|o| o.as_ref())
                        .map(|t| {
                            inference_profile_for_model(&t.active_label(), eff_num_ctx)
                                .recommended_chunk_size
                                .max(8)
                        })
                        .unwrap_or(14);
                    let tot_loc_chunks = local_idxs.len().div_ceil(loc_chunk_sz).max(1);
                    for (c_idx, sub_idxs) in local_idxs.chunks(loc_chunk_sz).enumerate() {
                        let mut st = ChunkRunCounters {
                            active_model: &mut active_model,
                            api_calls: &mut api_calls,
                            censored_fallback: &mut censored_fallback,
                            qa_issues: &mut qa_issues,
                            qa_fixed: &mut qa_fixed,
                            qa_retried: &mut qa_retried,
                            fallback_warning: &mut fallback_warning,
                            local_target_resolved: &mut local_target_resolved,
                            cloud_used_any: &mut cloud_used_any,
                            local_used_any: &mut local_used_any,
                        };
                        self.process_chunk_indices(
                            &mut unique_items,
                            sub_idxs,
                            c_idx,
                            tot_loc_chunks,
                            false,
                            true,
                            false,
                            &run_cfg,
                            &mut st,
                        )
                        .await;
                    }
                }

                if cloud_used_any {
                    if let Some(ref loc_m) = local_used_any {
                        active_model = format!(
                            "{cloud_model} + 18+:{}",
                            strip_model_prefix(loc_m).1
                        );
                    } else {
                        active_model = cloud_model.clone();
                    }
                } else if let Some(ref loc_m) = local_used_any {
                    active_model = loc_m.clone();
                }

                tracing::info!(
                    "Split 18+ режим ({}): обычных={}, 18+/локально={}, итоговая модель={}",
                    t_lang,
                    normal_idxs.len(),
                    local_idxs.len(),
                    active_model
                );
            } else {
                let bypass_censored_cloud = allow_local
                    && (self.censorship_breaker.is_open() || req.force_local_nsfw_bypass);
                let chunk_size = if has_cloud && !bypass_censored_cloud {
                    30usize
                } else {
                    inference_profile_for_model(&active_model, eff_num_ctx).recommended_chunk_size
                };
                if bypass_censored_cloud {
                    censored_fallback = true;
                }
                let all_idxs: Vec<usize> = (0..unique_items.len()).collect();
                let total_chunks = all_idxs.len().div_ceil(chunk_size).max(1);
                for (c_idx, sub_idxs) in all_idxs.chunks(chunk_size).enumerate() {
                    let mut st = ChunkRunCounters {
                        active_model: &mut active_model,
                        api_calls: &mut api_calls,
                        censored_fallback: &mut censored_fallback,
                        qa_issues: &mut qa_issues,
                        qa_fixed: &mut qa_fixed,
                        qa_retried: &mut qa_retried,
                        fallback_warning: &mut fallback_warning,
                        local_target_resolved: &mut local_target_resolved,
                        cloud_used_any: &mut cloud_used_any,
                        local_used_any: &mut local_used_any,
                    };
                    self.process_chunk_indices(
                        &mut unique_items,
                        sub_idxs,
                        c_idx,
                        total_chunks,
                        has_cloud && !bypass_censored_cloud,
                        allow_local,
                        true,
                        &run_cfg,
                        &mut st,
                    )
                    .await;
                }
            }

            for u_item in &unique_items {
                if let Some((ref tr, ref used_model)) = u_item.translated {
                    let final_tr = restore_source_ellipses(&u_item.src, tr);
                    for &b_idx in &u_item.block_indices {
                        blocks[b_idx].translated_text = final_tr.clone();
                    }
                    if let Some(store) = db {
                        // Кэшируем и под запрошенной моделью (чтобы повторно не биться в облако), и под использованной моделью
                        for cache_m in [&active_model, used_model, &cloud_model] {
                            if cache_m.trim().is_empty() {
                                continue;
                            }
                            let ckey = compute_translation_cache_key_with_prompts(
                                &u_item.src,
                                &t_lang,
                                cache_m,
                                &req.glossary,
                                &prompt_cfg,
                            );
                            let _ = store.put_cached_translation(
                                &ckey,
                                &u_item.src,
                                &t_lang,
                                &final_tr,
                                used_model,
                            );
                        }
                    }
                } else if t_lang == "romaji" {
                    let rom = kana_to_romaji(&u_item.src);
                    for &b_idx in &u_item.block_indices {
                        blocks[b_idx].translated_text = rom.clone();
                    }
                }
            }

            // Защита от пустых белых страниц со статусом «Готово»:
            // если ни один из запрошенных блоков на странице так и не получил перевод, возвращаем явную ошибку!
            let translated_now = missing_indices
                .iter()
                .filter(|&&i| !blocks[i].translated_text.trim().is_empty())
                .count();
            untranslated_count = missing_indices.len().saturating_sub(translated_now);
            if translated_now == 0 && t_lang != "romaji" {
                return Err(TranslatorError::UnavailableOrRefused);
            }
        }

        Ok(TranslateBatchResult {
            blocks,
            active_model,
            detected_lang,
            cache_hits,
            api_calls,
            elapsed_ms: t0.elapsed().as_millis(),
            censored_fallback,
            untranslated_count,
            qa_issues,
            qa_fixed,
            qa_retried,
            fallback_warning,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_chunk_indices(
        &self,
        unique_items: &mut [UniqueBatchItem],
        chunk_orig_indices: &[usize],
        chunk_idx: usize,
        total_chunks: usize,
        try_cloud: bool,
        fallback_to_local: bool,
        trip_censorship_breaker: bool,
        cfg: &ChunkRunConfig<'_>,
        st: &mut ChunkRunCounters<'_>,
    ) {
        if chunk_orig_indices.is_empty() {
            return;
        }
        let rolling_ctx =
            build_context_window(&cfg.req.context_lines, unique_items, chunk_orig_indices[0]);

        let mut items = Vec::with_capacity(chunk_orig_indices.len());
        let mut expected_keys = Vec::with_capacity(chunk_orig_indices.len());
        for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
            let k = pos.to_string();
            expected_keys.push(k.clone());
            items.push((
                k,
                unique_items[orig_idx].src.clone(),
                unique_items[orig_idx].budget,
            ));
        }

        let (sys_p, user_p) = build_translation_prompts_with_config(
            cfg.t_lang,
            &items,
            &cfg.req.glossary,
            &rolling_ctx,
            cfg.prompt_cfg,
        );

        let mut parsed_map: HashMap<String, (String, String)> = HashMap::new();
        let mut cloud_got_some = false;
        let mut cloud_censored_chunk = false;
        if try_cloud && !self.cloud_breaker.is_open() {
            *st.api_calls += 1;
            match self
                .call_cloud_openai(
                    &cfg.req.cloud_url,
                    &cfg.req.cloud_api_key,
                    cfg.cloud_model,
                    &sys_p,
                    &user_p,
                    !cfg.allow_local,
                )
                .await
            {
                Ok(raw) => {
                    let m = parse_flat_json_translations_for_lang(
                        &raw,
                        &expected_keys,
                        cfg.t_lang,
                        false,
                    );
                    let raw_has_refusal = is_refusal_response(&raw);
                    if !m.is_empty() {
                        cloud_got_some = true;
                        *st.cloud_used_any = true;
                        self.cloud_breaker.record_success();
                        if m.len() == expected_keys.len() {
                            if trip_censorship_breaker {
                                self.censorship_breaker.record_success();
                            }
                        } else {
                            if raw_has_refusal {
                                cloud_censored_chunk = true;
                            }
                            if cfg.allow_local {
                                *st.censored_fallback = true;
                                if trip_censorship_breaker {
                                    self.censorship_breaker.record_failure();
                                }
                            }
                        }
                        *st.active_model = cfg.cloud_model.to_string();
                        for (k, v) in m {
                            parsed_map.insert(k, (v, cfg.cloud_model.to_string()));
                        }
                    } else if !raw_has_refusal {
                        self.cloud_breaker.record_failure();
                    } else {
                        cloud_censored_chunk = true;
                        *st.censored_fallback = true;
                        if trip_censorship_breaker
                            && cfg.allow_local
                            && self.censorship_breaker.record_failure()
                        {
                            tracing::info!(
                                "Облако ({}) зацензурило 2 страницы подряд — включаю прямой 18+ режим через локальную ИИ на 3 мин",
                                cfg.cloud_model
                            );
                        } else {
                            tracing::info!(
                                "Облако ({}) зацензурило батч — переводим отказные фразы локально",
                                cfg.cloud_model
                            );
                        }
                    }
                }
                Err(TranslatorError::Refused) => {
                    cloud_censored_chunk = true;
                    *st.censored_fallback = true;
                    if trip_censorship_breaker
                        && cfg.allow_local
                        && self.censorship_breaker.record_failure()
                    {
                        tracing::info!(
                            "Облако ({}) вернуло 2 отказа цензуры подряд — прямой переход на локальную ИИ на 3 мин",
                            cfg.cloud_model
                        );
                    } else {
                        tracing::info!(
                            "Облако ({}) вернуло отказ цензуры — отложенный перевод локальной моделью",
                            cfg.cloud_model
                        );
                    }
                }
                Err(err) => {
                    tracing::warn!("Облачный переводчик не ответил: {}", err);
                    self.cloud_breaker.record_failure();
                }
            }
        }

        // Шаг 2: Локальный перевод (фоллбэк или прямой 18+ проход)
        if parsed_map.len() < expected_keys.len() && fallback_to_local && cfg.allow_local {
            if st.local_target_resolved.is_none() {
                let (picked, warn) = self
                    .resolve_local_target(
                        cfg.is_explicit_ollama,
                        cfg.is_explicit_llamacpp,
                        cfg.req_bare,
                        &cfg.req.fallback_model,
                    )
                    .await;
                if st.fallback_warning.is_none() {
                    *st.fallback_warning = warn;
                }
                *st.local_target_resolved = Some(picked);
            }
            let target_opt = st.local_target_resolved.as_ref().and_then(|o| o.clone());

            if let Some(target) = target_opt {
                if !self.is_local_target_breaker_open(&target) {
                    let fb_items: Vec<(String, String, Option<usize>)> = items
                        .iter()
                        .filter(|(k, _, _)| !parsed_map.contains_key(k))
                        .cloned()
                        .collect();
                    if !fb_items.is_empty() {
                        let mut fb_ctx = rolling_ctx.clone();
                        for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
                            if let Some((tr, _)) = parsed_map.get(&pos.to_string()) {
                                let fixed =
                                    restore_source_ellipses(&unique_items[orig_idx].src, tr);
                                if !fixed.trim().is_empty() {
                                    fb_ctx.push(format!(
                                        "{} => {}",
                                        unique_items[orig_idx].src, fixed
                                    ));
                                }
                            }
                        }
                        if fb_ctx.len() > 12 {
                            let d = fb_ctx.len() - 12;
                            fb_ctx.drain(0..d);
                        }
                        let t_label = target.active_label();
                        let fb_chunk_size =
                            inference_profile_for_model(&t_label, Some(cfg.eff_ctx_u32))
                                .recommended_chunk_size
                                .max(8);
                        for fb_sub in fb_items.chunks(fb_chunk_size) {
                            let fb_keys: Vec<String> =
                                fb_sub.iter().map(|(k, _, _)| k.clone()).collect();
                            let (fb_sys, fb_user) = build_translation_prompts_with_config(
                                cfg.t_lang,
                                fb_sub,
                                &cfg.req.glossary,
                                &fb_ctx,
                                cfg.fb_prompt_cfg,
                            );
                            *st.api_calls += 1;
                            match self
                                .call_local_target(
                                    &target,
                                    &fb_sys,
                                    &fb_user,
                                    cfg.eff_ctx_u32,
                                    cfg.eff_n_moe,
                                )
                                .await
                            {
                                Ok(raw) => {
                                    let m = parse_flat_json_translations_for_lang(
                                        &raw,
                                        &fb_keys,
                                        cfg.t_lang,
                                        false,
                                    );
                                    if !m.is_empty() {
                                        self.record_local_target_result(&target, true);
                                        *st.active_model = t_label.clone();
                                        *st.local_used_any = Some(t_label.clone());
                                        for (k, v) in m {
                                            parsed_map.insert(k, (v, t_label.clone()));
                                        }
                                    } else {
                                        self.record_local_target_result(&target, false);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "Локальная модель ({}) не ответила: {}",
                                        t_label,
                                        err
                                    );
                                    self.record_local_target_result(&target, false);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Шаг 3 (micro_retry): добираем единичные пропуски микро-пачками по 6 фраз
        if parsed_map.len() < expected_keys.len() {
            let missing_items: Vec<(String, String, Option<usize>)> = items
                .iter()
                .filter(|(k, _, _)| !parsed_map.contains_key(k))
                .cloned()
                .collect();

            for sub in missing_items.chunks(6) {
                let sub_keys: Vec<String> = sub.iter().map(|(k, _, _)| k.clone()).collect();
                let mut mr_ctx = rolling_ctx.clone();
                for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
                    if let Some((tr, _)) = parsed_map.get(&pos.to_string()) {
                        let fixed = restore_source_ellipses(&unique_items[orig_idx].src, tr);
                        if !fixed.trim().is_empty() {
                            mr_ctx.push(format!("{} => {}", unique_items[orig_idx].src, fixed));
                        }
                    }
                }
                if mr_ctx.len() > 12 {
                    let d = mr_ctx.len() - 12;
                    mr_ctx.drain(0..d);
                }
                if try_cloud
                    && !self.cloud_breaker.is_open()
                    && !cloud_censored_chunk
                    && cloud_got_some
                {
                    let (mr_sys, mr_user) = build_translation_prompts_with_config(
                        cfg.t_lang,
                        sub,
                        &cfg.req.glossary,
                        &mr_ctx,
                        cfg.prompt_cfg,
                    );
                    *st.api_calls += 1;
                    match self
                        .call_cloud_openai(
                            &cfg.req.cloud_url,
                            &cfg.req.cloud_api_key,
                            cfg.cloud_model,
                            &mr_sys,
                            &mr_user,
                            !cfg.allow_local,
                        )
                        .await
                    {
                        Ok(raw) => {
                            let m = parse_flat_json_translations_for_lang(
                                &raw,
                                &sub_keys,
                                cfg.t_lang,
                                false,
                            );
                            if !m.is_empty() {
                                self.cloud_breaker.record_success();
                                *st.cloud_used_any = true;
                                for (k, v) in m {
                                    parsed_map.insert(k, (v, cfg.cloud_model.to_string()));
                                }
                            } else if is_refusal_response(&raw) {
                                *st.censored_fallback = true;
                            }
                        }
                        Err(TranslatorError::Refused) => {
                            *st.censored_fallback = true;
                        }
                        Err(err) => {
                            tracing::warn!("Облачный micro_retry не ответил: {}", err);
                            self.cloud_breaker.record_failure();
                        }
                    }
                }

                let still_missing: Vec<(String, String, Option<usize>)> = sub
                    .iter()
                    .filter(|(k, _, _)| !parsed_map.contains_key(k))
                    .cloned()
                    .collect();
                if !still_missing.is_empty() && fallback_to_local && cfg.allow_local {
                    if st.local_target_resolved.is_none() {
                        let (picked, warn) = self
                            .resolve_local_target(
                                cfg.is_explicit_ollama,
                                cfg.is_explicit_llamacpp,
                                cfg.req_bare,
                                &cfg.req.fallback_model,
                            )
                            .await;
                        if st.fallback_warning.is_none() {
                            *st.fallback_warning = warn;
                        }
                        *st.local_target_resolved = Some(picked);
                    }
                    let target_opt = st.local_target_resolved.as_ref().and_then(|o| o.clone());

                    if let Some(target) = target_opt {
                        if !self.is_local_target_breaker_open(&target) {
                            let t_label = target.active_label();
                            let still_keys: Vec<String> =
                                still_missing.iter().map(|(k, _, _)| k.clone()).collect();
                            let (fb_sys, fb_user) = build_translation_prompts_with_config(
                                cfg.t_lang,
                                &still_missing,
                                &cfg.req.glossary,
                                &mr_ctx,
                                cfg.fb_prompt_cfg,
                            );
                            *st.api_calls += 1;
                            match self
                                .call_local_target(
                                    &target,
                                    &fb_sys,
                                    &fb_user,
                                    cfg.eff_ctx_u32,
                                    cfg.eff_n_moe,
                                )
                                .await
                            {
                                Ok(raw) => {
                                    let mut m = parse_flat_json_translations_for_lang(
                                        &raw,
                                        &still_keys,
                                        cfg.t_lang,
                                        false,
                                    );
                                    for k in &still_keys {
                                        if !m.contains_key(k) {
                                            let rec = parse_flat_json_translations_for_lang(
                                                &raw,
                                                std::slice::from_ref(k),
                                                cfg.t_lang,
                                                true,
                                            );
                                            if let Some((rk, rv)) = rec.into_iter().next() {
                                                m.insert(rk, rv);
                                            }
                                        }
                                    }
                                    if !m.is_empty() {
                                        self.record_local_target_result(&target, true);
                                        *st.active_model = t_label.clone();
                                        *st.local_used_any = Some(t_label.clone());
                                        for (k, v) in m {
                                            parsed_map.insert(k, (v, t_label.clone()));
                                        }
                                    } else {
                                        self.record_local_target_result(&target, false);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "Локальный micro_retry ({}) не ответил: {}",
                                        t_label,
                                        err
                                    );
                                    self.record_local_target_result(&target, false);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Шаг 4 (Post-QA Linter для EN): детерминированные фиксы + микро-переперевод (<= 6 строк)
        if cfg.t_lang == "en" && cfg.req.adult_canon_en && cfg.req.qa_linter_mode != QaMode::Off {
            struct QaRetryItem {
                key: String,
                src: String,
                budget: Option<usize>,
                block_indices: Vec<usize>,
                prev_qa: QaResult,
            }
            let mut qa_retries: Vec<QaRetryItem> = Vec::new();

            for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
                let k = pos.to_string();
                let u_item = &unique_items[orig_idx];
                let Some((raw_tr, used_m)) = parsed_map.get(&k).cloned() else {
                    continue;
                };
                let tr_ell = restore_source_ellipses(&u_item.src, &raw_tr);
                let qa = lint_pair(&u_item.src, &tr_ell, &cfg.req.glossary, cfg.canon_db);
                if qa.issues.iter().any(|i| i.fixed) {
                    *st.qa_fixed += 1;
                }
                parsed_map.insert(k.clone(), (qa.text.clone(), used_m));

                if qa.needs_retry
                    && cfg.req.qa_linter_mode == QaMode::FixAndRetry
                    && qa_retries.len() < 6
                {
                    qa_retries.push(QaRetryItem {
                        key: k,
                        src: u_item.src.clone(),
                        budget: u_item.budget,
                        block_indices: u_item.block_indices.clone(),
                        prev_qa: qa,
                    });
                } else {
                    for iss in qa.issues {
                        for &b_idx in &u_item.block_indices {
                            st.qa_issues.push((b_idx, iss.clone()));
                        }
                    }
                }
            }

            if !qa_retries.is_empty() {
                let retry_keys: Vec<String> = qa_retries.iter().map(|r| r.key.clone()).collect();
                let retry_items: Vec<(String, String, Option<usize>)> = qa_retries
                    .iter()
                    .map(|r| (r.key.clone(), r.src.clone(), r.budget))
                    .collect();
                let mut hints: Vec<String> = Vec::new();
                for r in &qa_retries {
                    for iss in &r.prev_qa.issues {
                        if let Some(ref h) = iss.hint_for_retry {
                            let formatted = format!("Key \"{}\": {}", r.key, h);
                            if !hints.contains(&formatted) {
                                hints.push(formatted);
                            }
                        }
                    }
                }

                let mut qa_ctx = rolling_ctx.clone();
                for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
                    let pk = pos.to_string();
                    if retry_keys.contains(&pk) {
                        continue;
                    }
                    if let Some((tr, _)) = parsed_map.get(&pk) {
                        let fixed = restore_source_ellipses(&unique_items[orig_idx].src, tr);
                        if !fixed.trim().is_empty() {
                            qa_ctx.push(format!("{} => {}", unique_items[orig_idx].src, fixed));
                        }
                    }
                }
                if qa_ctx.len() > 12 {
                    let d = qa_ctx.len() - 12;
                    qa_ctx.drain(0..d);
                }

                let mut retried_map: HashMap<String, (String, String)> = HashMap::new();
                let mut qa_cloud_cfg = cfg.prompt_cfg.clone();
                qa_cloud_cfg.qa_hints = hints.clone();
                let mut qa_fb_cfg = cfg.fb_prompt_cfg.clone();
                qa_fb_cfg.qa_hints = hints;

                if try_cloud
                    && !self.cloud_breaker.is_open()
                    && !cloud_censored_chunk
                    && cloud_got_some
                {
                    let (q_sys, q_user) = build_translation_prompts_with_config(
                        cfg.t_lang,
                        &retry_items,
                        &cfg.req.glossary,
                        &qa_ctx,
                        &qa_cloud_cfg,
                    );
                    *st.api_calls += 1;
                    if let Ok(raw) = self
                        .call_cloud_openai(
                            &cfg.req.cloud_url,
                            &cfg.req.cloud_api_key,
                            cfg.cloud_model,
                            &q_sys,
                            &q_user,
                            !cfg.allow_local,
                        )
                        .await
                    {
                        let m = parse_flat_json_translations_for_lang(
                            &raw,
                            &retry_keys,
                            cfg.t_lang,
                            false,
                        );
                        for (k, v) in m {
                            retried_map.insert(k, (v, cfg.cloud_model.to_string()));
                        }
                    }
                }

                let still_qa: Vec<(String, String, Option<usize>)> = retry_items
                    .iter()
                    .filter(|(k, _, _)| !retried_map.contains_key(k))
                    .cloned()
                    .collect();
                if !still_qa.is_empty() && fallback_to_local && cfg.allow_local {
                    if st.local_target_resolved.is_none() {
                        let (picked, warn) = self
                            .resolve_local_target(
                                cfg.is_explicit_ollama,
                                cfg.is_explicit_llamacpp,
                                cfg.req_bare,
                                &cfg.req.fallback_model,
                            )
                            .await;
                        if st.fallback_warning.is_none() {
                            *st.fallback_warning = warn;
                        }
                        *st.local_target_resolved = Some(picked);
                    }
                    let target_opt = st.local_target_resolved.as_ref().and_then(|o| o.clone());
                    if let Some(target) = target_opt {
                        if !self.is_local_target_breaker_open(&target) {
                            let t_label = target.active_label();
                            let still_keys: Vec<String> =
                                still_qa.iter().map(|(k, _, _)| k.clone()).collect();
                            let (q_sys, q_user) = build_translation_prompts_with_config(
                                cfg.t_lang,
                                &still_qa,
                                &cfg.req.glossary,
                                &qa_ctx,
                                &qa_fb_cfg,
                            );
                            *st.api_calls += 1;
                            if let Ok(raw) = self
                                .call_local_target(
                                    &target,
                                    &q_sys,
                                    &q_user,
                                    cfg.eff_ctx_u32,
                                    cfg.eff_n_moe,
                                )
                                .await
                            {
                                let m = parse_flat_json_translations_for_lang(
                                    &raw,
                                    &still_keys,
                                    cfg.t_lang,
                                    false,
                                );
                                for (k, v) in m {
                                    retried_map.insert(k, (v, t_label.clone()));
                                }
                            }
                        }
                    }
                }

                for r in qa_retries {
                    *st.qa_retried += 1;
                    if let Some((new_raw, new_model)) = retried_map.remove(&r.key) {
                        let new_ell = restore_source_ellipses(&r.src, &new_raw);
                        let qa2 = lint_pair(&r.src, &new_ell, &cfg.req.glossary, cfg.canon_db);
                        let prev_unfixed = r.prev_qa.issues.iter().filter(|i| !i.fixed).count();
                        let new_unfixed = qa2.issues.iter().filter(|i| !i.fixed).count();
                        if !qa2.needs_retry || new_unfixed <= prev_unfixed {
                            if qa2.issues.iter().any(|i| i.fixed) {
                                *st.qa_fixed += 1;
                            }
                            parsed_map.insert(r.key.clone(), (qa2.text, new_model));
                            for iss in qa2.issues {
                                for &b_idx in &r.block_indices {
                                    st.qa_issues.push((b_idx, iss.clone()));
                                }
                            }
                            continue;
                        }
                    }
                    for iss in r.prev_qa.issues {
                        for &b_idx in &r.block_indices {
                            st.qa_issues.push((b_idx, iss.clone()));
                        }
                    }
                }
            }
        }

        let chunk_got = parsed_map.len();
        let chunk_exp = expected_keys.len();
        if chunk_got < chunk_exp {
            tracing::warn!(
                "Чанк {}/{} ({}): переведено {}/{} уникальных фраз (активная модель: {})",
                chunk_idx + 1,
                total_chunks,
                cfg.t_lang,
                chunk_got,
                chunk_exp,
                *st.active_model
            );
        } else {
            tracing::info!(
                "Чанк {}/{} ({}): переведено {}/{} уникальных фраз (модель: {})",
                chunk_idx + 1,
                total_chunks,
                cfg.t_lang,
                chunk_got,
                chunk_exp,
                *st.active_model
            );
        }

        for (pos, &orig_idx) in chunk_orig_indices.iter().enumerate() {
            if let Some((tr, used_model)) = parsed_map.remove(&pos.to_string()) {
                unique_items[orig_idx].translated = Some((tr, used_model));
            }
        }
    }

    pub async fn translate_single_text(
        &self,
        text: &str,
        target_lang: &str,
        model: &str,
        cloud_url: &str,
        cloud_api_key: &str,
        glossary: &[GlossaryEntry],
        anti_censorship: bool,
        db: Option<&StudioDb>,
    ) -> Result<String, TranslatorError> {
        self.translate_single_text_with_prompts(
            text,
            target_lang,
            model,
            "auto",
            false,
            cloud_url,
            cloud_api_key,
            glossary,
            &PromptConfig::new_default(anti_censorship),
            true,
            db,
        )
        .await
        .map(|(tr, _)| tr)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn translate_single_text_with_prompts(
        &self,
        text: &str,
        target_lang: &str,
        model: &str,
        fallback_model: &str,
        cloud_only_no_local_fallback: bool,
        cloud_url: &str,
        cloud_api_key: &str,
        glossary: &[GlossaryEntry],
        prompt_cfg: &PromptConfig,
        use_cache: bool,
        db: Option<&StudioDb>,
    ) -> Result<(String, TranslateBatchResult), TranslatorError> {
        let blk = TextBlock {
            id: 1,
            bbox: [0, 0, 220, 140],
            original_text: text.to_string(),
            ..Default::default()
        };
        let res = self
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: vec![blk],
                    target_lang: target_lang.to_string(),
                    model: model.to_string(),
                    fallback_model: fallback_model.to_string(),
                    cloud_only_no_local_fallback,
                    cloud_url: cloud_url.to_string(),
                    cloud_api_key: cloud_api_key.to_string(),
                    glossary: glossary.to_vec(),
                    context_lines: Vec::new(),
                    anti_censorship: prompt_cfg.anti_censorship,
                    anti_censorship_custom_prompt: prompt_cfg.anti_censorship_custom_prompt.clone(),
                    custom_system_prompt: prompt_cfg.custom_system_prompt.clone(),
                    custom_context_prompt: prompt_cfg.custom_context_prompt.clone(),
                    use_cache,
                    adult_canon_en: prompt_cfg.adult_canon_en,
                    chapter_brief: prompt_cfg.chapter_brief.clone(),
                    lookahead_lines: prompt_cfg.lookahead_lines.clone(),
                    qa_linter_mode: QaMode::FixAndRetry,
                    canon_overrides: prompt_cfg.canon_overrides.clone(),
                    force_local_nsfw_bypass: false,
                    ..Default::default()
                },
                db,
            )
            .await?;
        let translated = res
            .blocks
            .first()
            .map(|b| b.translated_text.clone())
            .unwrap_or_default();
        if translated.trim().is_empty() && !text.trim().is_empty() {
            return Err(TranslatorError::UnavailableOrRefused);
        }
        Ok((translated, res))
    }
}
