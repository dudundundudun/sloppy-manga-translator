use crate::{translation, AppState};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use miko_core::{
    complete_romaji, is_cjk_kana_or_hangul_char, security::reject_unc_path, TextBlock,
};
use serde::Deserialize;
use serde_json::json;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
pub struct PageRomajiPayload {
    pub blocks: Vec<TextBlock>,
    #[serde(default)]
    pub use_llm: bool,
    pub source_path: Option<String>,
    #[serde(alias = "folder_path")]
    pub source_dir: Option<String>,
    pub target_lang: Option<String>,
    pub ollama_model: Option<String>,
    pub model: Option<String>,
}

pub async fn page_romaji(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<PageRomajiPayload>,
) -> Response {
    for path in [&payload.source_path, &payload.source_dir]
        .into_iter()
        .flatten()
    {
        if reject_unc_path(Some(path), "source").is_err()
            || !state.allowed_roots.is_within_allowed_roots(Path::new(path))
        {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail":"Путь вне разрешённых папок"})),
            )
                .into_response();
        }
    }
    let cfg = translation::Options::default().effective(&state);
    let selected = payload
        .ollama_model
        .or(payload.model)
        .filter(|m| !m.is_empty() && m != "auto")
        .unwrap_or_else(|| cfg.selected_model.clone());
    let local = |m: &str| {
        matches!(
            miko_translator::strip_model_prefix(m).0,
            Some("ollama" | "llamacpp")
        )
    };
    let model = if local(&selected) {
        selected
    } else if !cfg.cloud_only_no_local_fallback && local(&cfg.local_fallback_model_multilang) {
        cfg.local_fallback_model_multilang.clone()
    } else {
        String::new()
    };
    let mut blocks = payload.blocks;
    let mut request = translation::for_page(
        &state,
        &cfg,
        payload.source_path.as_deref().map(Path::new),
        payload.source_dir.as_deref().map(Path::new),
        payload.target_lang.as_deref().unwrap_or("ru"),
        model,
        true,
    );
    request.cloud_url.clear();
    request.cloud_api_key.clear();
    let calls = state
        .translator
        .page_readings(&mut blocks, &request, payload.use_llm)
        .await;
    let mut unread = vec![];
    let mut total = 0;
    for b in &blocks {
        if b.is_deleted || b.original_text.trim().is_empty() {
            continue;
        }
        total += 1;
        if !complete_romaji(&b.romaji_text)
            && b.original_text.chars().any(is_cjk_kana_or_hangul_char)
        {
            let chars: String = b
                .romaji_text
                .chars()
                .filter(|&c| is_cjk_kana_or_hangul_char(c))
                .collect();
            unread.push(json!({"id":b.id,"characters":chars}));
        }
    }
    let warning = if unread.is_empty() {
        None
    } else if !payload.use_llm {
        Some("Кандзи требуют чтения по контексту или записи в глоссарии.")
    } else if request.model.is_empty() {
        Some("Для чтения кандзи выберите локальную модель Ollama или llama.cpp.")
    } else {
        Some("Часть знаков не прочитана. Проверьте модель или укажите чтение в глоссарии.")
    };
    Json(json!({"status":if unread.is_empty(){"ok"}else{"partial"},
        "total":total,"unread":unread,"warning":warning,"local_calls":calls,
        "active_model":(calls>0).then_some(request.model),"blocks":blocks}))
    .into_response()
}
