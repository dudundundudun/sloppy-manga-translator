use crate::page_store as store;
use crate::{bootstrap, folder_job, AppState};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use miko_cleaner::CleanOptions;
use miko_core::security::reject_unc_path;
use miko_core::TextBlock;
use miko_renderer::RenderOptions;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

pub fn append_log_to_disk(base_dir: &Path, message: &str) {
    let logs_dir = base_dir.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join("miko_studio.log");
    let ts = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = writeln!(f, "[ts={ts}] {message}");
    }
}

pub async fn telemetry_disabled() -> (StatusCode, Json<Value>) {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"status":"disabled","detail":"Сбор событий отключён"})),
    )
}

pub async fn get_diagnostics_report(State(state): State<Arc<AppState>>) -> Json<Value> {
    let log_path = state.base_dir.join("logs").join("miko_studio.log");
    let tail_lines: Vec<String> = fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .rev()
        .take(120)
        .map(|s| s.to_string())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    Json(json!({
        "status": "ok",
        "runtime": "rust",
        "anonymous_text": format!("Miko Studio {} (Rust, {})\nStartup {} ms\nUptime {} s\nRecent log lines {}\nCUDA build {}",
            crate::APP_VERSION_RS,std::env::consts::OS,state.startup_ms,state.started_at.elapsed().as_secs(),
            tail_lines.len(),state.get_ort_inventory().cuda_ep_compiled),
        "log_path": log_path.to_string_lossy(),
        "recent_logs": tail_lines,
        "report_text": tail_lines.join("\n"),
    }))
}

pub async fn download_diagnostics_log(State(state): State<Arc<AppState>>) -> Response {
    let log_path = state.base_dir.join("logs").join("miko_studio.log");
    let content = fs::read_to_string(&log_path).unwrap_or_else(|_| "Лог пока пуст.\n".to_string());
    (
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"miko_studio.log\"",
            ),
        ],
        content,
    )
        .into_response()
}

pub async fn open_diagnostics_logs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let logs_dir = state.base_dir.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let log_file = logs_dir.join("miko_studio.log");
    if !log_file.exists() {
        let _ = fs::write(&log_file, "Miko-chan Manga Studio (Rust) Log\n");
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer.exe")
            .arg(&logs_dir)
            .spawn();
    }
    Json(json!({
        "status": "ok",
        "logs_dir": logs_dir.to_string_lossy()
    }))
}

pub async fn clear_diagnostics_logs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let log_file = state.base_dir.join("logs").join("miko_studio.log");
    let _ = fs::write(&log_file, "");
    Json(json!({"status": "ok"}))
}

#[derive(Debug, Deserialize)]
pub struct OpenReportQuery {
    pub folder_path: String,
    pub target_lang: Option<String>,
}

pub async fn open_folder_report(
    State(state): State<Arc<AppState>>,
    Query(q): Query<OpenReportQuery>,
) -> Response {
    let lang = q.target_lang.as_deref().unwrap_or("ru");
    let (_, out) = match crate::chapter_book::paths(&state, &q.folder_path, lang) {
        Ok(paths) => paths,
        Err(e) => return e.into_response(),
    };
    let report_path = out.join("TRANSLATION_REPORT.txt");
    if !report_path.is_file()
        || !state.allowed_roots.is_within_allowed_roots(&report_path)
        || !fs::read_to_string(&report_path).is_ok_and(|s| !s.trim().is_empty())
    {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail":"Нет отчёта для этой главы и языка"})),
        )
            .into_response();
    }
    #[cfg(windows)]
    if let Err(err) = std::process::Command::new("notepad.exe")
        .arg(&report_path)
        .spawn()
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail":err.to_string()})),
        )
            .into_response();
    }
    #[cfg(not(windows))]
    return (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"detail":"Блокнот доступен в Windows"})),
    )
        .into_response();
    #[cfg(windows)]
    Json(json!({"status":"ok","report_path":report_path})).into_response()
}

pub async fn get_model_storage(State(state): State<Arc<AppState>>) -> Json<Value> {
    let inv = state.get_ort_inventory();
    let total_local_mb: f64 = inv.models.iter().map(|m| m.size_mb).sum();
    let local_weights: Vec<Value> = bootstrap::REQUIRED_ONNX_MODELS
        .iter()
        .map(|spec| {
            let p = state
                .base_dir
                .join("models")
                .join("onnx")
                .join(spec.filename);
            let installed = p.is_file() && p.metadata().map(|m| m.len()).unwrap_or(0) > 1_000_000;
            let raw_path = p.to_string_lossy();
            let path_str = raw_path
                .strip_prefix(r"\\?\")
                .unwrap_or(&raw_path)
                .to_string();
            json!({
                "id": spec.id,
                "title": spec.title,
                "category": "local_weights",
                "role": "onnx",
                "installed": installed,
                "size_mb": spec.size_mb,
                "size_gb": ((spec.size_mb / 1024.0) * 100.0).round() / 100.0,
                "loaded_in_vram": false,
                "path_str": path_str,
                "can_redownload": true
            })
        })
        .collect();

    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()
        .expect("loopback Ollama client");
    let mut ollama_models = Vec::new();
    let mut total_ollama_bytes = 0u64;
    if let Ok(resp) = client.get("http://127.0.0.1:11434/api/tags").send().await {
        if let Ok(val) = resp.json::<Value>().await {
            if let Some(arr) = val.get("models").and_then(|v| v.as_array()) {
                for m in arr {
                    let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let sz = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                    total_ollama_bytes += sz;
                    let gb = ((sz as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
                    ollama_models.push(json!({
                        "id": name,
                        "name": name,
                        "size_bytes": sz,
                        "size_gb": gb
                    }));
                }
            }
        }
    }
    let total_ollama_gb =
        ((total_ollama_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;

    let gguf_models = state.translator.llamacpp().list_local_gguf_models();
    let total_gguf_bytes: u64 = gguf_models.iter().map(|g| g.size_bytes).sum();
    let total_gguf_gb =
        ((total_gguf_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
    let llamacpp_status = state.translator.llamacpp().status().await;

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let (fb_pref, fb_bare) =
        miko_translator::strip_model_prefix(&cfg.local_fallback_model_multilang);
    let fb_configured = if fb_bare.is_empty() || fb_bare.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(fb_bare.to_string())
    };
    let fb_installed = match fb_configured {
        Some(ref pref) => {
            if matches!(fb_pref, Some("llamacpp")) {
                gguf_models
                    .iter()
                    .any(|g| g.rel_path.eq_ignore_ascii_case(pref))
            } else {
                let short = pref
                    .split('/')
                    .next_back()
                    .unwrap_or(pref)
                    .to_ascii_lowercase();
                ollama_models.iter().any(|m| {
                    let n = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    n.eq_ignore_ascii_case(pref)
                        || (!short.is_empty() && n.to_ascii_lowercase().contains(&short))
                })
            }
        }
        None => true,
    };

    Json(json!({
        "status": "ok",
        "runtime": "rust",
        "ollama_models": ollama_models,
        "gguf_models": gguf_models,
        "llamacpp_status": llamacpp_status,
        "local_weights": local_weights,
        "total_ollama_gb": total_ollama_gb,
        "total_gguf_gb": total_gguf_gb,
        "total_local_mb": (total_local_mb * 10.0).round() / 10.0,
        "configured_fallback_model": fb_configured,
        "fallback_installed": fb_installed,
    }))
}

#[derive(Debug, Deserialize)]
pub struct DeleteModelPayload {
    pub model_id: String,
    pub category: Option<String>,
}

pub(crate) fn delete_gguf_files(rel: &str, shards: Vec<PathBuf>) -> (StatusCode, Value) {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    for path in shards
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
    {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let error = fs::remove_file(&path).err().map(|e| e.to_string());
        if let Some(e) = &error {
            errors.push(format!("{name} — {e}"));
        }
        files.push(json!({"name":name,"deleted":error.is_none(),"error":error}));
    }
    if errors.is_empty() {
        (
            StatusCode::OK,
            json!({"status":"ok","deleted":rel,"files":files}),
        )
    } else {
        let status = if files.len() == errors.len() {
            "error"
        } else {
            "partial"
        };
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"status":status,"files":files,"detail":format!("Не удалось удалить {}",errors.join(", "))}),
        )
    }
}

#[test]
fn partial_gguf_deletion_has_per_file_results() {
    let stage = crate::updates::Stage::new(&std::env::temp_dir()).unwrap();
    let f = stage.0.join("first.gguf");
    fs::write(&f, "a").unwrap();
    let (code, body) = delete_gguf_files("first", vec![f.clone(), f, stage.0.join("second.gguf")]);
    assert!(!code.is_success());
    assert_eq!(body["status"], "partial");
    assert_eq!(body["files"][0]["deleted"], true);
    assert_eq!(body["files"][1]["deleted"], false);
}

pub async fn post_delete_model(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DeleteModelPayload>,
) -> Response {
    let raw_id = payload.model_id.trim();
    if payload.category.as_deref() == Some("gguf") || raw_id.starts_with("llamacpp::") {
        let rel = raw_id.strip_prefix("llamacpp::").unwrap_or(raw_id);
        let manager = state.translator.llamacpp();
        let lease = match manager.admit(format!("Удаление GGUF · {rel}")).await {
            Ok(lease) => lease,
            Err(e) => return (StatusCode::CONFLICT, Json(json!({"detail":e}))).into_response(),
        };
        let Ok((primary, _, shards)) = manager.resolve_gguf_path(rel) else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"detail": format!("GGUF файл '{rel}' не найден")})),
            )
                .into_response();
        };
        let st_info = manager.status().await;
        if st_info
            .active_model
            .as_deref()
            .and_then(|m| manager.resolve_gguf_path(m).ok())
            .is_some_and(|(path, _, _)| shards.contains(&path))
            || (st_info.projector_active && rel.to_lowercase().contains("mmproj"))
        {
            manager.stop_locked(&lease).await;
        }
        let (status, body) = delete_gguf_files(rel, shards);
        if let Some(parent) = primary.parent() {
            if parent != fs::canonicalize(state.base_dir.join("models/gguf")).unwrap_or_default() {
                let _ = fs::remove_dir(parent);
            }
        }
        return (status, Json(body)).into_response();
    }

    let clean = raw_id.strip_prefix("ollama::").unwrap_or(raw_id);
    let lease = match state
        .translator
        .llamacpp()
        .admit("Удаление модели Ollama")
        .await
    {
        Ok(lease) => lease,
        Err(e) => return (StatusCode::CONFLICT, Json(json!({"detail":e}))).into_response(),
    };
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .expect("loopback Ollama client");
    use miko_core::storage::operations::{Outcome, Resource};
    let work = match lease.start(Resource::Ollama, 0) {
        Ok(work) => work,
        Err(e) => return (StatusCode::CONFLICT, Json(json!({"detail":e}))).into_response(),
    };
    let res = client
        .delete("http://127.0.0.1:11434/api/delete")
        .json(&json!({ "name": clean }))
        .send()
        .await;
    let outcome = match &res {
        Ok(r) if r.status().is_success() => Outcome::Done,
        Ok(_) => Outcome::Http,
        Err(e) if e.is_connect() => Outcome::Failed,
        Err(_) => Outcome::Unknown,
    };
    if let Err(e) = work.finish(outcome) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail":e}))).into_response();
    }
    match res {
        Ok(r) if r.status().is_success() => {
            Json(json!({"status": "ok", "deleted": clean})).into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": format!("Ollama вернула HTTP {}", r.status())})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": "Ошибка связи с Ollama"})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct CleanNoisePayload {
    pub source_dir: String,
    pub target_lang: Option<String>,
    pub remove_free_text: Option<bool>,
    pub remove_empty: Option<bool>,
}

pub async fn folder_clean_noise(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CleanNoisePayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.source_dir), "source_dir") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let src_dir = folder_job::unwrap_source_folder(Path::new(payload.source_dir.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&src_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    let t_lang = payload.target_lang.unwrap_or_else(|| "en".to_string());
    let out_dir = folder_job::output_dir_for_folder(&src_dir, &t_lang);
    let mut manifest = folder_job::load_manifest(&out_dir);
    let rem_free = payload.remove_free_text.unwrap_or(true);
    let rem_empty = payload.remove_empty.unwrap_or(true);
    let mut removed_blocks = 0usize;
    let mut touched_pages = 0usize;

    if let Some(pages) = manifest.get_mut("pages").and_then(|v| v.as_object_mut()) {
        for (_fname, pmeta) in pages.iter_mut() {
            let mut page_changed = false;
            if let Some(arr) = pmeta.get_mut("blocks").and_then(|v| v.as_array_mut()) {
                for b in arr.iter_mut() {
                    let already_del = b
                        .get("is_deleted")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if already_del {
                        continue;
                    }
                    let is_free = b
                        .get("is_free_text")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let tr = b
                        .get("translated_text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let pending = tr.is_empty()
                        && b["original_text"]
                            .as_str()
                            .is_some_and(|s| !s.trim().is_empty());
                    if !pending && ((rem_free && is_free) || (rem_empty && tr.is_empty())) {
                        b["is_deleted"] = json!(true);
                        removed_blocks += 1;
                        page_changed = true;
                    }
                }
            }
            if page_changed {
                touched_pages += 1;
            }
        }
    }
    if let Err(e) = folder_job::save_manifest(&out_dir, &manifest) {
        return store::failure(e);
    }

    Json(json!({
        "status": "ok",
        "removed_blocks": removed_blocks,
        "updated_pages": touched_pages,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct ShortenBlockPayload {
    pub expected_revision: Option<u64>,
    pub block_id: Option<i64>,
    pub text: Option<String>,
    pub original_text: Option<String>,
    #[serde(default)]
    pub translation_local: bool,
    pub source_path: Option<String>,
    pub dest_path: Option<String>,
    pub target_lang: Option<String>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<i32>,
    pub max_font_size: Option<i32>,
    pub overflow_mode: Option<String>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
    #[serde(default)]
    pub blocks: Vec<TextBlock>,
}

// Shortening sends the draft as the primary input. A neutral translation of
// a local-only source is still local, even if the draft itself looks harmless.
fn shortening_url<'a>(
    cfg: &'a miko_core::AppConfig,
    source: &str,
    local: bool,
    canon: &miko_translator::CanonDb,
) -> &'a str {
    if cfg.preflight_nsfw_split && (local || miko_translator::is_explicit_nsfw_line(canon, source))
    {
        ""
    } else {
        &cfg.unsloth_url
    }
}

/// Чистый расчёт сокращённого черновика реплики без записи на диск (MA-06.1).
pub(crate) async fn draft_shorten_text(
    state: &AppState,
    cfg: &miko_core::AppConfig,
    target_lang: &str,
    current_tr: &str,
    source: &str,
    local_origin: bool,
    pinned_local_model: Option<&str>,
) -> (String, bool) {
    let overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let canon = miko_translator::merge_overrides(miko_translator::builtin_canon_en(), &overrides);
    let shorten_sys = format!(
        "Rewrite each input comic dialogue line in language '{target_lang}' to be ~30% shorter in character length while preserving the exact meaning, character voice, and emotional tone. Return ONLY the JSON mapping with shortened lines."
    );
    let shorten_prompt_cfg = miko_translator::PromptConfig {
        split_nsfw_phrases_to_local: if pinned_local_model.is_some() {
            false
        } else {
            cfg.preflight_nsfw_split
        },
        canon_overrides: overrides,
        anti_censorship: cfg.anti_censorship_prompt,
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
        custom_system_prompt: shorten_sys,
        custom_context_prompt: cfg.custom_context_prompt.clone(),
        adult_canon_en: cfg.adult_canon_en,
        ..Default::default()
    };
    let model = pinned_local_model.unwrap_or(&cfg.selected_model);
    let (url, api_key, cloud_only) = if pinned_local_model.is_some() {
        ("", "", false)
    } else {
        (
            shortening_url(cfg, source, local_origin, &canon),
            cfg.unsloth_api_key.as_str(),
            cfg.cloud_only_no_local_fallback,
        )
    };
    match state
        .translator
        .translate_single_text_with_prompts(
            current_tr,
            target_lang,
            model,
            &cfg.local_fallback_model_multilang,
            cloud_only,
            url,
            api_key,
            &[],
            &shorten_prompt_cfg,
            false,
            None,
        )
        .await
    {
        Ok((s, res)) if !s.trim().is_empty() => {
            (s.trim().to_string(), res.blocks[0].translation_local)
        }
        _ => (current_tr.to_string(), local_origin),
    }
}

pub async fn shorten_block_text(
    State(state): State<Arc<AppState>>,
    Json(mut payload): Json<ShortenBlockPayload>,
) -> Response {
    let target_idx = payload
        .block_id
        .and_then(|bid| payload.blocks.iter().position(|b| b.id == bid));
    let current_tr = if let Some(idx) = target_idx {
        payload.blocks[idx].translated_text.trim().to_string()
    } else {
        payload.text.as_deref().unwrap_or("").trim().to_string()
    };
    if current_tr.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "В выбранном баббле нет текста для сокращения"})),
        )
            .into_response();
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .translation_snapshot();
    let t_lang = payload.target_lang.unwrap_or_else(|| "ru".to_string());
    let source = target_idx
        .map(|i| payload.blocks[i].original_text.as_str())
        .filter(|s| !s.trim().is_empty())
        .or(payload.original_text.as_deref())
        .unwrap_or("");
    let local = payload.translation_local
        || target_idx.is_some_and(|i| payload.blocks[i].translation_local);
    let (shortened, translation_local) =
        draft_shorten_text(&state, &cfg, &t_lang, &current_tr, source, local, None).await;
    if let Some(idx) = target_idx {
        payload.blocks[idx].translated_text = shortened.clone();
        payload.blocks[idx].translation_local = translation_local;
    }

    let mut version = Value::Null;
    let mut b64_img: Option<String> = None;
    let ret_img = payload.return_image.unwrap_or(false);
    let img_fmt = payload.image_format.unwrap_or_else(|| "webp".to_string());
    if let (Some(ref sp), Some(ref dp)) = (&payload.source_path, &payload.dest_path) {
        if reject_unc_path(Some(sp), "source_path").is_err()
            || reject_unc_path(Some(dp), "dest_path").is_err()
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail":"Недопустимый путь"})),
            )
                .into_response();
        }
        let src_p = PathBuf::from(sp.trim());
        let dst_p = PathBuf::from(dp.trim());
        if state.allowed_roots.is_within_allowed_roots(&src_p)
            && state.allowed_roots.is_within_allowed_roots(&dst_p)
            && src_p.is_file()
        {
            let expected = match store::edit_snapshot(&src_p, &dst_p, payload.expected_revision) {
                Ok(r) => r,
                Err(e) => return store::failure(e),
            };
            let source_stamp = store::stamp(&src_p);
            let st_clone = state.clone();
            let mut blks_clone = payload.blocks.clone();
            let up = payload.uppercase.unwrap_or(cfg.uppercase);
            let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size as i32);
            let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size as i32);
            let scale_pct = cfg.font_scale_pct;
            let def_font = cfg.resolve_default_font_path(&state.base_dir);
            let ovf = payload.overflow_mode.unwrap_or(cfg.overflow_mode);
            match tokio::task::spawn_blocking(move || -> Result<_, String> {
                let rgb = image::open(&src_p).map_err(|e| e.to_string())?.to_rgb8();
                let page_meta = dst_p
                    .parent()
                    .and_then(|dir| store::read(dir).ok())
                    .and_then(|m| store::key(&src_p).ok().map(|k| m["pages"][k].clone()))
                    .filter(Value::is_object);
                let prepared = crate::redraw_store::prepare_page_canvas(
                    &st_clone,
                    "Редактор · очистка",
                    Some(&src_p),
                    dst_p.parent(),
                    page_meta.as_ref(),
                    &rgb,
                    &blks_clone,
                    CleanOptions {
                        skip_untranslated: true,
                        shrink_cuda_arena: true,
                        ..Default::default()
                    },
                )?;
                let typo_sig = json!({
                    "min": min_fs,
                    "max": max_fs,
                    "scale": scale_pct,
                    "upper": up,
                    "ovf": ovf,
                });
                let page_sfx_layers = page_meta
                    .as_ref()
                    .map(crate::redraw_store::parse_page_sfx_layers)
                    .unwrap_or_default();
                let page_sfx_excl: Vec<miko_core::SfxExclusionRect> = page_meta
                    .as_ref()
                    .and_then(|pm| serde_json::from_value(pm["sfx_exclusions"].clone()).ok())
                    .unwrap_or_default();
                let (rr, _) = st_clone
                    .renderer
                    .render_page_with_sfx(
                        &prepared.canvas,
                        &mut blks_clone,
                        &page_sfx_layers,
                        &RenderOptions {
                            min_font_size: min_fs,
                            max_font_size: max_fs,
                            font_scale_pct: scale_pct,
                            uppercase: up,
                            overflow_mode: ovf,
                            default_font_path: def_font,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                let mut page = store::page_data(&blks_clone);
                page["target_lang"] = json!(t_lang);
                page["source_sha256"] = json!(prepared.source_sha256);
                page["composite_hash"] = json!(prepared.composite_hash);
                page["final_render_key"] =
                    json!(crate::redraw_store::compute_final_render_key_with_sfx(
                        &prepared.composite_hash,
                        &blks_clone,
                        &typo_sig,
                        &page_sfx_excl,
                        &page_sfx_layers,
                    ));
                let v = store::publish(
                    &src_p,
                    &dst_p,
                    expected,
                    &source_stamp,
                    page,
                    &store::encode(&dst_p, &rr.rendered)?,
                )?;
                let encoded = if ret_img {
                    crate::studio::encode_rgb_to_data_url(&rr.rendered, &img_fmt).ok()
                } else {
                    None
                };
                Ok((blks_clone, encoded, v))
            })
            .await
            {
                Ok(Ok((updated, maybe_b64, v))) => {
                    payload.blocks = updated;
                    b64_img = maybe_b64;
                    version = v;
                }
                Ok(Err(e)) => return store::failure(e),
                Err(e) => return store::failure(e),
            }
        } else {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail":"Путь страницы недоступен"})),
            )
                .into_response();
        }
    }

    Json(json!({
        "status": "ok",
        "version":version,
        "block_id": payload.block_id,
        "shortened_text": shortened,
        "translation_local": translation_local,
        "blocks": payload.blocks,
        "translated_image": b64_img,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct ChapterQaPayload {
    pub folder_path: String,
    pub target_lang: Option<String>,
    pub tiny_threshold_px: Option<i32>,
}

fn has_glued_dots(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if chars[i] == '.' && chars[i - 1].is_alphabetic() && chars[i + 1].is_alphabetic() {
            let left_two = i >= 2 && chars[i - 2].is_alphabetic();
            let right_two = i + 2 < chars.len() && chars[i + 2].is_alphabetic();
            if left_two || right_two {
                return true;
            }
        }
    }
    false
}

fn possible_name(s: &str) -> Option<&str> {
    let src = s.trim_end_matches(['…', '、', '。', '!', '?', '！', '？']);
    ((2..=4).contains(&src.chars().count())
        && src.len() < s.len()
        && src.chars().all(|c| matches!(c, '一'..='龯')))
    .then_some(src)
}

fn likely_ocr_noise(src: &str) -> bool {
    let trimmed = src.trim_matches(|c: char| !c.is_alphanumeric());
    trimmed.len() == 1
        && trimmed.as_bytes()[0].is_ascii_lowercase()
        && !matches!(trimmed, "a" | "i")
}

pub async fn chapter_qa_check(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ChapterQaPayload>,
) -> Response {
    let t_lang = payload.target_lang.unwrap_or_else(|| "en".to_string());
    let threshold = payload.tiny_threshold_px.unwrap_or(14);
    match chapter_qa_summary(&state, &payload.folder_path, &t_lang, threshold) {
        Ok(val) => Json(val).into_response(),
        Err((code, body)) => (code, Json(body)).into_response(),
    }
}

pub(crate) fn chapter_qa_summary(
    state: &AppState,
    folder_path: &str,
    target_lang: &str,
    tiny_threshold_px: i32,
) -> Result<Value, (StatusCode, Value)> {
    if let Err(err) = reject_unc_path(Some(folder_path), "folder_path") {
        return Err((StatusCode::BAD_REQUEST, json!({"detail": err.to_string()})));
    }
    let src_dir = folder_job::unwrap_source_folder(Path::new(folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&src_dir) {
        return Err((
            StatusCode::FORBIDDEN,
            json!({"detail": "Папка вне разрешённых директорий"}),
        ));
    }
    let t_lang = target_lang.to_string();
    let out_dir = folder_job::output_dir_for_folder(&src_dir, &t_lang);
    let images = folder_job::collect_folder_images(&src_dir);
    let manifest = folder_job::load_manifest(&out_dir);
    let threshold = tiny_threshold_px.clamp(9, 26);

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let is_en_canon = t_lang.trim().eq_ignore_ascii_case("en") && cfg.adult_canon_en;
    let locks: Vec<miko_core::GlossaryEntry> =
        serde_json::from_value(manifest["name_lock"].clone()).unwrap_or_default();
    let qa_glossary = crate::translation::glossary(state, &cfg, Some(&src_dir), &locks);
    let mut names = std::collections::BTreeMap::<String, Value>::new();
    let mut recovered = 0;
    let mut outside = 0;
    let mut blank = 0;
    let canon_db_opt = if is_en_canon {
        let ov = state.db.load_canon_overrides("en").unwrap_or_default();
        Some(miko_translator::merge_overrides(
            miko_translator::builtin_canon_en(),
            &ov,
        ))
    } else {
        None
    };

    let mut all_fs: Vec<i32> = Vec::new();
    let mut issues: Vec<Value> = Vec::new();
    let mut translated_pages = 0usize;

    for (idx, img_path) in images.iter().enumerate() {
        let fname = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let Some(raw_arr) = manifest["pages"][&fname]["blocks"].as_array() else {
            continue;
        };
        let Ok(blocks) = serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr.clone()))
        else {
            continue;
        };
        if store::current(&manifest["pages"][&fname], img_path)
            && folder_job::is_page_fully_translated_in_manifest(
                &manifest,
                &fname,
                &out_dir.join(&fname),
                &t_lang,
            )
        {
            translated_pages += 1;
        }

        let mut page_fs_list: Vec<i32> = blocks
            .iter()
            .filter(|b| !b.is_deleted && !b.translated_text.trim().is_empty())
            .filter_map(|b| b.font_size.or(b.rendered_font_size))
            .collect();
        page_fs_list.sort_unstable();
        let page_med = if page_fs_list.is_empty() {
            20
        } else {
            page_fs_list[page_fs_list.len() / 2]
        };

        if !blocks
            .iter()
            .any(|b| !b.is_deleted && !b.original_text.trim().is_empty())
        {
            blank += 1;
        }
        for (index, b) in blocks.iter().enumerate() {
            if b.is_deleted {
                continue;
            }
            let tr = b.translated_text.trim();
            let src = b.original_text.trim();
            recovered += usize::from(b.recovered_text);
            outside += usize::from(b.is_free_text);
            let mut flag = |kind: &str, reason: &str| {
                issues.push(json!({
                "page":fname,"page_index":idx+1,"source_path":img_path,"dest_path":out_dir.join(&fname),
                "block_id":b.id,"kind":kind,"reason":reason,"original_text":src,"text":tr
            }))
            };
            if let Some(other) = blocks[..index]
                .iter()
                .find(|prev| miko_ocr::pipeline::nested_duplicate(prev, b))
            {
                flag(
                    "duplicate",
                    &format!(
                        "Этот текст уже есть в рамке №{}. Проверьте наложение перед удалением.",
                        other.id
                    ),
                );
            }
            if likely_ocr_noise(src) {
                flag(
                    "ocr_noise",
                    "Одиночная латинская буква. Проверьте, есть ли здесь реплика.",
                );
            }
            if folder_job::uncertain_subject(src, tr) {
                flag("subject","К кому относится фраза? Проверьте, не перепутаны ли собеседник и тот, о ком говорят.");
            }
            if !tr.is_empty() && miko_translator::has_foreign_script_leak(tr, &t_lang) {
                flag("script", "В переводе остались символы другого языка.");
            }
            let mut found = std::collections::BTreeSet::new();
            if let Some([name, _]) = &b.furigana {
                found.insert(name.as_str());
            }
            if let Some(candidate) = possible_name(src) {
                found.insert(candidate);
            }
            for g in &locks {
                if !g.src.is_empty() && src.contains(&g.src) {
                    found.insert(&g.src);
                }
            }
            for name in found {
                if name.is_empty() || !src.contains(name) {
                    continue;
                }
                let entry = qa_glossary.iter().find(|g| g.src == name);
                let dst = entry.map(|g| g.dst.as_str()).unwrap_or("");
                if entry.is_some()
                    && miko_translator::filter_matching_glossary(&qa_glossary, &[src.into()])
                        .iter()
                        .all(|g| g.src != name)
                {
                    continue;
                }
                let item = names.entry(name.to_string()).or_insert_with(|| {
                    json!({
                        "src":name,"dst":dst,"note":entry.map(|g|&g.note),"readings":[],"uses":[]
                    })
                });
                if let Some([_, kana]) = b.furigana.as_ref().filter(|[k, _]| k == name) {
                    let list = item["readings"].as_array_mut().unwrap();
                    if !list.iter().any(|v| v == kana) {
                        list.push(json!(kana));
                    }
                    if list.len() > 1 {
                        flag(
                            "reading_conflict",
                            "В главе встречаются разные чтения этого имени. Проверьте фуригану.",
                        );
                    }
                }
                if let Some(uses) = item["uses"].as_array_mut() {
                    uses.push(json!({"page":fname,"page_index":idx+1,"block_id":b.id,"text":tr}));
                }
            }
            if tr.is_empty() || miko_translator::is_refusal_response(tr) {
                if folder_job::needs_translation(b, &t_lang) {
                    let reason = if tr.is_empty() {
                        "Отсутствует перевод реплики"
                    } else {
                        "Облако вернуло отказ/заглушку вместо перевода (требуется локальный доперевод)"
                    };
                    issues.push(json!({"page":fname,"page_index":idx+1,"source_path":img_path,"dest_path":out_dir.join(&fname),"block_id":b.id,"kind":"missing_translation","original_text":b.original_text,"text":tr,"reason":reason}));
                }
                continue;
            }
            let fs = b.font_size.or(b.rendered_font_size).unwrap_or(page_med);
            all_fs.push(fs);

            let bw = (b.bbox[2] - b.bbox[0]).max(1);
            let bh = (b.bbox[3] - b.bbox[1]).max(1);
            let area = (bw as usize) * (bh as usize);
            let chars = tr.chars().count();
            let glued = has_glued_dots(tr);
            let is_decent_bubble = bw >= 52 && bh >= 80 && area >= 5_200;
            let is_tiny = fs <= threshold && is_decent_bubble;
            let is_severe_drop = fs <= (page_med - 6).min(15) && bw >= 80 && bh >= 110;
            let is_crowded = fs <= threshold + 1 && chars > ((area / 210).max(24));

            if is_tiny || is_severe_drop || glued {
                let rec_fs = (page_med - 2).clamp((threshold + 2).clamp(15, 22), 22);
                let (kind, reason) = if glued {
                    (
                        "glued_dots",
                        format!("Склеенные точки без пробела ({fs} px в баббле {bw}×{bh} px)"),
                    )
                } else if is_crowded {
                    (
                        "crowded_bubble",
                        format!("Длинный текст ({chars} симв.) сжал шрифт до {fs} px в баббле {bw}×{bh} px — можно сжать фразу ИИ или поднять кегль"),
                    )
                } else {
                    (
                        "tiny_font",
                        format!("Мелкий шрифт {fs} px в баббле {bw}×{bh} px (средний по стр. {page_med} px)"),
                    )
                };
                issues.push(json!({
                    "page": fname,
                    "page_index": idx + 1,
                    "source_path": img_path.to_string_lossy(),
                    "dest_path": out_dir.join(&fname).to_string_lossy(),
                    "block_id": b.id,
                    "kind": kind,
                    "rendered_font_size": fs,
                    "recommended_font_size": rec_fs,
                    "bbox_size": format!("{bw}×{bh}"),
                    "is_crowded": is_crowded,
                    "text": tr,
                    "original_text": b.original_text,
                    "reason": reason,
                }));
            }

            if let Some(ref canon_db) = canon_db_opt {
                let qa = miko_translator::lint_pair(&b.original_text, tr, &qa_glossary, canon_db);
                if !qa.issues.is_empty() {
                    let primary_kind = qa.issues[0].kind.inspector_kind();
                    let suggested = if qa.text != tr {
                        Some(qa.text.clone())
                    } else {
                        None
                    };
                    let reason = qa
                        .issues
                        .iter()
                        .map(|i| i.message.as_str())
                        .collect::<Vec<_>>()
                        .join("; ");
                    issues.push(json!({
                        "page": fname,
                        "page_index": idx + 1,
                        "source_path": img_path.to_string_lossy(),
                        "dest_path": out_dir.join(&fname).to_string_lossy(),
                        "block_id": b.id,
                        "kind": primary_kind,
                        "suggested_text": suggested,
                        "needs_retry": qa.needs_retry,
                        "rendered_font_size": fs,
                        "recommended_font_size": fs,
                        "bbox_size": format!("{bw}×{bh}"),
                        "is_crowded": false,
                        "text": tr,
                        "original_text": b.original_text,
                        "reason": reason,
                    }));
                }
            }
        }
    }

    all_fs.sort_unstable();
    let median_fs = if all_fs.is_empty() {
        0
    } else {
        all_fs[all_fs.len() / 2]
    };
    let min_fs = all_fs.first().copied().unwrap_or(0);

    Ok(json!({
        "status": "ok",
        "total_pages": images.len(),
        "translated_pages": translated_pages,
        "quality_run":manifest.get("quality_run"),
        "characters":names.into_values().collect::<Vec<_>>(),
        "recovered":recovered,"outside":outside,"blank_pages":blank,
        "total_blocks": all_fs.len(),
        "median_font_size": median_fs,
        "min_rendered_font_size": min_fs,
        "threshold_px": threshold,
        "issues_count": issues.len(),
        "issues": issues,
    }))
}

/// MA-15.3: Visual pair finding produced by deterministic comparison of original vs published
/// output of a single verified revision & `output_sha256`.
#[derive(Debug, Clone)]
pub(crate) struct VisualPairFinding {
    pub category: &'static str, // "poor_cleaning" | "art_damage" | "seam_artifact"
    pub is_fact: bool,
    pub severity: &'static str, // "high" | "medium" | "low"
    pub block_id: Option<i64>,
    pub coords: [i32; 4],
    pub rule: &'static str,
    pub explanation: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub(crate) struct VisualPairAudit {
    pub checked: bool,
    pub unavailable_reason: Option<String>,
    #[allow(dead_code)]
    pub revision: u64,
    pub output_sha256: String,
    pub tiled_long_strip: bool,
    pub findings: Vec<VisualPairFinding>,
}

#[inline]
fn rgb_lum(r: u8, g: u8, b: u8) -> f32 {
    (77.0 * r as f32 + 150.0 * g as f32 + 29.0 * b as f32) / 256.0
}

fn band_lum_mean(img: &image::RgbImage, x0: i32, y0: i32, x1: i32, y1: i32) -> Option<f32> {
    let (w, h) = img.dimensions();
    let ax0 = x0.clamp(0, w as i32) as u32;
    let ay0 = y0.clamp(0, h as i32) as u32;
    let ax1 = x1.clamp(0, w as i32) as u32;
    let ay1 = y1.clamp(0, h as i32) as u32;
    if ax1 <= ax0 || ay1 <= ay0 {
        return None;
    }
    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    for y in ay0..ay1 {
        for x in ax0..ax1 {
            let p = img.get_pixel(x, y);
            sum += rgb_lum(p[0], p[1], p[2]) as f64;
            cnt += 1;
        }
    }
    (cnt > 0).then(|| (sum / cnt as f64) as f32)
}

fn measure_rect_seam_step(img: &image::RgbImage, rect: [i32; 4]) -> Option<f32> {
    let [x0, y0, x1, y1] = rect;
    if x1 - x0 < 12 || y1 - y0 < 12 {
        return None;
    }
    let band = 3i32;
    let mut diffs = Vec::with_capacity(4);
    if let (Some(o), Some(i)) = (
        band_lum_mean(img, x0, y0 - band, x1, y0),
        band_lum_mean(img, x0, y0, x1, y0 + band),
    ) {
        diffs.push((o - i).abs());
    }
    if let (Some(o), Some(i)) = (
        band_lum_mean(img, x0, y1, x1, y1 + band),
        band_lum_mean(img, x0, y1 - band, x1, y1),
    ) {
        diffs.push((o - i).abs());
    }
    if let (Some(o), Some(i)) = (
        band_lum_mean(img, x0 - band, y0, x0, y1),
        band_lum_mean(img, x0, y0, x0 + band, y1),
    ) {
        diffs.push((o - i).abs());
    }
    if let (Some(o), Some(i)) = (
        band_lum_mean(img, x1, y0, x1 + band, y1),
        band_lum_mean(img, x1 - band, y0, x1, y1),
    ) {
        diffs.push((o - i).abs());
    }
    if diffs.is_empty() {
        None
    } else {
        Some(diffs.iter().sum::<f32>() / diffs.len() as f32)
    }
}

/// MA-15.3: Deterministic comparison of original vs published output of ONE verified revision
/// with publication freshness check (`revision > 0`, `store::current`, `output_sha256` match).
/// Checks `art_damage`, `poor_cleaning`, and `seam_artifact` in bounded tiles (long-strip safe).
pub(crate) fn inspect_visual_pair_for_revision(
    src_dir: &Path,
    out_dir: &Path,
    manifest: &Value,
    page_name: &str,
    target_lang: &str,
) -> VisualPairAudit {
    let src_p = src_dir.join(page_name);
    let out_p = out_dir.join(page_name);
    let pval = &manifest["pages"][page_name];
    let rev = if pval.is_object() {
        store::revision(pval)
    } else {
        0
    };

    if rev == 0 || !pval.is_object() {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some(
                "Страница ещё не опубликована (revision=0) — визуальное сравнение недоступно"
                    .into(),
            ),
            revision: rev,
            output_sha256: String::new(),
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    }
    if !src_p.is_file() || !out_p.is_file() {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some(
                "Отсутствует исходник или опубликованный файл страницы — визуальное сравнение недоступно".into(),
            ),
            revision: rev,
            output_sha256: String::new(),
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    }
    if !store::current(pval, &src_p) {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some(
                "Исходный файл изменился относительно опубликованной ревизии (X03) — требуется перепубликация".into(),
            ),
            revision: rev,
            output_sha256: String::new(),
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    }
    let integrity = store::inspect_output_state(out_dir, manifest, page_name);
    if !matches!(
        integrity,
        store::OutputIntegrity::Verified | store::OutputIntegrity::LegacyOk
    ) {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some(format!(
                "Выходной файл не прошёл проверку целостности ({}) — визуальное сравнение отключено до восстановления",
                integrity.as_str()
            )),
            revision: rev,
            output_sha256: String::new(),
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    }
    let live_out_sha = crate::redraw_store::file_sha256(&out_p).unwrap_or_default();
    if let Some(exp_sha) = pval["output_sha256"].as_str().filter(|s| !s.is_empty()) {
        if exp_sha != live_out_sha {
            return VisualPairAudit {
                checked: false,
                unavailable_reason: Some(
                    "Хеш опубликованных байтов не совпадает с output_sha256 ревизии — отчёт устарел".into(),
                ),
                revision: rev,
                output_sha256: live_out_sha,
                tiled_long_strip: false,
                findings: Vec::new(),
            };
        }
    }

    let Ok(orig_img) = image::open(&src_p).map(|im| im.to_rgb8()) else {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some("Не удалось декодировать исходное изображение".into()),
            revision: rev,
            output_sha256: live_out_sha,
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    };
    let Ok(out_img) = image::open(&out_p).map(|im| im.to_rgb8()) else {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some("Не удалось декодировать опубликованное изображение".into()),
            revision: rev,
            output_sha256: live_out_sha,
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    };
    let (w, h) = orig_img.dimensions();
    if out_img.dimensions() != (w, h) || w == 0 || h == 0 {
        return VisualPairAudit {
            checked: false,
            unavailable_reason: Some(format!(
                "Размеры оригинала ({w}×{h}) и опубликованного вывода ({}×{}) не совпадают",
                out_img.width(),
                out_img.height()
            )),
            revision: rev,
            output_sha256: live_out_sha,
            tiled_long_strip: false,
            findings: Vec::new(),
        };
    }

    let blocks: Vec<TextBlock> = serde_json::from_value(pval["blocks"].clone()).unwrap_or_default();
    let (_, layers, sfx_exclusions) =
        crate::redraw_store::parse_page_layer_meta(pval).unwrap_or_default();
    let sfx_layers: Vec<miko_core::SfxLayerItem> =
        serde_json::from_value(pval["sfx_layers"].clone()).unwrap_or_default();

    // Build authorized edit rectangles (text blocks + enabled redraw layers + SFX layers)
    let mut allowed_rects: Vec<[i32; 4]> = Vec::new();
    for b in &blocks {
        if !b.is_deleted {
            allowed_rects.push([
                b.bbox[0] - 10,
                b.bbox[1] - 10,
                b.bbox[2] + 10,
                b.bbox[3] + 10,
            ]);
        }
    }
    for l in layers.iter().filter(|l| l.enabled) {
        allowed_rects.push([
            l.rect[0] as i32 - 6,
            l.rect[1] as i32 - 6,
            l.rect[2] as i32 + 6,
            l.rect[3] as i32 + 6,
        ]);
    }
    for s in &sfx_layers {
        allowed_rects.push([
            s.rect[0] as i32 - 8,
            s.rect[1] as i32 - 8,
            s.rect[2] as i32 + 8,
            s.rect[3] as i32 + 8,
        ]);
    }
    for sx in &sfx_exclusions {
        allowed_rects.push([
            sx.rect[0] as i32 - 6,
            sx.rect[1] as i32 - 6,
            sx.rect[2] as i32 + 6,
            sx.rect[3] as i32 + 6,
        ]);
    }

    let mut findings = Vec::new();
    let tiled_long_strip = h > 2048;

    // 1. ArtDamage: scan outside ALL authorized regions in bounded horizontal strips (<= 2048 px)
    let tile_h = 2048u32;
    let mut dmg_count = 0usize;
    let mut outside_total = 0usize;
    let mut dmg_x0 = i32::MAX;
    let mut dmg_y0 = i32::MAX;
    let mut dmg_x1 = 0i32;
    let mut dmg_y1 = 0i32;

    let mut y_start = 0u32;
    while y_start < h {
        let y_end = (y_start + tile_h).min(h);
        for y in y_start..y_end {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                if allowed_rects
                    .iter()
                    .any(|r| xi >= r[0] && xi < r[2] && yi >= r[1] && yi < r[3])
                {
                    continue;
                }
                outside_total += 1;
                let a = orig_img.get_pixel(x, y);
                let b = out_img.get_pixel(x, y);
                let d = (a[0] as i32 - b[0] as i32)
                    .abs()
                    .max((a[1] as i32 - b[1] as i32).abs())
                    .max((a[2] as i32 - b[2] as i32).abs());
                if d > 28 {
                    dmg_count += 1;
                    dmg_x0 = dmg_x0.min(xi);
                    dmg_y0 = dmg_y0.min(yi);
                    dmg_x1 = dmg_x1.max(xi + 1);
                    dmg_y1 = dmg_y1.max(yi + 1);
                }
            }
        }
        y_start = y_end;
    }

    let dmg_ratio = if outside_total > 0 {
        dmg_count as f64 / outside_total as f64
    } else {
        0.0
    };
    if dmg_count >= 48 && dmg_ratio >= 0.0005 {
        let is_fact = dmg_count >= 120 || dmg_ratio >= 0.002;
        findings.push(VisualPairFinding {
            category: "art_damage",
            is_fact,
            severity: if is_fact { "high" } else { "medium" },
            block_id: None,
            coords: [dmg_x0, dmg_y0, dmg_x1, dmg_y1],
            rule: "outside_authorized_diff",
            explanation: format!(
                "Обнаружены изменения рисунка вне всех рамок текста и слоёв ретуши: {dmg_count} px ({:.2}% области вне правок).",
                dmg_ratio * 100.0
            ),
            detail: format!(
                "page={page_name}, rev={rev}, outside_dmg_px={dmg_count}, ratio={dmg_ratio:.5}"
            ),
        });
    }

    // 2. PoorCleaning: detect untouched original dark ink surviving inside cleaned/translated blocks
    for b in &blocks {
        if b.is_deleted || crate::ai::qa::is_intentionally_preserved(b, target_lang) {
            continue;
        }
        let x0 = b.bbox[0].clamp(0, w as i32) as u32;
        let y0 = b.bbox[1].clamp(0, h as i32) as u32;
        let x1 = b.bbox[2].clamp(0, w as i32) as u32;
        let y1 = b.bbox[3].clamp(0, h as i32) as u32;
        let bw = x1.saturating_sub(x0);
        let bh = y1.saturating_sub(y0);
        if bw < 20 || bh < 20 {
            continue;
        }
        let has_tr = !b.translated_text.trim().is_empty();
        // When translation is rendered, inspect outer 5px inner rim (avoiding centered Russian glyphs);
        // when block has no rendered text, inspect entire interior.
        let margin = 5u32.min(bw / 4).min(bh / 4);
        let mut orig_dark = 0usize;
        let mut retained_dark = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                if has_tr
                    && x >= x0 + margin
                    && x < x1.saturating_sub(margin)
                    && y >= y0 + margin
                    && y < y1.saturating_sub(margin)
                {
                    continue;
                }
                let pa = orig_img.get_pixel(x, y);
                let pb = out_img.get_pixel(x, y);
                let la = rgb_lum(pa[0], pa[1], pa[2]);
                if la < 95.0 {
                    orig_dark += 1;
                    let lb = rgb_lum(pb[0], pb[1], pb[2]);
                    let d = (pa[0] as i32 - pb[0] as i32)
                        .abs()
                        .max((pa[1] as i32 - pb[1] as i32).abs())
                        .max((pa[2] as i32 - pb[2] as i32).abs());
                    if lb < 95.0 && d < 18 {
                        retained_dark += 1;
                    }
                }
            }
        }
        if orig_dark >= 40 {
            let ratio = retained_dark as f32 / orig_dark as f32;
            let min_ratio = if has_tr { 0.48 } else { 0.38 };
            let min_px = if has_tr { 50 } else { 40 };
            if retained_dark >= min_px && ratio >= min_ratio {
                let is_fact = ratio >= 0.62 && retained_dark >= 80;
                findings.push(VisualPairFinding {
                    category: "poor_cleaning",
                    is_fact,
                    severity: if is_fact { "high" } else { "medium" },
                    block_id: Some(b.id),
                    coords: b.bbox,
                    rule: "retained_source_ink",
                    explanation: format!(
                        "В области блока #{} сохранилось {:.0}% исходного тёмного контура ({retained_dark} из {orig_dark} px) — вероятна неполная очистка.",
                        b.id,
                        ratio * 100.0
                    ),
                    detail: format!(
                        "page={page_name}, rev={rev}, block={}, retained_px={retained_dark}/{orig_dark}",
                        b.id
                    ),
                });
            }
        }
    }

    // 3. SeamArtifact: check luminance step delta along enabled redraw layers & cleaned free-text rects
    let mut seam_targets: Vec<([i32; 4], Option<i64>, String)> = Vec::new();
    for l in layers.iter().filter(|l| l.enabled) {
        seam_targets.push((
            [
                l.rect[0] as i32,
                l.rect[1] as i32,
                l.rect[2] as i32,
                l.rect[3] as i32,
            ],
            None,
            format!("слоя ретуши {}", l.id),
        ));
    }
    for b in &blocks {
        if !b.is_deleted
            && b.is_free_text
            && !crate::ai::qa::is_intentionally_preserved(b, target_lang)
        {
            seam_targets.push((b.bbox, Some(b.id), format!("свободной надписи #{}", b.id)));
        }
    }
    for (rect, bid, label) in seam_targets {
        if let (Some(orig_step), Some(out_step)) = (
            measure_rect_seam_step(&orig_img, rect),
            measure_rect_seam_step(&out_img, rect),
        ) {
            let delta = (out_step - orig_step).abs();
            if delta >= 32.0 {
                let is_fact = delta >= 48.0;
                findings.push(VisualPairFinding {
                    category: "seam_artifact",
                    is_fact,
                    severity: if is_fact { "high" } else { "medium" },
                    block_id: bid,
                    coords: rect,
                    rule: "seam_luminance_step",
                    explanation: format!(
                        "Заметный резкий стык по границе {label}: скачок яркости Δ={delta:.1} относительно оригинала."
                    ),
                    detail: format!(
                        "page={page_name}, rev={rev}, orig_step={orig_step:.1}, out_step={out_step:.1}, delta={delta:.1}"
                    ),
                });
            }
        }
    }

    VisualPairAudit {
        checked: true,
        unavailable_reason: None,
        revision: rev,
        output_sha256: live_out_sha,
        tiled_long_strip,
        findings,
    }
}

#[derive(Debug, Deserialize)]
pub struct ChapterQaAutofixPayload {
    pub folder_path: String,
    pub target_lang: Option<String>,
    pub tiny_threshold_px: Option<i32>,
    pub min_target_fs: Option<i32>,
    pub shorten_crowded_ai: Option<bool>,
}

pub async fn chapter_qa_autofix(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ChapterQaAutofixPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let src_dir = folder_job::unwrap_source_folder(Path::new(payload.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&src_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    let t_lang = payload.target_lang.unwrap_or_else(|| "en".to_string());
    let out_dir = folder_job::output_dir_for_folder(&src_dir, &t_lang);
    let images = folder_job::collect_folder_images(&src_dir);
    let manifest = match store::read(&out_dir) {
        Ok(m) => m,
        Err(e) => return store::failure(e),
    };
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .translation_snapshot();
    let threshold = payload.tiny_threshold_px.unwrap_or(14).clamp(9, 26);
    let min_target = payload
        .min_target_fs
        .unwrap_or((threshold + 2).max(15))
        .clamp(12, 26);
    let use_ai_shorten = payload.shorten_crowded_ai.unwrap_or(false);

    let mut fixed_pages = 0usize;
    let mut fixed_blocks = 0usize;

    let is_en_canon = t_lang.trim().eq_ignore_ascii_case("en") && cfg.adult_canon_en;
    let qa_glossary = if is_en_canon {
        let global_g = state
            .db
            .load_glossary("global")
            .unwrap_or_else(|_| cfg.glossary.clone());
        let folder_g = state
            .db
            .load_glossary(&format!(
                "folder:{}",
                src_dir.to_string_lossy().trim().to_ascii_lowercase()
            ))
            .unwrap_or_default();
        let user_g = miko_translator::merge_glossaries(&global_g, &folder_g);
        let auto_lock: Vec<miko_core::GlossaryEntry> = manifest
            .get("name_lock")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        miko_translator::merge_glossaries(&auto_lock, &user_g)
    } else {
        Vec::new()
    };
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let canon =
        miko_translator::merge_overrides(miko_translator::builtin_canon_en(), &canon_overrides);
    let canon_db_opt = is_en_canon.then_some(&canon);

    for img_path in &images {
        let fname = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let Some(raw_arr) = manifest["pages"][&fname]["blocks"].as_array() else {
            continue;
        };
        let Ok(mut blocks) =
            serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr.clone()))
        else {
            continue;
        };

        let mut page_needs_fix = false;
        for b in &mut blocks {
            if b.is_deleted || b.translated_text.trim().is_empty() {
                continue;
            }
            if let Some(canon_db) = canon_db_opt {
                let qa = miko_translator::lint_pair(
                    &b.original_text,
                    &b.translated_text,
                    &qa_glossary,
                    canon_db,
                );
                if qa.text != b.translated_text.trim() {
                    b.translated_text = qa.text.clone();
                    page_needs_fix = true;
                    fixed_blocks += 1;
                }
                if qa.needs_retry && use_ai_shorten && !b.original_text.trim().is_empty() {
                    let hints: Vec<String> = qa
                        .issues
                        .iter()
                        .filter_map(|i| i.hint_for_retry.clone())
                        .collect();
                    let retry_cfg = miko_translator::PromptConfig {
                        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
                        anti_censorship: cfg.anti_censorship_prompt,
                        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
                        custom_system_prompt: cfg.custom_system_prompt.clone(),
                        custom_context_prompt: miko_translator::compose_context_with_series_hint(
                            &cfg.custom_context_prompt,
                            Some(&src_dir),
                        ),
                        adult_canon_en: cfg.adult_canon_en,
                        qa_hints: hints,
                        canon_overrides: canon_overrides.clone(),
                        ..Default::default()
                    };
                    if let Ok((retr, res)) = state
                        .translator
                        .translate_single_text_with_prompts(
                            &b.original_text,
                            &t_lang,
                            &cfg.selected_model,
                            &cfg.local_fallback_model_multilang,
                            cfg.cloud_only_no_local_fallback,
                            &cfg.unsloth_url,
                            &cfg.unsloth_api_key,
                            &qa_glossary,
                            &retry_cfg,
                            false,
                            Some(&state.db),
                        )
                        .await
                    {
                        if !retr.trim().is_empty() {
                            b.translated_text = retr.trim().to_string();
                            b.translation_local = res.blocks[0].translation_local;
                            page_needs_fix = true;
                            fixed_blocks += 1;
                        }
                    }
                }
            }

            let bw = (b.bbox[2] - b.bbox[0]).max(1);
            let bh = (b.bbox[3] - b.bbox[1]).max(1);
            let fs = b.font_size.or(b.rendered_font_size).unwrap_or(20);
            let glued = has_glued_dots(&b.translated_text);
            if (fs <= threshold && bw >= 52 && bh >= 80) || glued {
                page_needs_fix = true;
                fixed_blocks += 1;
                if glued {
                    b.translated_text =
                        miko_renderer::format_comic_typography(&b.translated_text, false);
                }
                // Если пользователь вручную зажал мелкий font_size — сбрасываем к Авто, чтобы сработал новый крупный укладчик
                if b.font_size.is_some_and(|f| f <= threshold) {
                    b.font_size = None;
                }
                if use_ai_shorten && b.translated_text.chars().count() > 28 {
                    let cur_line = b.translated_text.trim().to_string();
                    let shorten_sys = format!(
                        "Rewrite each input comic dialogue line in language '{t_lang}' to be ~35% shorter in character length for a narrow comic speech bubble while preserving the meaning and tone. Return ONLY the JSON mapping with shortened lines."
                    );
                    let shorten_prompt_cfg = miko_translator::PromptConfig {
                        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
                        canon_overrides: canon_overrides.clone(),
                        anti_censorship: cfg.anti_censorship_prompt,
                        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
                        custom_system_prompt: shorten_sys,
                        custom_context_prompt: cfg.custom_context_prompt.clone(),
                        adult_canon_en: cfg.adult_canon_en,
                        ..Default::default()
                    };
                    if let Ok((short_s, res)) = state
                        .translator
                        .translate_single_text_with_prompts(
                            &cur_line,
                            &t_lang,
                            &cfg.selected_model,
                            &cfg.local_fallback_model_multilang,
                            cfg.cloud_only_no_local_fallback,
                            shortening_url(&cfg, &b.original_text, b.translation_local, &canon),
                            &cfg.unsloth_api_key,
                            &[],
                            &shorten_prompt_cfg,
                            false,
                            None,
                        )
                        .await
                    {
                        if !short_s.trim().is_empty() {
                            b.translated_text = short_s.trim().to_string();
                            b.translation_local = res.blocks[0].translation_local;
                        }
                    }
                }
            }
        }

        if !page_needs_fix {
            continue;
        }

        let st_cr = state.clone();
        let src_p = img_path.clone();
        let dst_p = out_dir.join(&fname);
        let cfg_c = cfg.clone();
        let eff_min_fs = (cfg_c.min_font_size as i32).max(min_target - 1);
        let eff_max_fs = (cfg_c.max_font_size as i32).max(eff_min_fs + 4);

        let saved = &manifest["pages"][&fname];
        if !store::current(saved, &src_p) {
            return store::failure("Конфликт версий исходника");
        }
        let expected = store::revision(saved);
        let source_stamp = store::stamp(&src_p);
        let saved_owned = saved.clone();
        match tokio::task::spawn_blocking(move || -> Result<(), String> {
            let rgb = image::open(&src_p).map_err(|e| e.to_string())?.to_rgb8();
            let prepared = crate::redraw_store::prepare_page_canvas(
                &st_cr,
                "Редактор · очистка",
                Some(&src_p),
                dst_p.parent(),
                Some(&saved_owned),
                &rgb,
                &blocks,
                CleanOptions {
                    skip_untranslated: true,
                    shrink_cuda_arena: true,
                    ..Default::default()
                },
            )?;
            let def_font = cfg_c.resolve_default_font_path(&st_cr.base_dir);
            let page_sfx_layers = crate::redraw_store::parse_page_sfx_layers(&saved_owned);
            let (mut rr, _) = st_cr
                .renderer
                .render_page_with_sfx(
                    &prepared.canvas,
                    &mut blocks,
                    &page_sfx_layers,
                    &RenderOptions {
                        min_font_size: eff_min_fs,
                        max_font_size: eff_max_fs,
                        font_scale_pct: cfg_c.font_scale_pct,
                        uppercase: cfg_c.uppercase,
                        overflow_mode: cfg_c.overflow_mode.clone(),
                        default_font_path: def_font.clone(),
                    },
                )
                .map_err(|e| e.to_string())?;

            // Если какой-то крупный баббл всё ещё остался <= threshold (напр. сверхплотная фраза без AI),
            // мягко фиксируем ему читаемый кегль `min_target` с защитной белой обводкой
            let mut forced_any = false;
            for b in &mut blocks {
                let bw = (b.bbox[2] - b.bbox[0]).max(1);
                let bh = (b.bbox[3] - b.bbox[1]).max(1);
                if !b.is_deleted
                    && !b.translated_text.trim().is_empty()
                    && bw >= 62
                    && bh >= 95
                    && b.rendered_font_size.unwrap_or(20) <= threshold
                {
                    b.font_size = Some(min_target);
                    forced_any = true;
                }
            }
            if forced_any {
                let (rr2, _) = st_cr
                    .renderer
                    .render_page_with_sfx(
                        &prepared.canvas,
                        &mut blocks,
                        &page_sfx_layers,
                        &RenderOptions {
                            min_font_size: eff_min_fs,
                            max_font_size: eff_max_fs,
                            font_scale_pct: cfg_c.font_scale_pct,
                            uppercase: cfg_c.uppercase,
                            overflow_mode: "overflow".to_string(),
                            default_font_path: def_font,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                rr = rr2;
            }

            let mut data = store::page_data(&blocks);
            data["source_sha256"] = json!(prepared.source_sha256);
            data["composite_hash"] = json!(prepared.composite_hash);
            store::publish(
                &src_p,
                &dst_p,
                expected,
                &source_stamp,
                data,
                &store::encode(&dst_p, &rr.rendered)?,
            )?;
            Ok(())
        })
        .await
        {
            Ok(Ok(())) => fixed_pages += 1,
            Ok(Err(e)) => return store::failure(e),
            Err(e) => return store::failure(e),
        }
    }

    Json(json!({
        "status": "ok",
        "fixed_pages": fixed_pages,
        "fixed_blocks": fixed_blocks,
    }))
    .into_response()
}

#[test]
fn chapter_flags_suspicious_single_letters_and_name_calls() {
    assert!(likely_ocr_noise("j?"));
    assert!(!likely_ocr_noise("I!"));
    assert!(!likely_ocr_noise("…"));
    assert_eq!(possible_name("愛凛愛…?"), Some("愛凛愛"));
    assert_eq!(possible_name("懐宝!?"), Some("懐宝"));
    assert_eq!(possible_name("行くよ！"), None);
    assert!(folder_job::uncertain_subject(
        "というか邪魔になった後よろしく",
        "Actually you're in the way"
    ));
    assert!(!folder_job::uncertain_subject(
        "君が邪魔",
        "You're in the way"
    ));
}
