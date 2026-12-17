use crate::page_store as store;
use crate::{bootstrap, folder_job, AppState};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use miko_cleaner::{CleanOptions, RustCleanerEngine};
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
            let path_str = raw_path.strip_prefix(r"\\?\").unwrap_or(&raw_path).to_string();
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
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_default();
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
        let lease = manager
            .acquire_device(format!("Удаление GGUF · {rel}"))
            .await;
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
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap_or_default();
    let res = client
        .delete("http://127.0.0.1:11434/api/delete")
        .json(&json!({ "name": clean }))
        .send()
        .await;
    match res {
        Ok(r) if r.status().is_success() => {
            Json(json!({"status": "ok", "deleted": clean})).into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": format!("Ollama вернула HTTP {}", r.status())})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": format!("Ошибка связи с Ollama: {e}")})),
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
    let overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let canon = miko_translator::merge_overrides(miko_translator::builtin_canon_en(), &overrides);
    let shorten_sys = format!(
        "Rewrite each input comic dialogue line in language '{t_lang}' to be ~30% shorter in character length while preserving the exact meaning, character voice, and emotional tone. Return ONLY the JSON mapping with shortened lines."
    );
    let shorten_prompt_cfg = miko_translator::PromptConfig {
        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
        canon_overrides: overrides,
        anti_censorship: cfg.anti_censorship_prompt,
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
        custom_system_prompt: shorten_sys,
        custom_context_prompt: cfg.custom_context_prompt.clone(),
        adult_canon_en: cfg.adult_canon_en,
        ..Default::default()
    };
    let local = payload.translation_local
        || target_idx.is_some_and(|i| payload.blocks[i].translation_local);
    let (shortened, translation_local) = match state
        .translator
        .translate_single_text_with_prompts(
            &current_tr,
            &t_lang,
            &cfg.selected_model,
            &cfg.local_fallback_model_multilang,
            cfg.cloud_only_no_local_fallback,
            shortening_url(&cfg, source, local, &canon),
            &cfg.unsloth_api_key,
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
        _ => (current_tr.clone(), local),
    };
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
                let _device =
                    st_clone.admit_onnx("Редактор · очистка", crate::resources::Engine::Cleaner)?;
                let mut cguard = st_clone
                    .cleaner_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if cguard.is_none() {
                    *cguard = Some(RustCleanerEngine::load(&st_clone.base_dir, true));
                }
                let src_s = src_p.to_string_lossy().to_string();
                let cl = cguard
                    .as_mut()
                    .expect("cleaner")
                    .clean_image(
                        &rgb,
                        &blks_clone,
                        &CleanOptions {
                            skip_untranslated: true,
                            ..Default::default()
                        },
                        Some(&src_s),
                        folder_job::file_stamp_ns(&src_p),
                    )
                    .map_err(|e| e.to_string())?;
                let rr = st_clone
                    .renderer
                    .render_page(
                        &cl.cleaned,
                        &mut blks_clone,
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
    let manifest = folder_job::load_manifest(&out_dir);
    let threshold = payload.tiny_threshold_px.unwrap_or(14).clamp(9, 26);

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let is_en_canon = t_lang.trim().eq_ignore_ascii_case("en") && cfg.adult_canon_en;
    let locks: Vec<miko_core::GlossaryEntry> =
        serde_json::from_value(manifest["name_lock"].clone()).unwrap_or_default();
    let qa_glossary = crate::translation::glossary(&state, &cfg, Some(&src_dir), &locks);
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

    Json(json!({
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
    .into_response()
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
        match tokio::task::spawn_blocking(move || -> Result<(), String> {
            let rgb = image::open(&src_p).map_err(|e| e.to_string())?.to_rgb8();
            let _device =
                st_cr.admit_onnx("Редактор · очистка", crate::resources::Engine::Cleaner)?;
            let mut cg = st_cr
                .cleaner_engine
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if cg.is_none() {
                *cg = Some(RustCleanerEngine::load(&st_cr.base_dir, true));
            }
            let src_s = src_p.to_string_lossy().to_string();
            let cl = cg
                .as_mut()
                .expect("cleaner")
                .clean_image(
                    &rgb,
                    &blocks,
                    &CleanOptions {
                        skip_untranslated: true,
                        ..Default::default()
                    },
                    Some(&src_s),
                    folder_job::file_stamp_ns(&src_p),
                )
                .map_err(|e| e.to_string())?;
            let def_font = cfg_c.resolve_default_font_path(&st_cr.base_dir);
            let mut rr = st_cr
                .renderer
                .render_page(
                    &cl.cleaned,
                    &mut blocks,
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
                rr = st_cr
                    .renderer
                    .render_page(
                        &cl.cleaned,
                        &mut blocks,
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
            }

            store::publish(
                &src_p,
                &dst_p,
                expected,
                &source_stamp,
                store::page_data(&blocks),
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
