use crate::AppState;
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::{ImageFormat, RgbImage};
use miko_cleaner::{compute_clean_state_hash_opts, CleanOptions, RustCleanerEngine};
use miko_core::models::normalize_clean_bbox;
use miko_core::security::reject_unc_path;
use miko_core::TextBlock;
use miko_ocr::{OcrOptions, RustOcrEngine};
use miko_renderer::{
    auto_diamond_wrap_lines, measure_text_width, resolve_font_for_text, FontCache, RenderOptions,
};
use miko_translator::{merge_glossaries, TranslateBatchRequest};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

fn is_supported_ext(p: &Path) -> bool {
    p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp"
        )
    })
}

fn content_type_for_ext(p: &Path) -> &'static str {
    match p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        _ => "image/png",
    }
}

pub fn encode_rgb_to_data_url(img: &RgbImage, fmt: &str) -> Result<String, String> {
    let mut buf = Cursor::new(Vec::new());
    let f = fmt.trim().to_ascii_lowercase();
    let (img_fmt, mime) = match f.as_str() {
        "jpeg" | "jpg" => (ImageFormat::Jpeg, "image/jpeg"),
        "webp" => (ImageFormat::WebP, "image/webp"),
        _ => (ImageFormat::Png, "image/png"),
    };
    img.write_to(&mut buf, img_fmt)
        .map_err(|e| format!("Ошибка кодирования изображения: {e}"))?;
    Ok(format!(
        "data:{mime};base64,{}",
        B64.encode(buf.into_inner())
    ))
}

pub fn decode_base64_rgb(raw: &str) -> Result<RgbImage, String> {
    let payload = raw
        .trim()
        .split_once(',')
        .map(|(_, rhs)| rhs)
        .unwrap_or_else(|| raw.trim());
    let bytes = B64
        .decode(payload)
        .map_err(|e| format!("Некорректный base64 изображения: {e}"))?;
    let im = image::load_from_memory(&bytes)
        .map_err(|e| format!("Не удалось декодировать изображение: {e}"))?;
    if (im.width() as u64) * (im.height() as u64) > 40_000_000 {
        return Err("Изображение превышает лимит 40 Мпикс".to_string());
    }
    Ok(im.to_rgb8())
}

fn file_mtime_secs(p: &Path) -> i64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Deserialize)]
pub struct LocalImageQuery {
    pub path: String,
}

pub async fn local_image(
    State(state): State<Arc<AppState>>,
    Query(q): Query<LocalImageQuery>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&q.path), "path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let img_p = Path::new(q.path.trim());
    if !is_supported_ext(img_p) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Неподдерживаемый формат изображения"})),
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
    if !img_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Файл изображения не найден"})),
        )
            .into_response();
    }
    match tokio::fs::read(img_p).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, content_type_for_ext(img_p))], bytes).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct AutoDiamondWrapPayload {
    pub text: String,
    pub max_width_px: Option<f32>,
    pub font_size: Option<f32>,
    pub font_family: Option<String>,
}

pub async fn auto_diamond_wrap(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<AutoDiamondWrapPayload>,
) -> Json<Value> {
    let fs = payload.font_size.unwrap_or(20.0).clamp(8.0, 120.0);
    let max_w = payload.max_width_px.unwrap_or(220.0).clamp(40.0, 2000.0);
    let cache = FontCache::new();
    let font_opt = resolve_font_for_text(
        &state.base_dir.join("fonts"),
        &cache,
        payload.font_family.as_deref(),
        &payload.text,
    )
    .and_then(|p| cache.load_font(&p).ok());

    let lines = auto_diamond_wrap_lines(&payload.text, max_w, |s| match font_opt {
        Some(ref f) => measure_text_width(f, fs, s),
        None => (s.chars().count() as f32) * fs * 0.56,
    });
    let wrapped_text = lines.join("\n");
    Json(json!({
        "status": "ok",
        "wrapped_text": wrapped_text,
        "lines": lines,
    }))
}

#[derive(Debug, Deserialize)]
pub struct RetranslateSinglePayload {
    pub text: Option<String>,
    pub target_lang: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub folder_path: Option<String>,
    pub source_dir: Option<String>,
    pub source_path: Option<String>,
    pub dest_path: Option<String>,
    pub block_id: Option<i64>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
    #[serde(default)]
    pub blocks: Vec<TextBlock>,
}

pub async fn retranslate_single_block(
    State(state): State<Arc<AppState>>,
    Json(mut payload): Json<RetranslateSinglePayload>,
) -> Response {
    let eff_folder = payload
        .folder_path
        .clone()
        .or_else(|| payload.source_dir.clone());
    if let Some(ref fp) = eff_folder {
        if let Err(err) = reject_unc_path(Some(fp), "folder_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Some(ref sp) = payload.source_path {
        if let Err(err) = reject_unc_path(Some(sp), "source_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Some(ref dp) = payload.dest_path {
        if let Err(err) = reject_unc_path(Some(dp), "dest_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }

    let target_idx = payload
        .block_id
        .and_then(|bid| payload.blocks.iter().position(|b| b.id == bid));
    let src_text = if let Some(idx) = target_idx {
        payload.blocks[idx].original_text.trim().to_string()
    } else {
        payload.text.as_deref().unwrap_or("").trim().to_string()
    };
    if src_text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "У выбранного блока отсутствует исходный текст для перевода"})),
        )
            .into_response();
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let mut prompt_cfg = crate::prompt_config_from_app(&cfg);
    prompt_cfg.custom_context_prompt = miko_translator::compose_context_with_series_hint(
        &cfg.custom_context_prompt,
        eff_folder.as_deref().map(Path::new),
    );
    let global_g = state
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let folder_g = eff_folder
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|fp| {
            let src_dir = crate::folder_job::unwrap_source_folder(Path::new(fp.trim()));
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
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    prompt_cfg.canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();

    let auto_lock_g: Vec<miko_core::GlossaryEntry> = if cfg.name_lock {
        eff_folder
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|fp| {
                let src_dir = crate::folder_job::unwrap_source_folder(Path::new(fp.trim()));
                let out_dir = crate::folder_job::output_dir_for_folder(&src_dir, &t_lang);
                let man = crate::folder_job::load_manifest(&out_dir);
                man.get("name_lock")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let merged = merge_glossaries(&auto_lock_g, &merged);

    let (translated, res) = match state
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
            Some(&state.db),
        )
        .await
    {
        Ok(pair) => pair,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"detail": e.to_string()})),
            )
                .into_response()
        }
    };

    let Some(idx) = target_idx else {
        return Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": res.active_model,
        }))
        .into_response();
    };

    payload.blocks[idx].translated_text = translated.clone();
    payload.blocks[idx].is_deleted = false;
    payload.blocks[idx].skip_reason = None;
    let updated_blk = payload.blocks[idx].clone();

    let Some(raw_sp) = payload.source_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": res.active_model,
            "updated_block": updated_blk,
            "blocks": payload.blocks,
        }))
        .into_response();
    };

    let src_p = PathBuf::from(raw_sp);
    if !src_p.is_file() || !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Исходный файл страницы недоступен или вне разрешённых директорий"})),
        )
            .into_response();
    }
    let dest_p = payload
        .dest_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let base_dir = eff_folder
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| crate::folder_job::unwrap_source_folder(Path::new(s)))
                .unwrap_or_else(|| {
                    crate::folder_job::unwrap_source_folder(src_p.parent().unwrap_or(Path::new(".")))
                });
            let out_dir = crate::folder_job::output_dir_for_folder(&base_dir, &t_lang);
            let _ = state.allowed_roots.register_root(&out_dir);
            let fname = src_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("page.png");
            out_dir.join(fname)
        });
    let dest_parent = dest_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&dest_p);
    if !state.allowed_roots.is_within_allowed_roots(dest_parent) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь dest_path вне разрешённых директорий"})),
        )
            .into_response();
    }

    let mut blocks = payload.blocks;
    for b in &mut blocks {
        normalize_clean_bbox(b);
    }
    let st_clone = state.clone();
    let uppercase = payload.uppercase.unwrap_or(cfg.uppercase);
    let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size) as i32;
    let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size) as i32;
    let overflow_mode = payload
        .overflow_mode
        .unwrap_or_else(|| cfg.overflow_mode.clone());
    let ret_img = payload.return_image.unwrap_or(true);
    let img_fmt = payload.image_format.unwrap_or_else(|| "webp".to_string());
    let active_model = res.active_model;

    let render_out = tokio::task::spawn_blocking(move || -> Result<(Vec<TextBlock>, Option<String>, PathBuf), String> {
        let rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let src_str = src_p.to_string_lossy().to_string();
        let mtime = file_mtime_secs(&src_p);
        let mut cguard = st_clone
            .cleaner_engine
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cguard.is_none() {
            *cguard = Some(RustCleanerEngine::load(&st_clone.base_dir, true));
        }
        let clean_res = cguard
            .as_mut()
            .expect("cleaner init")
            .clean_image(
                &rgb,
                &blocks,
                &CleanOptions {
                    skip_untranslated: true,
                    ..Default::default()
                },
                Some(&src_str),
                mtime,
            )
            .map_err(|e| e.to_string())?;
        let default_font_path = cfg.resolve_default_font_path(&st_clone.base_dir);
        let render_res = st_clone
            .renderer
            .render_page(
                &clean_res.cleaned,
                &mut blocks,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: cfg.font_scale_pct,
                    uppercase,
                    overflow_mode,
                    default_font_path,
                },
            )
            .map_err(|e| e.to_string())?;
        if let Some(p) = dest_p.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        render_res
            .rendered
            .save(&dest_p)
            .map_err(|e| format!("Ошибка сохранения результата: {e}"))?;

        if let (Some(out_dir), Some(fname)) =
            (dest_p.parent(), src_p.file_name().and_then(|s| s.to_str()))
        {
            if crate::folder_job::manifest_path(out_dir).is_file() {
                let mut manifest = crate::folder_job::load_manifest(out_dir);
                let active_cnt = blocks.iter().filter(|b| !b.is_deleted).count();
                let free_cnt = blocks
                    .iter()
                    .filter(|b| b.is_free_text && !b.is_deleted)
                    .count();
                if manifest["pages"][fname].is_object() {
                    manifest["pages"][fname]["blocks"] = json!(blocks);
                    manifest["pages"][fname]["blocks_count"] = json!(active_cnt);
                    manifest["pages"][fname]["free_text_count"] = json!(free_cnt);
                } else {
                    manifest["pages"][fname] = json!({
                        "blocks_count": active_cnt,
                        "free_text_count": free_cnt,
                        "detected_lang": "ja",
                        "blocks": blocks,
                    });
                }
                let _ = crate::folder_job::save_manifest(out_dir, &manifest);
            }
        }
        let b64_opt = if ret_img {
            Some(encode_rgb_to_data_url(&render_res.rendered, &img_fmt)?)
        } else {
            None
        };
        Ok((blocks, b64_opt, dest_p))
    })
    .await;

    match render_out {
        Ok(Ok((blocks_done, b64_opt, dp))) => Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": active_model,
            "saved_output_path": dp.to_string_lossy(),
            "updated_block": updated_blk,
            "translated_image": b64_opt,
            "blocks": blocks_done,
        }))
        .into_response(),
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

#[derive(Debug, Deserialize)]
pub struct TranslatePayload {
    pub image: Option<String>,
    pub image_base64: Option<String>,
    pub image_url: Option<String>,
    pub page_url: Option<String>,
    pub lang: Option<String>,
    pub target_lang: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub detect_free_text: Option<bool>,
    pub text_filter_mode: Option<String>,
    pub skip_sfx: Option<bool>,
    pub skip_sighs: Option<bool>,
    pub min_text_length: Option<u32>,
    pub anti_censorship_prompt: Option<bool>,
    pub force_retranslate: Option<bool>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
    pub auto_save: Option<bool>,
    pub save_dir: Option<String>,
    pub chapter_title: Option<String>,
    pub page_index: Option<Value>,
}

struct PipelineRunRequest {
    rgb: RgbImage,
    src_file_hint: Option<PathBuf>,
    target_lang: String,
    model_override: Option<String>,
    uppercase: bool,
    min_fs: i32,
    max_fs: i32,
    overflow_mode: String,
    detect_free_text: bool,
    text_filter_mode: String,
    skip_sfx: bool,
    skip_sighs: bool,
    min_text_length: usize,
    anti_censorship_override: Option<bool>,
    use_cache: bool,
    image_format: String,
    return_image: bool,
}

async fn fetch_remote_rgb_image(image_url: &str, page_url: Option<&str>) -> Result<RgbImage, String> {
    if !miko_core::security::is_safe_public_http_url(image_url) {
        return Err("Недопустимый или локальный image_url".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout( std::time::Duration::from_secs(25))
        .connect_timeout(std::time::Duration::from_secs(8))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 {
                attempt.error("Слишком много перенаправлений")
            } else if !miko_core::security::is_safe_public_http_url(attempt.url().as_str()) {
                attempt.error("Перенаправление на локальный адрес запрещено")
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|e| format!("Ошибка HTTP-клиента: {e}"))?;

    let mut req = client.get(image_url.trim()).header(
        "User-Agent",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    );
    if let Some(ref_url) = page_url.map(str::trim).filter(|s| s.starts_with("http://") || s.starts_with("https://")) {
        req = req.header("Referer", ref_url);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Не удалось скачать изображение по URL: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Сервер изображения вернул HTTP {}", resp.status()));
    }
    if resp.content_length().is_some_and(|len| len > 25 * 1024 * 1024) {
        return Err("Удалённое изображение превышает лимит 25 МБ".to_string());
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("Ошибка чтения удалённого изображения: {e}"))?;
    if bytes.len() > 25 * 1024 * 1024 {
        return Err("Удалённое изображение превышает лимит 25 МБ".to_string());
    }
    let im = image::load_from_memory(&bytes)
        .map_err(|e| format!("Не удалось декодировать изображение: {e}"))?;
    if (im.width() as u64) * (im.height() as u64) > 40_000_000 {
        return Err("Изображение превышает лимит 40 Мпикс".to_string());
    }
    Ok(im.to_rgb8())
}

fn sanitize_folder_segment(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_alphanumeric() || matches!(ch, ' ' | '-' | '_' | '(' | ')' | '[' | ']') {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
        if out.chars().count() >= 64 {
            break;
        }
    }
    let trimmed = out.trim().trim_matches('.').trim_matches('_').trim();
    if trimmed.is_empty() {
        "Web_Manga".to_string()
    } else {
        trimmed.to_string()
    }
}

async fn run_full_rgb_pipeline(
    state: Arc<AppState>,
    req: PipelineRunRequest,
) -> Result<(Value, RgbImage, usize), String> {
    let PipelineRunRequest {
        rgb,
        src_file_hint,
        target_lang,
        model_override,
        uppercase,
        min_fs,
        max_fs,
        overflow_mode,
        detect_free_text,
        text_filter_mode,
        skip_sfx,
        skip_sighs,
        min_text_length,
        anti_censorship_override,
        use_cache,
        image_format,
        return_image,
    } = req;
    let t_total = Instant::now();
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let default_font_path = cfg.resolve_default_font_path(&state.base_dir);
    let scale_pct = cfg.font_scale_pct;
    let (w, h) = rgb.dimensions();

    // 1. OCR на GPU/CPU
    let st_ocr = state.clone();
    let rgb_ocr = rgb.clone();
    let min_tlen = min_text_length.max(1);
    let ocr_res = tokio::task::spawn_blocking(move || {
        let mut guard = st_ocr.ocr_engine.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let eng = RustOcrEngine::load(&st_ocr.base_dir, true).map_err(|e| e.to_string())?;
            *guard = Some(eng);
        }
        guard
            .as_mut()
            .expect("ocr initialized")
            .process_rgb_image(
                &rgb_ocr,
                &OcrOptions {
                    detect_free_text,
                    text_filter_mode,
                    min_text_length: min_tlen,
                    skip_sfx,
                    skip_sighs,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    // 2. Перевод батча (async HTTP + SQLite кэш)
    let model = model_override.unwrap_or_else(|| cfg.selected_model.clone());
    let review = crate::folder_job::local_review_enabled(&cfg, &model, &target_lang);
    let visual = review && cfg.use_image_context && model.starts_with("llamacpp::");
    if model.starts_with("llamacpp::") {
        state.translator.llamacpp().set_vision_enabled(visual);
    }
    let glossary = state.db.load_glossary("global").unwrap_or(cfg.glossary);
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();
    let qa_linter_mode = miko_translator::QaMode::from_str_lossy(&cfg.qa_linter_mode);
    let template = TranslateBatchRequest {
        blocks: Vec::new(),
        target_lang: target_lang.clone(),
        model,
        fallback_model: cfg.local_fallback_model_multilang,
        cloud_only_no_local_fallback: cfg.cloud_only_no_local_fallback,
        cloud_url: cfg.unsloth_url,
        cloud_api_key: cfg.unsloth_api_key,
        glossary,
        context_lines: Vec::new(),
        anti_censorship: anti_censorship_override.unwrap_or(cfg.anti_censorship_prompt),
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt,
        custom_system_prompt: cfg.custom_system_prompt,
        custom_context_prompt: miko_translator::compose_context_with_series_hint(
            &cfg.custom_context_prompt,
            src_file_hint.as_deref().and_then(|p| p.parent()),
        ),
        use_cache,
        adult_canon_en: cfg.adult_canon_en,
        chapter_brief: String::new(),
        lookahead_lines: Vec::new(),
        qa_linter_mode,
        canon_overrides,
        force_local_nsfw_bypass: false,
        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
        bypass_target_lang_skip: false,
        local_num_ctx: cfg.local_num_ctx,
        llamacpp_n_cpu_moe: cfg.llamacpp_n_cpu_moe,
    };
    let mut tr_res = state
        .translator
        .translate_blocks(
            TranslateBatchRequest {
                blocks: ocr_res.blocks,
                ..template.clone()
            },
            Some(&state.db),
        )
        .await
        .map_err(|e| e.to_string())?;

    if review {
        let full = cfg.ultra_proofread_mode == "full";
        let jpeg = if visual {
            crate::folder_job::page_thumbnail(&rgb)
        } else {
            None
        };
        let max_turns = (template.local_num_ctx as usize / 320).clamp(4, 24);
        for part in tr_res.blocks.chunks_mut(max_turns) {
            let editable: Vec<_> = part
                .iter()
                .map(|b| crate::folder_job::review_candidate(b, full))
                .collect();
            let mut result = state
                .translator
                .proofread_local_page(&template, part, &editable, jpeg.as_deref())
                .await;
            if result.is_err() && jpeg.is_some() {
                tracing::warn!("Вычитка по изображению недоступна, повтор по тексту");
                result = state
                    .translator
                    .proofread_local_page(&template, part, &editable, None)
                    .await;
            }
            if result.is_err() {
                tracing::warn!("Вычитка недоступна, сохраняем исходный перевод");
            }
        }
    }

    // 3. Очистка (Neural Seg CUDA + Harmonic SOR) + Рендер (ab_glyph)
    let st_cr = state.clone();
    let mut blocks_final = tr_res.blocks;
    let src_str = src_file_hint
        .as_ref()
        .map(|p| p.to_string_lossy().to_string());
    let src_mtime = src_file_hint.as_deref().map(file_mtime_secs).unwrap_or(0);

    let (rendered_img, clean_ep, blocks_out) = tokio::task::spawn_blocking(
        move || -> Result<(RgbImage, String, Vec<TextBlock>), String> {
            let mut cguard = st_cr
                .cleaner_engine
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if cguard.is_none() {
                *cguard = Some(RustCleanerEngine::load(&st_cr.base_dir, true));
            }
            let cleaner = cguard.as_mut().expect("cleaner init");
            let clean_res = cleaner
                .clean_image(
                    &rgb,
                    &blocks_final,
                    &CleanOptions {
                        use_cache: use_cache && src_str.is_some(),
                        skip_untranslated: true,
                        ..Default::default()
                    },
                    src_str.as_deref(),
                    src_mtime,
                )
                .map_err(|e| e.to_string())?;
            let ep = clean_res.timings.ep.clone();

            let render_res = st_cr
                .renderer
                .render_page(
                    &clean_res.cleaned,
                    &mut blocks_final,
                    &RenderOptions {
                        min_font_size: min_fs,
                        max_font_size: max_fs,
                        font_scale_pct: scale_pct,
                        uppercase,
                        overflow_mode,
                        default_font_path,
                    },
                )
                .map_err(|e| e.to_string())?;

            Ok((render_res.rendered, ep, blocks_final))
        },
    )
    .await
    .map_err(|e| e.to_string())??;

    let active_cnt = blocks_out.iter().filter(|b| !b.is_deleted).count();
    let free_cnt = blocks_out
        .iter()
        .filter(|b| b.is_free_text && !b.is_deleted)
        .count();
    let b64_img = if return_image {
        Some(encode_rgb_to_data_url(&rendered_img, &image_format)?)
    } else {
        None
    };

    if let Some(ref sp) = src_file_hint {
        let state_hash = compute_clean_state_hash_opts(
            &blocks_out,
            &sp.to_string_lossy(),
            src_mtime,
            9,
            miko_cleaner::CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        let _ = state
            .db
            .save_page_state(&sp.to_string_lossy(), &state_hash, &blocks_out);
    }

    let val = json!({
        "status": "ok",
        "runtime": "rust",
        "lang": "auto",
        "detected_lang": tr_res.detected_lang,
        "target_lang": target_lang,
        "ollama_model": tr_res.active_model,
        "inpaint_backend": format!("Rust Harmonic ({clean_ep})"),
        "image_size": [w, h],
        "processing_time_sec": (t_total.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
        "blocks_count": active_cnt,
        "free_text_blocks_count": free_cnt,
        "translated_image": b64_img,
        "blocks": blocks_out,
    });
    Ok((val, rendered_img, active_cnt))
}

pub async fn translate_page(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslatePayload>,
) -> Response {
    let raw_b64 = payload.image.or(payload.image_base64).unwrap_or_default();
    let rgb = if !raw_b64.trim().is_empty() {
        match decode_base64_rgb(&raw_b64) {
            Ok(im) => im,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))).into_response(),
        }
    } else if let Some(url) = payload
        .image_url
        .as_ref()
        .filter(|s| !s.trim().is_empty())
    {
        match fetch_remote_rgb_image(url, payload.page_url.as_deref()).await {
            Ok(im) => im,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))).into_response(),
        }
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Поле 'image' (base64) или 'image_url' обязательно"})),
        )
            .into_response();
    };

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .to_ascii_lowercase();
    let model = payload
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"));
    let should_auto_save = payload.auto_save.unwrap_or(false) && cfg.auto_save_web_pages;

    match run_full_rgb_pipeline(
        state.clone(),
        PipelineRunRequest {
            rgb,
            src_file_hint: None,
            target_lang: t_lang,
            model_override: model,
            uppercase: payload.uppercase.unwrap_or(cfg.uppercase),
            min_fs: payload.min_font_size.unwrap_or(cfg.min_font_size) as i32,
            max_fs: payload.max_font_size.unwrap_or(cfg.max_font_size) as i32,
            overflow_mode: payload
                .overflow_mode
                .unwrap_or_else(|| cfg.overflow_mode.clone()),
            detect_free_text: payload.detect_free_text.unwrap_or(cfg.detect_free_text),
            text_filter_mode: payload
                .text_filter_mode
                .unwrap_or_else(|| cfg.text_filter_mode.clone()),
            skip_sfx: payload.skip_sfx.unwrap_or(cfg.skip_sfx),
            skip_sighs: payload.skip_sighs.unwrap_or(cfg.skip_sighs),
            min_text_length: payload.min_text_length.unwrap_or(cfg.min_text_length) as usize,
            anti_censorship_override: payload.anti_censorship_prompt,
            use_cache: !payload.force_retranslate.unwrap_or(false),
            image_format: payload.image_format.unwrap_or_else(|| "png".to_string()),
            return_image: payload.return_image.unwrap_or(true),
        },
    )
    .await
    {
        Ok((mut val, rendered_img, active_cnt)) => {
            if active_cnt > 0 && should_auto_save {
                let default_root = PathBuf::from(&cfg.web_save_dir);
                let base_save = payload
                    .save_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && reject_unc_path(Some(s), "save_dir").is_ok())
                    .map(PathBuf::from)
                    .filter(|p| p == &default_root || state.allowed_roots.is_within_allowed_roots(p))
                    .unwrap_or(default_root);
                let chapter_seg = sanitize_folder_segment(
                    payload.chapter_title.as_deref().unwrap_or("Web_Manga"),
                );
                let idx_num = payload
                    .page_index
                    .as_ref()
                    .and_then(|v| {
                        v.as_u64()
                            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                    })
                    .unwrap_or(1)
                    .clamp(1, 99_999);
                let chapter_dir = base_save.join(chapter_seg);
                if std::fs::create_dir_all(&chapter_dir).is_ok() {
                    let _ = state.allowed_roots.register_root(&base_save);
                    let out_file = chapter_dir.join(format!("{idx_num:03}.png"));
                    if rendered_img.save(&out_file).is_ok() {
                        val["saved_output_path"] = json!(out_file.to_string_lossy());
                    }
                }
            }
            Json(val).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct TranslatePageFilePayload {
    pub source_path: Option<String>,
    pub file_path: Option<String>,
    pub source_dir: Option<String>,
    pub dest_path: Option<String>,
    pub target_lang: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub detect_free_text: Option<bool>,
    pub text_filter_mode: Option<String>,
    pub skip_sfx: Option<bool>,
    pub skip_sighs: Option<bool>,
    pub min_text_length: Option<u32>,
    pub anti_censorship_prompt: Option<bool>,
    pub force_retranslate: Option<bool>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
}

pub async fn translate_page_file(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslatePageFilePayload>,
) -> Response {
    let had_file_path_alias = payload.file_path.as_ref().is_some_and(|s| !s.trim().is_empty());
    let Some(raw_src) = payload
        .source_path
        .as_deref()
        .or(payload.file_path.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Поле 'source_path' (или 'file_path') обязательно"})),
        )
            .into_response();
    };
    if let Err(err) = reject_unc_path(Some(raw_src), "source_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if let Some(ref sd) = payload.source_dir {
        if let Err(err) = reject_unc_path(Some(sd), "source_dir") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Some(ref dp) = payload.dest_path {
        if let Err(err) = reject_unc_path(Some(dp), "dest_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let src_p = PathBuf::from(raw_src);
    if !src_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Исходный файл не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь source_path вне разрешённых директорий"})),
        )
            .into_response();
    }
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .to_ascii_lowercase();

    let dest_opt: Option<PathBuf> = if let Some(dp) = payload.dest_path.as_ref().filter(|s| !s.trim().is_empty()) {
        let dest_p = PathBuf::from(dp.trim());
        let parent_chk = dest_p
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&dest_p);
        if !state.allowed_roots.is_within_allowed_roots(parent_chk) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail": "Путь dest_path вне разрешённых директорий"})),
            )
                .into_response();
        }
        Some(dest_p)
    } else if let Some(raw_sd) = payload
        .source_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let src_dir = crate::folder_job::unwrap_source_folder(Path::new(raw_sd));
        if !state.allowed_roots.is_within_allowed_roots(&src_dir) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail": "Путь source_dir вне разрешённых директорий"})),
            )
                .into_response();
        }
        let out_dir = crate::folder_job::output_dir_for_folder(&src_dir, &t_lang);
        let _ = state.allowed_roots.register_root(&out_dir);
        let fname = src_p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("page.png");
        Some(out_dir.join(fname))
    } else if had_file_path_alias {
        let parent_src = crate::folder_job::unwrap_source_folder(
            src_p.parent().unwrap_or(Path::new(".")),
        );
        let out_dir = crate::folder_job::output_dir_for_folder(&parent_src, &t_lang);
        let _ = state.allowed_roots.register_root(&out_dir);
        let fname = src_p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("page.png");
        Some(out_dir.join(fname))
    } else {
        None
    };

    let rgb = match image::open(&src_p) {
        Ok(im) => im.to_rgb8(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": format!("Ошибка чтения изображения: {e}")})),
            )
                .into_response()
        }
    };
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let up_flag = payload.uppercase.unwrap_or(cfg.uppercase);
    let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size) as i32;
    let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size) as i32;

    match run_full_rgb_pipeline(
        state,
        PipelineRunRequest {
            rgb,
            src_file_hint: Some(src_p.clone()),
            target_lang: t_lang,
            model_override: payload
                .ollama_model
                .or(payload.model)
                .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto")),
            uppercase: up_flag,
            min_fs,
            max_fs,
            overflow_mode: payload
                .overflow_mode
                .unwrap_or_else(|| cfg.overflow_mode.clone()),
            detect_free_text: payload.detect_free_text.unwrap_or(cfg.detect_free_text),
            text_filter_mode: payload
                .text_filter_mode
                .unwrap_or_else(|| cfg.text_filter_mode.clone()),
            skip_sfx: payload.skip_sfx.unwrap_or(cfg.skip_sfx),
            skip_sighs: payload.skip_sighs.unwrap_or(cfg.skip_sighs),
            min_text_length: payload.min_text_length.unwrap_or(cfg.min_text_length) as usize,
            anti_censorship_override: payload.anti_censorship_prompt,
            use_cache: !payload.force_retranslate.unwrap_or(false),
            image_format: payload.image_format.unwrap_or_else(|| "png".to_string()),
            return_image: payload.return_image.unwrap_or(false),
        },
    )
    .await
    {
        Ok((mut val, rendered_img, active_cnt)) => {
            if let Some(dp) = dest_opt {
                if let Some(parent) = dp.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if rendered_img.save(&dp).is_ok() {
                    val["saved_output_path"] = json!(dp.to_string_lossy());
                    if let (Some(out_dir), Some(fname)) =
                        (dp.parent(), src_p.file_name().and_then(|s| s.to_str()))
                    {
                        if crate::folder_job::manifest_path(out_dir).is_file()
                            || payload.source_dir.is_some()
                        {
                            let mut manifest = crate::folder_job::load_manifest(out_dir);
                            let free_cnt = val["free_text_blocks_count"].as_u64().unwrap_or(0);
                            manifest["pages"][fname] = json!({
                                "blocks_count": active_cnt,
                                "free_text_count": free_cnt,
                                "detected_lang": val["detected_lang"].as_str().unwrap_or("ja"),
                                "model": val["ollama_model"].as_str().unwrap_or(""),
                                "uppercase": up_flag,
                                "min_font_size": min_fs,
                                "max_font_size": max_fs,
                                "blocks": val["blocks"],
                            });
                            let _ = crate::folder_job::save_manifest(out_dir, &manifest);
                        }
                    }
                }
            }
            Json(val).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct SaveEditedPagePayload {
    pub source_path: String,
    pub dest_path: Option<String>,
    pub blocks: Vec<TextBlock>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub font_scale_pct: Option<u32>,
    pub default_font: Option<String>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
}

pub async fn save_edited_page(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SaveEditedPagePayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.source_path), "source_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if let Some(ref dp) = payload.dest_path {
        if let Err(err) = reject_unc_path(Some(dp), "dest_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let src_p = PathBuf::from(payload.source_path.trim());
    if !src_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Исходный файл не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь source_path вне разрешённых директорий"})),
        )
            .into_response();
    }
    let dest_p = payload
        .dest_path
        .as_ref()
        .map(|s| PathBuf::from(s.trim()))
        .unwrap_or_else(|| src_p.with_extension("edited.png"));
    let dest_parent = dest_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&dest_p);
    if !state.allowed_roots.is_within_allowed_roots(dest_parent) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь dest_path вне разрешённых директорий"})),
        )
            .into_response();
    }

    let mut blocks = payload.blocks;
    for b in &mut blocks {
        normalize_clean_bbox(b);
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let st_clone = state.clone();
    let src_clone = src_p.clone();
    let dest_clone = dest_p.clone();
    let uppercase = payload.uppercase.unwrap_or(cfg.uppercase);
    let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size) as i32;
    let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size) as i32;
    let overflow_override = payload.overflow_mode.clone();
    let scale_pct = payload.font_scale_pct.unwrap_or(cfg.font_scale_pct);
    let explicit_default_font = payload.default_font.clone();
    let ret_img = payload.return_image.unwrap_or(false);
    let img_fmt = payload.image_format.unwrap_or_else(|| "png".to_string());

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let rgb = image::open(&src_clone)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let src_str = src_clone.to_string_lossy().to_string();
        let mtime = file_mtime_secs(&src_clone);

        let mut cguard = st_clone
            .cleaner_engine
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cguard.is_none() {
            *cguard = Some(RustCleanerEngine::load(&st_clone.base_dir, true));
        }
        let clean_res = cguard
            .as_mut()
            .expect("cleaner init")
            .clean_image(
                &rgb,
                &blocks,
                &CleanOptions {
                    skip_untranslated: true,
                    ..Default::default()
                },
                Some(&src_str),
                mtime,
            )
            .map_err(|e| e.to_string())?;

        let default_font_path = if let Some(ref df) = explicit_default_font {
            let mut tmp_cfg = cfg.clone();
            tmp_cfg.default_font = df.clone();
            tmp_cfg.resolve_default_font_path(&st_clone.base_dir)
        } else {
            cfg.resolve_default_font_path(&st_clone.base_dir)
        };
        let render_res = st_clone
            .renderer
            .render_page(
                &clean_res.cleaned,
                &mut blocks,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: scale_pct,
                    uppercase,
                    overflow_mode: overflow_override.unwrap_or(cfg.overflow_mode),
                    default_font_path,
                },
            )
            .map_err(|e| e.to_string())?;

        if let Some(p) = dest_clone.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        render_res
            .rendered
            .save(&dest_clone)
            .map_err(|e| format!("Ошибка сохранения результата: {e}"))?;

        // Синхронизируем правки текста и шрифта прямо в `.translation_state.json`, если страница принадлежит папке перевода
        if let (Some(out_dir), Some(fname)) = (
            dest_clone.parent(),
            src_clone.file_name().and_then(|s| s.to_str()),
        ) {
            if crate::folder_job::manifest_path(out_dir).is_file() {
                let mut manifest = crate::folder_job::load_manifest(out_dir);
                let free_cnt = blocks
                    .iter()
                    .filter(|b| b.is_free_text && !b.is_deleted)
                    .count();
                if manifest["pages"][fname].is_object() {
                    manifest["pages"][fname]["blocks"] = json!(blocks);
                    manifest["pages"][fname]["blocks_count"] = json!(blocks.len());
                    manifest["pages"][fname]["free_text_count"] = json!(free_cnt);
                    manifest["pages"][fname]["uppercase"] = json!(uppercase);
                    manifest["pages"][fname]["min_font_size"] = json!(min_fs);
                    manifest["pages"][fname]["max_font_size"] = json!(max_fs);
                } else {
                    manifest["pages"][fname] = json!({
                        "blocks_count": blocks.len(),
                        "free_text_count": free_cnt,
                        "detected_lang": "ja",
                        "uppercase": uppercase,
                        "min_font_size": min_fs,
                        "max_font_size": max_fs,
                        "blocks": blocks,
                    });
                }
                let _ = crate::folder_job::save_manifest(out_dir, &manifest);
            }
        }

        let hash = compute_clean_state_hash_opts(
            &blocks,
            &src_str,
            mtime,
            9,
            miko_cleaner::CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        let _ = st_clone.db.save_page_state(&src_str, &hash, &blocks);

        let b64_opt = if ret_img {
            Some(encode_rgb_to_data_url(&render_res.rendered, &img_fmt)?)
        } else {
            None
        };

        Ok(json!({
            "status": "ok",
            "runtime": "rust",
            "saved_output_path": dest_clone.to_string_lossy(),
            "blocks_rendered": render_res.blocks_rendered,
            "clean_timings": clean_res.timings,
            "render_timings": render_res.timings,
            "translated_image": b64_opt,
            "blocks": blocks,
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
