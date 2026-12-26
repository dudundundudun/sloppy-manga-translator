use crate::page_store as store;
use crate::translation;
use crate::AppState;
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::{ImageFormat, RgbImage};
use miko_core::models::normalize_clean_bbox;
use miko_core::security::reject_unc_path;
use miko_core::TextBlock;
use miko_ocr::OcrOptions;
use miko_renderer::{
    auto_diamond_wrap_lines, measure_text_width, resolve_font_for_text, FontCache, RenderOptions,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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

pub(crate) const MAX_IMAGE_BYTES: usize = 25 * 1024 * 1024;
pub fn decode_base64_rgb(raw: &str) -> Result<RgbImage, String> {
    let payload = raw
        .trim()
        .split_once(',')
        .map(|(_, rhs)| rhs)
        .unwrap_or_else(|| raw.trim());
    if payload.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err("Лимит изображения 25 МиБ".into());
    }
    let bytes = B64
        .decode(payload)
        .map_err(|e| format!("Некорректный base64 изображения: {e}"))?;
    decode_image_bytes(&bytes)
}
pub(crate) fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err("Лимит изображения 25 МиБ".into());
    }
    let (w, h) = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_dimensions()
        .map_err(|e| format!("Не удалось прочитать размеры изображения. {e}"))?;
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 40_000_000 {
        return Err("Неверные размеры изображения или превышен лимит 40 Мпикс".into());
    }
    Ok(image::load_from_memory(bytes)
        .map_err(|e| format!("Не удалось декодировать изображение. {e}"))?
        .to_rgb8())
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
    #[serde(flatten)]
    pub options: translation::Options,
    pub use_vlm_ocr: Option<bool>,
    pub text: Option<String>,
    pub target_lang: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub folder_path: Option<String>,
    pub source_dir: Option<String>,
    pub source_path: Option<String>,
    pub expected_revision: Option<u64>,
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

/// Чистый расчёт черновика переперевода одной реплики без записи на диск (MA-06.1).
pub(crate) async fn draft_retranslate_block(
    state: &AppState,
    cfg: &miko_core::AppConfig,
    src: Option<&Path>,
    folder: Option<&Path>,
    target_lang: &str,
    model: String,
    src_text: &str,
) -> Result<
    (
        String,
        miko_translator::TranslateBatchResult,
        miko_translator::TranslateBatchRequest,
    ),
    miko_translator::TranslatorError,
> {
    let req = translation::for_page(state, cfg, src, folder, target_lang, model, true);
    let (translated, res) = translation::manual(state, req.clone(), src_text).await?;
    Ok((translated, res, req))
}

/// Публикует подтверждённую правку одной реплики через `page_store` с проверкой `expected_revision`,
/// перерисовывает страницу и возвращает новую ревизию вместе с обновлёнными блоками (MA-06.4).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn publish_single_block_edit(
    state: Arc<AppState>,
    src_p: PathBuf,
    dest_p: PathBuf,
    target_lang: String,
    expected_revision: u64,
    block_id: i64,
    new_text: String,
    translation_local: bool,
) -> Result<Value, (StatusCode, Value)> {
    if !src_p.is_file() || !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err((
            StatusCode::FORBIDDEN,
            json!({"detail": "Исходный файл страницы недоступен или вне разрешённых директорий"}),
        ));
    }
    let dest_parent = dest_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&dest_p);
    if !state.allowed_roots.is_within_allowed_roots(dest_parent) {
        return Err((
            StatusCode::FORBIDDEN,
            json!({"detail": "Путь назначения вне разрешённых директорий"}),
        ));
    }
    let out_dir = dest_parent.to_path_buf();
    let page_name = src_p
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                json!({"detail": "Неверное имя файла"}),
            )
        })?
        .to_string();

    let expected = store::edit_snapshot(&src_p, &dest_p, Some(expected_revision)).map_err(|e| {
        let code = if e.starts_with("Конфликт") {
            StatusCode::CONFLICT
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        (code, json!({"detail": e}))
    })?;
    let manifest = store::read(&out_dir).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": e.to_string()}),
        )
    })?;
    let page_meta = manifest
        .get("pages")
        .and_then(|p| p.get(&page_name))
        .ok_or_else(|| {
            (
                StatusCode::CONFLICT,
                json!({"detail": "Страница отсутствует в манифесте главы"}),
            )
        })?;
    let mut blocks: Vec<TextBlock> =
        serde_json::from_value(page_meta["blocks"].clone()).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"detail": e.to_string()}),
            )
        })?;
    let Some(target) = blocks
        .iter_mut()
        .find(|b| b.id == block_id && !b.is_deleted)
    else {
        return Err((
            StatusCode::NOT_FOUND,
            json!({"detail": "Реплика не найдена на странице"}),
        ));
    };
    let before_text = target.translated_text.clone();
    target.translated_text = new_text.clone();
    target.translation_local |= translation_local;
    target.skip_reason = None;
    for b in &mut blocks {
        normalize_clean_bbox(b);
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let source_stamp = store::stamp(&src_p);
    let page_meta_owned = page_meta.clone();
    let st_clone = state.clone();
    let lang_clone = target_lang.clone();

    let published =
        tokio::task::spawn_blocking(move || -> Result<(Vec<TextBlock>, Value), String> {
            let rgb = image::open(&src_p)
                .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
                .to_rgb8();
            let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
            clean_opts.shrink_cuda_arena = true;
            let prepared = crate::redraw_store::prepare_page_canvas(
                &st_clone,
                "Редактор · очистка",
                Some(&src_p),
                dest_p.parent(),
                Some(&page_meta_owned),
                &rgb,
                &blocks,
                clean_opts,
            )?;
            let mut style = cfg.clone();
            if let Some(font) = page_meta_owned["default_font"].as_str() {
                style.default_font = font.to_owned();
            }
            let render_opts = RenderOptions {
                min_font_size: page_meta_owned["min_font_size"]
                    .as_i64()
                    .unwrap_or(cfg.min_font_size as i64) as i32,
                max_font_size: page_meta_owned["max_font_size"]
                    .as_i64()
                    .unwrap_or(cfg.max_font_size as i64) as i32,
                font_scale_pct: page_meta_owned["font_scale_pct"]
                    .as_u64()
                    .unwrap_or(cfg.font_scale_pct as u64) as u32,
                uppercase: page_meta_owned["uppercase"]
                    .as_bool()
                    .unwrap_or(cfg.uppercase),
                overflow_mode: page_meta_owned["overflow_mode"]
                    .as_str()
                    .unwrap_or(&cfg.overflow_mode)
                    .to_owned(),
                default_font_path: style.resolve_default_font_path(&st_clone.base_dir),
            };
            let typo_sig = json!({
                "font": style.default_font,
                "min": render_opts.min_font_size,
                "max": render_opts.max_font_size,
                "scale": render_opts.font_scale_pct,
                "upper": render_opts.uppercase,
                "ovf": render_opts.overflow_mode,
            });
            let page_sfx: Vec<miko_core::SfxExclusionRect> =
                serde_json::from_value(page_meta_owned["sfx_exclusions"].clone())
                    .unwrap_or_default();
            let page_sfx_layers = crate::redraw_store::parse_page_sfx_layers(&page_meta_owned);
            let (render_res, _) = st_clone
                .renderer
                .render_page_with_sfx(
                    &prepared.canvas,
                    &mut blocks,
                    &page_sfx_layers,
                    &render_opts,
                )
                .map_err(|e| format!("Ошибка рендера: {e}"))?;
            let mut data = store::page_data(&blocks);
            data["target_lang"] = json!(lang_clone);
            data["source_sha256"] = json!(prepared.source_sha256);
            data["composite_hash"] = json!(prepared.composite_hash);
            data["final_render_key"] =
                json!(crate::redraw_store::compute_final_render_key_with_sfx(
                    &prepared.composite_hash,
                    &blocks,
                    &typo_sig,
                    &page_sfx,
                    &page_sfx_layers,
                ));
            let encoded = store::encode(&dest_p, &render_res.rendered)?;
            let ver = store::publish(&src_p, &dest_p, expected, &source_stamp, data, &encoded)?;
            store::mirror(&st_clone, &src_p, &lang_clone, &source_stamp, &blocks);
            Ok((blocks, ver))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"detail": e.to_string()}),
            )
        })?
        .map_err(|e| {
            let code = if e.starts_with("Конфликт") {
                StatusCode::CONFLICT
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (code, json!({"detail": e}))
        })?;

    Ok(json!({
        "status": "ok",
        "page": page_name,
        "block_id": block_id,
        "before_text": before_text,
        "after_text": new_text,
        "previous_revision": expected,
        "revision": published.1["revision"],
        "version": published.1,
        "blocks": published.0,
    }))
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
    let cfg = payload.options.effective(&state);
    let t_lang = payload.target_lang.unwrap_or_else(|| "ru".into());
    let model = payload
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    let src = payload.source_path.as_deref().map(Path::new);
    let use_vlm = payload.use_vlm_ocr.unwrap_or(false);
    let src_text = if use_vlm {
        let (Some(idx), Some(path)) = (target_idx, src) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail":"Для VLM OCR выберите блок и страницу"})),
            )
                .into_response();
        };
        if !state.allowed_roots.is_within_allowed_roots(path) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail":"Путь вне разрешённых папок"})),
            )
                .into_response();
        }
        let b = &payload.blocks[idx];
        match translation::read_region(&state, &cfg, &model, path, b.text_bbox.unwrap_or(b.bbox))
            .await
        {
            Ok(text) => text,
            Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"detail":e}))).into_response(),
        }
    } else if let Some(idx) = target_idx {
        payload.blocks[idx].original_text.trim().to_owned()
    } else {
        payload.text.as_deref().unwrap_or("").trim().to_owned()
    };
    if src_text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "У выбранного блока отсутствует исходный текст для перевода"})),
        )
            .into_response();
    }

    let (translated, res, req) = match draft_retranslate_block(
        &state,
        &cfg,
        src,
        eff_folder.as_deref().map(Path::new),
        &t_lang,
        model,
        &src_text,
    )
    .await
    {
        Ok(triple) => triple,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"detail": e.to_string()})),
            )
                .into_response()
        }
    };

    let applied = translation::details(&req, &cfg, &res.active_model, use_vlm);
    let Some(idx) = target_idx else {
        return Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "translation_local": res.blocks[0].translation_local,
            "target_lang": t_lang,
            "active_model": res.active_model,
            "applied":applied,
        }))
        .into_response();
    };

    if use_vlm {
        payload.blocks[idx].original_text = src_text.clone();
    }
    payload.blocks[idx].translated_text = translated.clone();
    payload.blocks[idx].translation_local = res.blocks[0].translation_local;
    payload.blocks[idx].is_deleted = false;
    payload.blocks[idx].skip_reason = None;
    let updated_blk = payload.blocks[idx].clone();

    let Some(raw_sp) = payload
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Json(json!({
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": res.active_model,
            "applied":applied,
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
                    crate::folder_job::unwrap_source_folder(
                        src_p.parent().unwrap_or(Path::new(".")),
                    )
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

    let source_stamp = store::stamp(&src_p);
    let expected = match store::edit_snapshot(&src_p, &dest_p, payload.expected_revision) {
        Ok(r) => r,
        Err(e) => return store::failure(e),
    };
    let lang = t_lang.clone();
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

    let render_out = tokio::task::spawn_blocking(move || -> Result<_, String> {
        let rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let page_meta = dest_p
            .parent()
            .and_then(|dir| store::read(dir).ok())
            .and_then(|m| store::key(&src_p).ok().map(|k| m["pages"][k].clone()))
            .filter(Value::is_object);
        let mut clean_opts = crate::translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        let prepared = crate::redraw_store::prepare_page_canvas(
            &st_clone,
            "Страница · очистка",
            Some(&src_p),
            dest_p.parent(),
            page_meta.as_ref(),
            &rgb,
            &blocks,
            clean_opts,
        )?;
        let default_font_path = cfg.resolve_default_font_path(&st_clone.base_dir);
        let typo_sig = json!({
            "font": cfg.default_font,
            "min": min_fs,
            "max": max_fs,
            "scale": cfg.font_scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });
        let page_sfx_layers = page_meta
            .as_ref()
            .map(crate::redraw_store::parse_page_sfx_layers)
            .unwrap_or_default();
        let page_sfx_excl: Vec<miko_core::SfxExclusionRect> = page_meta
            .as_ref()
            .and_then(|pm| serde_json::from_value(pm["sfx_exclusions"].clone()).ok())
            .unwrap_or_default();
        let (render_res, _) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &page_sfx_layers,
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
        let mut page = store::page_data(&blocks);
        page["target_lang"] = json!(lang);
        page["source_sha256"] = json!(prepared.source_sha256);
        page["composite_hash"] = json!(prepared.composite_hash);
        page["final_render_key"] = json!(crate::redraw_store::compute_final_render_key_with_sfx(
            &prepared.composite_hash,
            &blocks,
            &typo_sig,
            &page_sfx_excl,
            &page_sfx_layers,
        ));
        let version = store::publish(
            &src_p,
            &dest_p,
            expected,
            &source_stamp,
            page,
            &store::encode(&dest_p, &render_res.rendered)?,
        )?;
        let b64_opt = if ret_img {
            Some(encode_rgb_to_data_url(&render_res.rendered, &img_fmt)?)
        } else {
            None
        };
        Ok((blocks, b64_opt, dest_p, version))
    })
    .await;

    match render_out {
        Ok(Ok((blocks_done, b64_opt, dp, version))) => Json(json!({
            "version":version,
            "status": "ok",
            "original_text": src_text,
            "translated_text": translated,
            "target_lang": t_lang,
            "active_model": active_model,
            "applied":applied,
            "saved_output_path": dp.to_string_lossy(),
            "updated_block": updated_blk,
            "translated_image": b64_opt,
            "blocks": blocks_done,
        }))
        .into_response(),
        Ok(Err(e)) => store::failure(e),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct TranslatePayload {
    #[serde(flatten)]
    pub options: translation::Options,
    pub image: Option<String>,
    pub image_base64: Option<String>,
    pub image_url: Option<String>,
    pub page_url: Option<String>,
    #[serde(flatten)]
    pub source: miko_ocr::SourceOptions,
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
    ocr: miko_ocr::OcrPlan,
    config: miko_core::AppConfig,
    mock_text: Option<String>,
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

async fn fetch_remote_rgb_image(
    image_url: &str,
    page_url: Option<&str>,
) -> Result<RgbImage, String> {
    if !miko_core::security::is_safe_public_http_url(image_url) {
        return Err("Недопустимый или локальный image_url".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(25))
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
    if let Some(ref_url) = page_url
        .map(str::trim)
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
    {
        req = req.header("Referer", ref_url);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Не удалось скачать изображение по URL: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Сервер изображения вернул HTTP {}", resp.status()));
    }
    if resp
        .content_length()
        .is_some_and(|len| len > MAX_IMAGE_BYTES as u64)
    {
        return Err("Удалённое изображение превышает лимит 25 МБ".to_string());
    }
    let mut bytes = Vec::new();
    while let Some(part) = resp
        .chunk()
        .await
        .map_err(|e| format!("Ошибка чтения изображения. {e}"))?
    {
        if bytes.len() + part.len() > MAX_IMAGE_BYTES {
            return Err("Лимит изображения 25 МиБ".into());
        }
        bytes.extend_from_slice(&part);
    }
    decode_image_bytes(&bytes)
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

pub async fn translate_cli(
    state: Arc<AppState>,
    src: &Path,
    lang: String,
    mock_text: Option<String>,
    force: bool,
    ocr: miko_ocr::OcrPlan,
) -> Result<(Value, RgbImage, usize), String> {
    let rgb = image::open(src).map_err(|e| e.to_string())?.to_rgb8();
    if let Some(parent) = src.parent().filter(|p| p.is_dir()) {
        state
            .allowed_roots
            .register_root(parent)
            .map_err(|e| e.to_string())?;
        let out = crate::folder_job::output_dir_for_folder(parent, &lang);
        if out.is_dir() {
            state
                .allowed_roots
                .register_root(&out)
                .map_err(|e| e.to_string())?;
        }
    }
    let cfg = translation::Options::default().effective(&state);
    run_full_rgb_pipeline(
        state,
        PipelineRunRequest {
            ocr,
            rgb,
            src_file_hint: Some(src.to_owned()),
            target_lang: lang,
            model_override: None,
            mock_text,
            uppercase: cfg.uppercase,
            min_fs: cfg.min_font_size as i32,
            max_fs: cfg.max_font_size as i32,
            overflow_mode: cfg.overflow_mode.clone(),
            detect_free_text: cfg.detect_free_text,
            text_filter_mode: cfg.text_filter_mode.clone(),
            skip_sfx: cfg.skip_sfx,
            skip_sighs: cfg.skip_sighs,
            min_text_length: cfg.min_text_length as usize,
            anti_censorship_override: None,
            use_cache: !force,
            image_format: "png".into(),
            return_image: false,
            config: cfg,
        },
    )
    .await
}

async fn run_full_rgb_pipeline(
    state: Arc<AppState>,
    req: PipelineRunRequest,
) -> Result<(Value, RgbImage, usize), String> {
    let PipelineRunRequest {
        ocr,
        config: cfg,
        mock_text,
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
    let default_font_path = cfg.resolve_default_font_path(&state.base_dir);
    let scale_pct = cfg.font_scale_pct;
    let (w, h) = rgb.dimensions();

    // 1. OCR на GPU/CPU
    let st_ocr = state.clone();
    let rgb_ocr = rgb.clone();
    let min_tlen = min_text_length.max(1);
    let ocr_res = tokio::task::spawn_blocking(move || {
        let ocr_opts = OcrOptions {
            detect_free_text,
            text_filter_mode,
            min_text_length: min_tlen,
            rtl: ocr.rtl,
            skip_sfx,
            skip_sighs,
            ..Default::default()
        };
        st_ocr.with_ocr_engine("Страница · OCR", move |eng| {
            eng.process_rgb_image(&rgb_ocr, &ocr_opts)
                .map_err(|e| e.to_string())
        })
    })
    .await
    .map_err(|e| e.to_string())??;

    let ocr_ms = t_total.elapsed().as_millis();
    let translation_start = Instant::now();
    // 2. Перевод батча (async HTTP + SQLite кэш)
    let model = model_override.unwrap_or_else(|| cfg.selected_model.clone());
    let initial_review = crate::folder_job::local_review_enabled(&cfg, &model, &target_lang);
    let mut template = translation::for_page(
        &state,
        &cfg,
        src_file_hint.as_deref(),
        None,
        &target_lang,
        model,
        false,
    );
    template.use_cache = use_cache;
    template.anti_censorship = anti_censorship_override.unwrap_or(cfg.anti_censorship_prompt);
    template.prefer_vision_session =
        initial_review && cfg.use_image_context && template.model.starts_with("llamacpp::");
    let mut image_used = false;
    let mut request = template.clone();
    request.blocks = ocr_res.blocks;
    let (mut blocks_final, actual_model, detected_lang) = if let Some(ref mock) = mock_text {
        for b in &mut request.blocks {
            if crate::folder_job::needs_translation(b, &target_lang) {
                b.translated_text = mock.clone();
            }
        }
        (request.blocks, "mock".to_string(), "auto".to_string())
    } else {
        let res = state
            .translator
            .translate_blocks(request, Some(&state.db))
            .await
            .map_err(|e| e.to_string())?;
        (res.blocks, res.active_model, res.detected_lang)
    };
    let fallback_review = !initial_review
        && crate::folder_job::local_review_enabled(&cfg, &actual_model, &target_lang);
    let review = mock_text.is_none() && (initial_review || fallback_review);
    if fallback_review {
        template.model = actual_model.clone();
    }
    let visual = review && cfg.use_image_context && template.model.starts_with("llamacpp::");
    if review {
        let full = cfg.ultra_proofread_mode == "full";
        let jpeg = if visual {
            crate::folder_job::page_thumbnail(&rgb)
        } else {
            None
        };
        let max_turns = (template.local_num_ctx as usize / 320).clamp(4, 24);
        for part in blocks_final.chunks_mut(max_turns) {
            let editable: Vec<_> = part
                .iter()
                .map(|b| crate::folder_job::review_candidate(b, full))
                .collect();
            let mut result = state
                .translator
                .proofread_local_page(&template, part, &editable, jpeg.as_deref())
                .await;
            image_used |= result.is_ok() && jpeg.is_some() && editable.contains(&true);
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

    let translate_ms = translation_start.elapsed().as_millis();
    // 3. Очистка (Neural Seg CUDA + Harmonic SOR) + Рендер (ab_glyph)
    let st_cr = state.clone();
    let applied_overflow = overflow_mode.clone();
    let mode = cfg.pipeline_mode.clone();
    let (rendered_img, clean_ep, blocks_out, clean_ms, render_ms) =
        tokio::task::spawn_blocking(move || -> Result<_, String> {
            let clean_start = Instant::now();
            let mut clean_opts =
                translation::clean_options(&mode, use_cache && src_file_hint.is_some());
            clean_opts.shrink_cuda_arena = true;
            // One-off web images pass output_dir=None so they are never linked to a chapter folder.
            let prepared = crate::redraw_store::prepare_page_canvas(
                &st_cr,
                "Страница · очистка",
                src_file_hint.as_deref(),
                None,
                None,
                &rgb,
                &blocks_final,
                clean_opts,
            )?;
            let ep = prepared.clean_timings.ep.clone();
            let clean_ms = clean_start.elapsed().as_millis();
            let render_start = Instant::now();

            let render_res = st_cr
                .renderer
                .render_page(
                    &prepared.canvas,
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

            Ok((
                render_res.rendered,
                ep,
                blocks_final,
                clean_ms,
                render_start.elapsed().as_millis(),
            ))
        })
        .await
        .map_err(|e| e.to_string())??;

    let active_cnt = blocks_out.iter().filter(|b| !b.is_deleted).count();
    let missing = blocks_out
        .iter()
        .filter(|b| crate::folder_job::needs_translation(b, &target_lang))
        .count();
    let free_cnt = blocks_out
        .iter()
        .filter(|b| b.is_free_text && !b.is_deleted)
        .count();
    let b64_img = if return_image {
        Some(encode_rgb_to_data_url(&rendered_img, &image_format)?)
    } else {
        None
    };

    let val = json!({
        "status": if missing==0{"ok"}else{"partial"},
        "missing_blocks":missing,
        "runtime": "rust",
        "lang": ocr.lang, "ocr":ocr,
        "detected_lang": detected_lang,
        "target_lang": target_lang,
        "ollama_model": actual_model,
        "applied":translation::details(&template,&cfg,&actual_model,image_used),
        "inpaint_backend": format!("Rust Harmonic ({clean_ep})"),
        "timings":{"ep_ocr":ocr_res.timings.ep,"ep_clean":clean_ep,"ocr_ms":ocr_ms,
            "translate_ms":translate_ms,"clean_ms":clean_ms,"render_ms":render_ms,"total_ms":t_total.elapsed().as_millis()},
        "image_size": [w, h],
        "overflow_mode":applied_overflow,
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
    let raw_b64 = payload
        .image
        .as_deref()
        .or(payload.image_base64.as_deref())
        .unwrap_or_default();
    let rgb = if !raw_b64.trim().is_empty() {
        match decode_base64_rgb(raw_b64) {
            Ok(im) => im,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))).into_response(),
        }
    } else if let Some(url) = payload.image_url.as_ref().filter(|s| !s.trim().is_empty()) {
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

    translate_rgb(state, payload, rgb).await
}

// Use the full reader URL (including the chapter and series), the target
// language and the source pixels. Never put URL query parameters into names.
fn web_output(
    chapter: &str,
    url: &str,
    lang: &str,
    index: u64,
    rgb: &RgbImage,
) -> (String, String) {
    use sha2::{Digest, Sha256};
    let chapter_key = hex::encode(Sha256::digest(url.as_bytes()));
    let mut hash = Sha256::new();
    hash.update(rgb.width().to_le_bytes());
    hash.update(rgb.height().to_le_bytes());
    hash.update(rgb.as_raw());
    let page = hex::encode(hash.finalize());
    (
        format!(
            "{}_{}_{}",
            sanitize_folder_segment(chapter),
            &chapter_key[..16],
            sanitize_folder_segment(lang)
        ),
        format!("{index:03}_{}.png", &page[..20]),
    )
}

pub(crate) async fn translate_rgb(
    state: Arc<AppState>,
    payload: TranslatePayload,
    rgb: RgbImage,
) -> Response {
    let cfg = payload.options.effective(&state);
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .to_ascii_lowercase();
    let model = payload
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"));
    let should_auto_save = payload.auto_save.unwrap_or(false) && cfg.auto_save_web_pages;

    let output = should_auto_save.then(|| {
        let index = payload
            .page_index
            .as_ref()
            .and_then(|v| v.as_u64().or_else(|| v.as_str()?.trim().parse().ok()))
            .unwrap_or(1)
            .clamp(1, 99_999);
        web_output(
            payload.chapter_title.as_deref().unwrap_or("Web_Manga"),
            payload.page_url.as_deref().unwrap_or_default(),
            &t_lang,
            index,
            &rgb,
        )
    });
    match run_full_rgb_pipeline(
        state.clone(),
        PipelineRunRequest {
            ocr: payload.source.resolve(),
            config: cfg.clone(),
            mock_text: None,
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
            if let Some((chapter_seg, filename)) = output.filter(|_| active_cnt > 0) {
                let default_root = PathBuf::from(&cfg.web_save_dir);
                let base_save = payload
                    .save_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && reject_unc_path(Some(s), "save_dir").is_ok())
                    .map(PathBuf::from)
                    .filter(|p| {
                        p == &default_root || state.allowed_roots.is_within_allowed_roots(p)
                    })
                    .unwrap_or(default_root);
                if base_save.as_os_str().is_empty()
                    || reject_unc_path(Some(&base_save.to_string_lossy()), "save_dir").is_err()
                {
                    return store::failure("Проверьте папку автосохранения".to_owned());
                }
                if let Err(e) = std::fs::create_dir_all(&base_save) {
                    return store::failure(e.to_string());
                }
                if let Err(e) = state.allowed_roots.register_root(&base_save) {
                    return store::failure(e.to_string());
                }
                let chapter_dir = base_save.join(chapter_seg);
                let out_file = chapter_dir.join(filename);
                if (chapter_dir.exists()
                    && !state.allowed_roots.is_within_allowed_roots(&chapter_dir))
                    || (out_file.exists()
                        && !state.allowed_roots.is_within_allowed_roots(&out_file))
                {
                    return store::failure("Путь вне разрешённых папок".to_owned());
                }
                let bytes = match store::encode(&out_file, &rendered_img) {
                    Ok(v) => v,
                    Err(e) => return store::failure(e),
                };
                if let Err(e) = miko_core::atomic::atomic_write(&out_file, &bytes) {
                    return store::failure(e);
                }
                val["saved_output_path"] = json!(out_file.to_string_lossy());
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

#[test]
fn web_paths_distinguish_chapter_language_and_source() {
    let a = image::RgbImage::new(1, 1);
    let b = image::RgbImage::new(2, 1);
    let key = |url: &str, lang: &str, img: &RgbImage| web_output("Same", url, lang, 1, img);
    let file = key("/series/1", "en", &a);
    assert_ne!(file, key("/series/2", "en", &a));
    assert_ne!(file, key("/series/1", "ru", &a));
    assert_ne!(file, key("/series/1", "en", &b));
    assert_eq!(file, key("/series/1", "en", &a));
}

#[derive(Debug, Deserialize)]
pub struct TranslatePageFilePayload {
    #[serde(flatten)]
    pub source: miko_ocr::SourceOptions,
    #[serde(flatten)]
    pub options: translation::Options,
    pub source_path: Option<String>,
    pub file_path: Option<String>,
    pub source_dir: Option<String>,
    pub expected_revision: Option<u64>,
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
    #[serde(skip)]
    pub enforce_local_only: bool,
    #[serde(skip)]
    pub pinned_local_model: Option<String>,
}

pub async fn translate_page_file(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslatePageFilePayload>,
) -> Response {
    match translate_page_file_inner(state, payload).await {
        Ok(val) => Json(val).into_response(),
        Err((code, body)) => (code, Json(body)).into_response(),
    }
}

pub(crate) async fn translate_page_file_inner(
    state: Arc<AppState>,
    payload: TranslatePageFilePayload,
) -> Result<Value, (StatusCode, Value)> {
    let had_file_path_alias = payload
        .file_path
        .as_ref()
        .is_some_and(|s| !s.trim().is_empty());
    let Some(raw_src) = payload
        .source_path
        .as_deref()
        .or(payload.file_path.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({"detail": "Поле 'source_path' (или 'file_path') обязательно"}),
        ));
    };
    if let Err(err) = reject_unc_path(Some(raw_src), "source_path") {
        return Err((StatusCode::BAD_REQUEST, json!({"detail": err.to_string()})));
    }
    if let Some(ref sd) = payload.source_dir {
        if let Err(err) = reject_unc_path(Some(sd), "source_dir") {
            return Err((StatusCode::BAD_REQUEST, json!({"detail": err.to_string()})));
        }
    }
    if let Some(ref dp) = payload.dest_path {
        if let Err(err) = reject_unc_path(Some(dp), "dest_path") {
            return Err((StatusCode::BAD_REQUEST, json!({"detail": err.to_string()})));
        }
    }
    let src_p = PathBuf::from(raw_src);
    if !src_p.is_file() {
        return Err((
            StatusCode::NOT_FOUND,
            json!({"detail": "Исходный файл не найден"}),
        ));
    }
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err((
            StatusCode::FORBIDDEN,
            json!({"detail": "Путь source_path вне разрешённых директорий"}),
        ));
    }
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .to_ascii_lowercase();

    let dest_opt: Option<PathBuf> =
        if let Some(dp) = payload.dest_path.as_ref().filter(|s| !s.trim().is_empty()) {
            let dest_p = PathBuf::from(dp.trim());
            let parent_chk = dest_p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(&dest_p);
            if !state.allowed_roots.is_within_allowed_roots(parent_chk) {
                return Err((
                    StatusCode::FORBIDDEN,
                    json!({"detail": "Путь dest_path вне разрешённых директорий"}),
                ));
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
                return Err((
                    StatusCode::FORBIDDEN,
                    json!({"detail": "Путь source_dir вне разрешённых директорий"}),
                ));
            }
            let out_dir = crate::folder_job::output_dir_for_folder(&src_dir, &t_lang);
            let _ = state.allowed_roots.register_root(&out_dir);
            let fname = src_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("page.png");
            Some(out_dir.join(fname))
        } else if had_file_path_alias {
            let parent_src =
                crate::folder_job::unwrap_source_folder(src_p.parent().unwrap_or(Path::new(".")));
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

    let source_stamp = store::stamp(&src_p);
    let expected = match dest_opt
        .as_ref()
        .map(|dp| store::snapshot(&src_p, dp, payload.expected_revision))
        .transpose()
    {
        Ok(r) => r.unwrap_or(0),
        Err(e) => {
            let code = if e.contains("Конфликт") || e.contains("устарел") {
                StatusCode::CONFLICT
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            return Err((code, json!({"detail": e})));
        }
    };
    let rgb = match image::open(&src_p) {
        Ok(im) => im.to_rgb8(),
        Err(e) => {
            return Err((
                StatusCode::BAD_REQUEST,
                json!({"detail": format!("Ошибка чтения изображения: {e}")}),
            ));
        }
    };
    let mut cfg = payload.options.effective(&state);
    let model_override = if payload.enforce_local_only {
        let pinned = payload
            .pinned_local_model
            .clone()
            .or(payload.ollama_model.clone())
            .or(payload.model.clone())
            .filter(|s| s.starts_with("llamacpp::"))
            .ok_or_else(|| {
                (
                    StatusCode::CONFLICT,
                    json!({"detail": "Не зафиксирована локальная GGUF-модель"}),
                )
            })?;
        cfg.selected_model = pinned.clone();
        cfg.local_fallback_model_multilang = pinned.clone();
        cfg.unsloth_api_key.clear();
        cfg.cloud_only_no_local_fallback = false;
        cfg.cloud_fallback_model = "none".to_string();
        cfg.preflight_nsfw_split = false;
        Some(pinned)
    } else {
        payload
            .ollama_model
            .or(payload.model)
            .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
    };
    let up_flag = payload.uppercase.unwrap_or(cfg.uppercase);
    let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size) as i32;
    let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size) as i32;

    match run_full_rgb_pipeline(
        state,
        PipelineRunRequest {
            ocr: payload.source.resolve(),
            config: cfg.clone(),
            mock_text: None,
            rgb,
            src_file_hint: Some(src_p.clone()),
            target_lang: t_lang.clone(),
            model_override,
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
                let page = json!({"blocks_count":active_cnt,"free_text_count":val["free_text_blocks_count"],
                    "ocr":val["ocr"],"detected_lang":val["detected_lang"],"model":val["ollama_model"],"applied":val["applied"],
                    "default_font":cfg.default_font,"font_scale_pct":cfg.font_scale_pct,"overflow_mode":val["overflow_mode"],
                    "target_lang":t_lang,"uppercase":up_flag,"min_font_size":min_fs,"max_font_size":max_fs,"blocks":val["blocks"]});
                match store::encode(&dp, &rendered_img).and_then(|bytes| {
                    store::publish(&src_p, &dp, expected, &source_stamp, page, &bytes)
                }) {
                    Ok(version) => {
                        val["version"] = version;
                        val["saved_output_path"] = json!(dp.to_string_lossy());
                    }
                    Err(e) => {
                        let code = if e.contains("Конфликт") || e.contains("устарел")
                        {
                            StatusCode::CONFLICT
                        } else {
                            StatusCode::INTERNAL_SERVER_ERROR
                        };
                        return Err((code, json!({"detail": e})));
                    }
                }
            }
            Ok(val)
        }
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": e}))),
    }
}

#[derive(Debug, Deserialize)]
pub struct SaveEditedPagePayload {
    pub source_path: String,
    pub expected_revision: Option<u64>,
    pub dest_path: Option<String>,
    pub target_lang: Option<String>,
    pub restore_revision: Option<u64>,
    pub blocks: Option<Vec<TextBlock>>,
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
    Json(mut payload): Json<SaveEditedPagePayload>,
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

    let source_stamp = store::stamp(&src_p);
    let expected = match store::edit_snapshot(&src_p, &dest_p, payload.expected_revision) {
        Ok(r) => r,
        Err(e) => return store::failure(e),
    };
    let mut restored_layer_state: Option<(Value, Value, Value, Value)> = None;
    if let Some(wanted) = payload.restore_revision {
        let Ok(key) = store::key(&src_p) else {
            return store::failure("Нет имени файла");
        };
        let manifest = match store::read(dest_parent) {
            Ok(m) => m,
            Err(e) => return store::failure(e),
        };
        let Some(saved) = manifest["history"][key]
            .as_array()
            .into_iter()
            .flatten()
            .find(|v| store::revision(v) == wanted)
        else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"detail":"Версия недоступна"})),
            )
                .into_response();
        };
        if !store::current(saved, &src_p) {
            return store::failure(
                "Конфликт версий исходника. Восстановление на другой оригинал отменено.",
            );
        }
        payload.blocks = match serde_json::from_value(saved["blocks"].clone()) {
            Ok(b) => Some(b),
            Err(e) => return store::failure(e),
        };
        payload.uppercase = saved["uppercase"].as_bool();
        payload.min_font_size = saved["min_font_size"].as_u64().map(|v| v as u32);
        payload.max_font_size = saved["max_font_size"].as_u64().map(|v| v as u32);
        payload.font_scale_pct = saved["font_scale_pct"].as_u64().map(|v| v as u32);
        payload.overflow_mode = saved["overflow_mode"].as_str().map(str::to_owned);
        payload.default_font = saved["default_font"].as_str().map(str::to_owned);
        restored_layer_state = Some((
            saved.get("clean_base").cloned().unwrap_or(Value::Null),
            saved
                .get("redraw_layers")
                .cloned()
                .unwrap_or_else(|| json!([])),
            saved
                .get("sfx_exclusions")
                .cloned()
                .unwrap_or_else(|| json!([])),
            saved
                .get("sfx_layers")
                .cloned()
                .unwrap_or_else(|| json!([])),
        ));
    }
    let Some(mut blocks) = payload.blocks else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail":"Укажите blocks или restore_revision"})),
        )
            .into_response();
    };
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

        let effective_page_meta =
            if let Some((ref cb, ref layers, ref sfx, ref sfx_layers)) = restored_layer_state {
                Some(json!({
                    "clean_base": cb,
                    "redraw_layers": layers,
                    "sfx_exclusions": sfx,
                    "sfx_layers": sfx_layers,
                }))
            } else {
                dest_clone
                    .parent()
                    .and_then(|dir| store::read(dir).ok())
                    .and_then(|m| store::key(&src_clone).ok().map(|k| m["pages"][k].clone()))
                    .filter(Value::is_object)
            };

        let mut clean_opts = crate::translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        let prepared = crate::redraw_store::prepare_page_canvas(
            &st_clone,
            "Страница · очистка",
            Some(&src_clone),
            dest_clone.parent(),
            effective_page_meta.as_ref(),
            &rgb,
            &blocks,
            clean_opts,
        )?;

        let default_font_path = if let Some(ref df) = explicit_default_font {
            let mut tmp_cfg = cfg.clone();
            tmp_cfg.default_font = df.clone();
            tmp_cfg.resolve_default_font_path(&st_clone.base_dir)
        } else {
            cfg.resolve_default_font_path(&st_clone.base_dir)
        };
        let overflow_mode = overflow_override.unwrap_or(cfg.overflow_mode);
        let font = explicit_default_font.unwrap_or(cfg.default_font);
        let typo_sig = json!({
            "font": font,
            "min": min_fs,
            "max": max_fs,
            "scale": scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });
        let page_sfx_layers = effective_page_meta
            .as_ref()
            .map(crate::redraw_store::parse_page_sfx_layers)
            .unwrap_or_default();
        let page_sfx_excl: Vec<miko_core::SfxExclusionRect> = effective_page_meta
            .as_ref()
            .and_then(|pm| serde_json::from_value(pm["sfx_exclusions"].clone()).ok())
            .unwrap_or_default();
        let (render_res, _) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &page_sfx_layers,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: scale_pct,
                    uppercase,
                    overflow_mode: overflow_mode.clone(),
                    default_font_path,
                },
            )
            .map_err(|e| e.to_string())?;

        let b64_opt = if ret_img {
            Some(encode_rgb_to_data_url(&render_res.rendered, &img_fmt)?)
        } else {
            None
        };
        let mut page = store::page_data(&blocks);
        if let Some(ref lang) = payload.target_lang {
            page["target_lang"] = json!(lang);
        }
        page["uppercase"] = json!(uppercase);
        page["min_font_size"] = json!(min_fs);
        page["max_font_size"] = json!(max_fs);
        page["font_scale_pct"] = json!(scale_pct);
        page["overflow_mode"] = json!(overflow_mode);
        page["default_font"] = json!(font);
        page["source_sha256"] = json!(prepared.source_sha256);
        page["composite_hash"] = json!(prepared.composite_hash);
        page["final_render_key"] = json!(crate::redraw_store::compute_final_render_key_with_sfx(
            &prepared.composite_hash,
            &blocks,
            &typo_sig,
            &page_sfx_excl,
            &page_sfx_layers,
        ));
        if let Some((cb, layers, sfx, sfx_layers)) = restored_layer_state {
            page["clean_base"] = cb;
            page["redraw_layers"] = layers;
            page["sfx_exclusions"] = sfx;
            page["sfx_layers"] = sfx_layers;
        }
        let version = store::publish(
            &src_clone,
            &dest_clone,
            expected,
            &source_stamp,
            page,
            &store::encode(&dest_clone, &render_res.rendered)?,
        )?;
        store::mirror(
            &st_clone,
            &src_clone,
            payload.target_lang.as_deref().unwrap_or("ru"),
            &source_stamp,
            &blocks,
        );

        Ok(json!({
            "status": "ok",
            "version":version,
            "runtime": "rust",
            "saved_output_path": dest_clone.to_string_lossy(),
            "blocks_rendered": render_res.blocks_rendered,
            "used_pinned_base": prepared.used_pinned_base,
            "layers_applied": prepared.layers_applied,
            "clean_timings": prepared.clean_timings,
            "render_timings": render_res.timings,
            "translated_image": b64_opt,
            "blocks": blocks,
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => store::failure(e),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}
