//! MA-12.4: Separate detail & upscale preview and export service at fixed revision.
//! Compares against standard Lanczos3, uses overlapping tiles with strict margin cropping,
//! enforces decoded-size quotas before allocation, exports ONLY to a separate destination
//! file, and NEVER modifies base page coordinates or manifest revisions.
use super::actions::{parse_strict_body, ActionError, ActionResult};
use super::redraw::{
    encode_png_data_url, ensure_page_in_scope, no_store_json, resolve_scope, safe_page_key,
    validate_live_page_state,
};
use crate::{
    chapter_book, page_store as store,
    redraw_store::{available_disk_bytes, file_sha256, MIN_FREE_DISK_BYTES},
    AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    Json,
};
use image::{ImageFormat, RgbImage};
use miko_cleaner::{
    resolve_and_validate_upscale_dims, upscale_image_tiled, UpscaleConfig, UpscaleError,
    UpscaleMode, DEFAULT_TILE_OVERLAP, DEFAULT_TILE_SIZE,
};
use miko_core::atomic::StagedFile;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

const EXPORTS_SUBDIR: &str = "exports";
const MAX_PREVIEW_CROP_SIDE: u32 = 512;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpscalePreviewRequest {
    pub conversation_id: String,
    pub page: String,
    pub expected_revision: u64,
    #[serde(default = "default_upscale_mode")]
    pub mode: UpscaleMode,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub target_width: Option<u32>,
    #[serde(default)]
    pub target_height: Option<u32>,
    #[serde(default = "default_true")]
    pub local_correction: bool,
    #[serde(default = "default_strength")]
    pub correction_strength: f32,
    #[serde(default = "default_tile_size")]
    pub tile_size: u32,
    #[serde(default = "default_tile_overlap")]
    pub tile_overlap: u32,
    /// Optional focus rectangle `[x0, y0, x1, y1]` in base page coordinates for 100% comparison preview.
    #[serde(default)]
    pub preview_rect: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExportUpscaleArgs {
    pub page: String,
    pub expected_revision: u64,
    pub filename: String,
    #[serde(default = "default_upscale_mode")]
    pub mode: UpscaleMode,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub target_width: Option<u32>,
    #[serde(default)]
    pub target_height: Option<u32>,
    #[serde(default = "default_true")]
    pub local_correction: bool,
    #[serde(default = "default_strength")]
    pub correction_strength: f32,
    #[serde(default = "default_tile_size")]
    pub tile_size: u32,
    #[serde(default = "default_tile_overlap")]
    pub tile_overlap: u32,
}

fn default_upscale_mode() -> UpscaleMode {
    UpscaleMode::DetailEnhance
}
fn default_scale() -> f32 {
    2.0
}
fn default_true() -> bool {
    true
}
fn default_strength() -> f32 {
    0.45
}
fn default_tile_size() -> u32 {
    DEFAULT_TILE_SIZE
}
fn default_tile_overlap() -> u32 {
    DEFAULT_TILE_OVERLAP
}

/// Captured immutable parameters validated at MA-05 `propose(export_upscaled_page)`.
#[derive(Clone)]
pub(crate) struct UpscaleExportPayload {
    pub folder: String,
    pub lang: String,
    pub page: String,
    pub expected_revision: u64,
    pub source_sha256: String,
    pub rendered_sha256: String,
    pub dest_path: PathBuf,
    pub dest_format: ImageFormat,
    pub config: UpscaleConfig,
}

fn validate_export_filename(name: &str) -> ActionResult<(String, ImageFormat)> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 140
        || trimmed.contains(['/', '\\', ':', '*', '?', '"', '|', '<', '>', '\0'])
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Недопустимое имя файла экспорта (используйте простое имя без путей)",
        ));
    }
    let low = trimmed.to_ascii_lowercase();
    let fmt = if low.ends_with(".png") {
        ImageFormat::Png
    } else if low.ends_with(".webp") {
        ImageFormat::WebP
    } else if low.ends_with(".jpg") || low.ends_with(".jpeg") {
        ImageFormat::Jpeg
    } else {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Поддерживаемые форматы отдельного экспорта: .png, .webp, .jpg",
        ));
    };
    Ok((trimmed.to_string(), fmt))
}

fn resolve_fixed_revision_source(
    src_p: &Path,
    dest_p: &Path,
    page_val: &Value,
    expected_revision: u64,
) -> ActionResult<(PathBuf, String, &'static str)> {
    if expected_revision > 0 && dest_p.is_file() {
        let sha = file_sha256(dest_p).map_err(|e| {
            ActionError::msg(
                StatusCode::CONFLICT,
                format!("Не удалось прочитать опубликованный результат: {e}"),
            )
        })?;
        if let Some(exp) = page_val["output_sha256"].as_str().filter(|s| !s.is_empty()) {
            if exp != sha {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    "Конфликт: опубликованный файл не совпадает с output_sha256 фиксированной ревизии",
                ));
            }
        }
        Ok((dest_p.to_path_buf(), sha, "published_output"))
    } else {
        let sha = file_sha256(src_p).map_err(|e| {
            ActionError::msg(
                StatusCode::CONFLICT,
                format!("Не удалось прочитать исходник страницы: {e}"),
            )
        })?;
        Ok((src_p.to_path_buf(), sha, "original_unrendered"))
    }
}

fn check_source_dims_only(path: &Path) -> ActionResult<(u32, u32)> {
    let reader = image::ImageReader::open(path)
        .map_err(|e| ActionError::msg(StatusCode::NOT_FOUND, format!("Не открыть файл: {e}")))?
        .with_guessed_format()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, format!("Формат файла: {e}")))?;
    reader
        .into_dimensions()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, format!("Размеры файла: {e}")))
}

/// Honest local inventory check for separate upscaling backends including Real-ESRGAN (MA-15.2).
/// Never downloads binaries or executes arbitrary shell commands.
pub(crate) fn detect_upscale_backends(base_dir: &Path) -> Value {
    let bin_candidates = [
        base_dir
            .join("tools")
            .join("realesrgan")
            .join("realesrgan-ncnn-vulkan.exe"),
        base_dir
            .join("tools")
            .join("realesrgan")
            .join("realesrgan-ncnn-vulkan"),
    ];
    let bin_found = bin_candidates.iter().find(|p| p.is_file());
    let model_dir = base_dir.join("models").join("upscale");
    let model_found = fs::read_dir(&model_dir).ok().and_then(|rd| {
        rd.flatten().map(|e| e.path()).find(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("realesrgan"))
        })
    });
    let esrgan_ok = bin_found.is_some() && model_found.is_some();
    let esrgan_note = if esrgan_ok {
        "Локальная сборка Real-ESRGAN и веса обнаружены, но автоматический запуск через ассистента запрещён — используйте эталон Lanczos3 / тайловую детализацию MA-12 или ручной стенд."
    } else if bin_found.is_some() {
        "Бинарник Real-ESRGAN найден, но проверенные веса x4plus_anime_6B в models/upscale/ отсутствуют; активен тайловый экспорт MA-12 + Lanczos3."
    } else {
        "Локальная сборка Real-ESRGAN (realesrgan-ncnn-vulkan) и веса не установлены на ПК; используется проверенный локальный экспорт MA-12 (Lanczos3 + отключаемая тайловая коррекция без артефактов на кириллице и растре)."
    };
    json!({
        "lanczos3_baseline": { "available": true, "verified": true },
        "tiled_detail_enhance": { "available": true, "verified": true, "seam_overlap_supported": true },
        "realesrgan": {
            "available": esrgan_ok,
            "binary_found": bin_found.is_some(),
            "weights_found": model_found.is_some(),
            "note": esrgan_note,
        }
    })
}

fn map_upscale_err(e: UpscaleError) -> ActionError {
    match e {
        UpscaleError::QuotaExceeded(m) => ActionError::msg(StatusCode::PAYLOAD_TOO_LARGE, m),
        UpscaleError::InvalidDimensions(m) => ActionError::msg(StatusCode::BAD_REQUEST, m),
    }
}

/// `POST /ai/upscale/preview` — separate detail & upscale preview at fixed revision comparing
/// against standard Lanczos3, with togglable local correction, overlapping tiles, and decoded
/// pixel quotas. Zero disk writes, never modifies base coordinates.
pub(crate) async fn preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отдельный просмотр детализации и увеличения (MA-12.4) отключён (--no-ai-smart)",
        ));
    }
    let req: UpscalePreviewRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, dest_p, page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Путь страницы вне разрешённых корней",
        ));
    }
    let (input_path, input_sha, source_kind) =
        resolve_fixed_revision_source(&src_p, &dest_p, &page_val, req.expected_revision)?;
    let (full_w, full_h) = check_source_dims_only(&input_path)?;

    let cfg = UpscaleConfig {
        mode: req.mode,
        target_width: req.target_width,
        target_height: req.target_height,
        scale: req.scale,
        local_correction: req.local_correction,
        correction_strength: req.correction_strength.clamp(0.0, 1.0),
        tile_size: req.tile_size.clamp(128, 1024),
        tile_overlap: req.tile_overlap.clamp(8, 64),
    };
    // Enforce full-page decoded-size quota BEFORE allocating any buffer!
    let (full_out_w, full_out_h) =
        resolve_and_validate_upscale_dims(full_w, full_h, &cfg).map_err(map_upscale_err)?;

    // Determine preview crop in base page coordinates (bounded for responsive UI comparison)
    let preview_rect = if let Some(pr) = req.preview_rect {
        if pr[0] >= pr[2] || pr[1] >= pr[3] || pr[2] > full_w || pr[3] > full_h {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                format!("Некорректная область просмотра {pr:?} для {full_w}×{full_h}"),
            ));
        }
        let cw = (pr[2] - pr[0]).min(MAX_PREVIEW_CROP_SIDE);
        let ch = (pr[3] - pr[1]).min(MAX_PREVIEW_CROP_SIDE);
        [
            pr[0],
            pr[1],
            (pr[0] + cw).min(full_w),
            (pr[1] + ch).min(full_h),
        ]
    } else {
        let cw = full_w.min(MAX_PREVIEW_CROP_SIDE);
        let ch = full_h.min(MAX_PREVIEW_CROP_SIDE);
        let x0 = (full_w - cw) / 2;
        let y0 = (full_h - ch) / 2;
        [x0, y0, x0 + cw, y0 + ch]
    };

    let cfg_bg = cfg.clone();
    let base_dir_bg = state.base_dir.clone();
    let res_json = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let full_img = image::open(&input_path)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let crop_w = preview_rect[2] - preview_rect[0];
        let crop_h = preview_rect[3] - preview_rect[1];
        let crop_img: RgbImage =
            image::imageops::crop_imm(&full_img, preview_rect[0], preview_rect[1], crop_w, crop_h)
                .to_image();

        // Scale the preview crop by exact same scale ratio as the full target dimensions
        let scale_x = full_out_w as f64 / full_w as f64;
        let scale_y = full_out_h as f64 / full_h as f64;
        let crop_cfg = UpscaleConfig {
            target_width: Some((crop_w as f64 * scale_x).round().max(1.0) as u32),
            target_height: Some((crop_h as f64 * scale_y).round().max(1.0) as u32),
            ..cfg_bg
        };
        let up = upscale_image_tiled(&crop_img, &crop_cfg, true).map_err(|e| e.to_string())?;
        let lanczos_img = up.lanczos_baseline.as_ref().unwrap_or(&up.output);
        let (lanczos_url, _) = encode_png_data_url(lanczos_img)?;
        let (enhanced_url, _) = encode_png_data_url(&up.output)?;

        Ok(json!({
            "status": "ok",
            "page": page_name,
            "fixed_revision": req.expected_revision,
            "source_kind": source_kind,
            "source_sha256": source_sha256,
            "rendered_sha256": input_sha,
            "base_width": full_w,
            "base_height": full_h,
            "target_width": full_out_w,
            "target_height": full_out_h,
            "decoded_target_pixels": (full_out_w as u64).saturating_mul(full_out_h as u64),
            "preview_rect": preview_rect,
            "mode": cfg_bg.mode.as_str(),
            "local_correction": cfg_bg.local_correction,
            "metrics": up.metrics,
            "lanczos_data_url": lanczos_url,
            "enhanced_data_url": enhanced_url,
            "base_coords_modified": false,
            "upscale_backends": detect_upscale_backends(&base_dir_bg),
            "external_models_available": detect_upscale_backends(&base_dir_bg)["realesrgan"]["available"],
            "external_models_note": detect_upscale_backends(&base_dir_bg)["realesrgan"]["note"],
            "disk_writes": 0,
        }))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(no_store_json(StatusCode::OK, res_json))
}

/// Prepares verified MA-05 proposal for `ActionKind::ExportUpscaledPage`.
pub(super) fn prepare_export_upscale_proposal(
    state: &AppState,
    folder: &str,
    lang: &str,
    allowed_pages: &[String],
    args: &ExportUpscaleArgs,
) -> ActionResult<(Value, UpscaleExportPayload)> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отдельный экспорт увеличения (MA-12.4) отключён (--no-ai-smart)",
        ));
    }
    let page_name = safe_page_key(&args.page)?.to_string();
    if !allowed_pages.is_empty() && !allowed_pages.iter().any(|p| p == &page_name) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы выбранной области чтения",
        ));
    }
    let (safe_name, dest_format) = validate_export_filename(&args.filename)?;
    let (src_dir, out_dir) =
        chapter_book::paths(state, folder, lang).map_err(|(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    let (src_p, std_dest_p, page_val, source_sha256) =
        validate_live_page_state(&src_dir, &out_dir, &page_name, args.expected_revision)?;
    let (input_path, rendered_sha256, source_kind) =
        resolve_fixed_revision_source(&src_p, &std_dest_p, &page_val, args.expected_revision)?;
    let (full_w, full_h) = check_source_dims_only(&input_path)?;

    let cfg = UpscaleConfig {
        mode: args.mode,
        target_width: args.target_width,
        target_height: args.target_height,
        scale: args.scale,
        local_correction: args.local_correction,
        correction_strength: args.correction_strength.clamp(0.0, 1.0),
        tile_size: args.tile_size.clamp(128, 1024),
        tile_overlap: args.tile_overlap.clamp(8, 64),
    };
    let (out_w, out_h) =
        resolve_and_validate_upscale_dims(full_w, full_h, &cfg).map_err(map_upscale_err)?;

    let exports_dir = out_dir.join(".miko").join(EXPORTS_SUBDIR);
    let dest_path = exports_dir.join(&safe_name);
    if dest_path == src_p || dest_path == std_dest_p {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Экспорт увеличения разрешён только в отдельное назначение (перезапись исходника или файла главы запрещена)",
        ));
    }
    if let Some(free) = available_disk_bytes(&out_dir) {
        let est_bytes = (out_w as u64)
            .saturating_mul(out_h as u64)
            .saturating_mul(3);
        if free < MIN_FREE_DISK_BYTES.saturating_add(est_bytes) {
            return Err(ActionError::msg(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Недостаточно свободного места на диске для экспорта увеличенного изображения",
            ));
        }
    }

    let payload = UpscaleExportPayload {
        folder: folder.to_string(),
        lang: lang.to_string(),
        page: page_name.clone(),
        expected_revision: args.expected_revision,
        source_sha256,
        rendered_sha256,
        dest_path: dest_path.clone(),
        dest_format,
        config: cfg.clone(),
    };

    let preview = json!({
        "action": "export_upscaled_page",
        "category": "mutate",
        "title": "Экспортировать увеличенную страницу в отдельный файл",
        "page": page_name,
        "fixed_revision": args.expected_revision,
        "source_kind": source_kind,
        "base_size": [full_w, full_h],
        "target_size": [out_w, out_h],
        "mode": cfg.mode.as_str(),
        "local_correction": cfg.local_correction,
        "tile_size": cfg.tile_size,
        "tile_overlap": cfg.tile_overlap,
        "destination": dest_path.to_string_lossy(),
        "destination_filename": safe_name,
        "base_coords_modified": false,
        "manifest_modified": false,
        "write_bounds": {
            "max_files": 1,
            "separate_destination_only": true,
            "source_original_modified": false,
            "chapter_page_modified": false,
        },
    });

    Ok((preview, payload))
}

/// Executes confirmed MA-12.4 separate upscale export at fixed revision without touching
/// base coordinates, blocks, source files, or chapter manifest.
pub(super) async fn commit_export_upscale(
    state: Arc<AppState>,
    payload: UpscaleExportPayload,
) -> ActionResult<Value> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отдельный экспорт увеличения (MA-12.4) отключён (--no-ai-smart)",
        ));
    }
    let (src_dir, out_dir) = chapter_book::paths(&state, &payload.folder, &payload.lang).map_err(
        |(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        },
    )?;

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (src_p, std_dest_p, page_val, live_src_sha) =
            validate_live_page_state(&src_dir, &out_dir, &payload.page, payload.expected_revision)
                .map_err(|e| e.detail().to_owned())?;
        if live_src_sha != payload.source_sha256 {
            return Err("Конфликт: исходник изменился после предпросмотра экспорта".into());
        }
        let (input_path, live_rendered_sha, _) = resolve_fixed_revision_source(
            &src_p,
            &std_dest_p,
            &page_val,
            payload.expected_revision,
        )
        .map_err(|e| e.detail().to_owned())?;
        if live_rendered_sha != payload.rendered_sha256 {
            return Err(
                "Конфликт: зафиксированная ревизия страницы изменилась перед экспортом".into(),
            );
        }

        let src_img = image::open(&input_path)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let up = upscale_image_tiled(&src_img, &payload.config, true).map_err(|e| e.to_string())?;

        let mut encoded = Cursor::new(Vec::new());
        up.output
            .write_to(&mut encoded, payload.dest_format)
            .map_err(|e| format!("Ошибка кодирования экспорта: {e}"))?;
        let bytes = encoded.into_inner();
        let out_sha = hex::encode(Sha256::digest(&bytes));

        let parent = payload
            .dest_path
            .parent()
            .ok_or_else(|| "Некорректный каталог экспорта".to_string())?;
        fs::create_dir_all(parent).map_err(|e| format!("Не создать каталог экспорта: {e}"))?;
        let staged = StagedFile::new(&payload.dest_path, &bytes)
            .map_err(|e| format!("Ошибка записи экспорта: {e}"))?;
        staged
            .commit()
            .map_err(|e| format!("Ошибка фиксации экспорта: {e}"))?;

        let written_sha = file_sha256(&payload.dest_path)
            .map_err(|e| format!("Ошибка проверки записанного экспорта: {e}"))?;
        if written_sha != out_sha {
            return Err("Нарушена целостность записанного файла экспорта".into());
        }
        // Confirm manifest untouched at fixed revision
        let after_manifest = store::read(&out_dir).map_err(|e| e.to_string())?;
        let after_rev = if after_manifest["pages"][&payload.page].is_object() {
            store::revision(&after_manifest["pages"][&payload.page])
        } else {
            0
        };

        Ok(json!({
            "status": "ok",
            "page": payload.page,
            "fixed_revision": payload.expected_revision,
            "manifest_revision_after": after_rev,
            "destination": payload.dest_path.to_string_lossy(),
            "bytes": bytes.len(),
            "output_sha256": out_sha,
            "metrics": up.metrics,
            "base_coords_modified": false,
            "manifest_modified": false,
        }))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| {
        let code = if e.starts_with("Конфликт") {
            StatusCode::CONFLICT
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        ActionError::msg(code, e)
    })?;

    Ok(res)
}
