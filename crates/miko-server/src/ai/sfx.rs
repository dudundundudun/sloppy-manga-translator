//! MA-12.3: SFX localization outcomes («Оставить японский / Удалить / Заменить русским»),
//! already-cleaned clean-base rebuild preview with SFX exclusion, mandatory background choice
//! before remove/replace, editable Cyrillic SFX layer validation (glyphs + neighbor bubbles),
//! and zero double appearance in normal typesetting.
use super::actions::{own_tab_session, parse_strict_body, ActionError, ActionResult};
use super::redraw::{
    check_image_bounds, compute_compare_rect, crop_rgb_image, encode_png_data_url,
    ensure_page_in_scope, no_store_json, resolve_scope, safe_page_key, validate_live_page_state,
    PendingArtifactsGuard, RedrawJobPhase, RedrawVariantRecord,
};
use crate::{
    chapter_book,
    folder_job::file_stamp_ns,
    page_store as store,
    redraw_store::{
        compute_final_render_key_with_sfx, load_verified_clean_base, parse_page_layer_meta,
        parse_page_sfx_layers, pin_clean_base, predict_clean_base_filename,
        predict_layer_artifact_names, prepare_page_canvas, stage_and_commit_layer, NewLayerInput,
    },
    studio::encode_rgb_to_data_url,
    translation, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    Json,
};
use image::{GrayImage, RgbImage};
use miko_cleaner::CLEAN_ALGO_VERSION;
use miko_core::{
    compute_l8_pixels_sha256, compute_predecessor_chain_sha256, compute_rgb_pixels_sha256,
    compute_sfx_exclusion_hash, RedrawLayerRef, SfxExclusionRect, SfxLayerItem, SfxOutcome,
    TextBlock,
};
use miko_renderer::{list_available_fonts, RenderOptions};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SfxPreviewRequest {
    pub conversation_id: String,
    pub page: String,
    pub expected_revision: u64,
    pub outcome: SfxOutcome,
    pub rect: [u32; 4],
    #[serde(default)]
    pub sfx_id: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub background_layer_id: Option<String>,
    #[serde(default)]
    pub background_job_id: Option<String>,
    #[serde(default)]
    pub background_variant_id: Option<String>,
    #[serde(default)]
    pub source_original_text: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub pos: Option<[f32; 2]>,
    #[serde(default)]
    pub angle: Option<f32>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub font_size: Option<i32>,
    #[serde(default)]
    pub font_family: Option<String>,
    #[serde(default)]
    pub fill_color: Option<String>,
    #[serde(default)]
    pub stroke_color: Option<String>,
    #[serde(default)]
    pub stroke_width: Option<i32>,
    #[serde(default)]
    pub linked_block_id: Option<i64>,
}

type PendingBgVariant = (RedrawVariantRecord, Arc<RgbImage>, String, String, u8);
type ResolvedBgChoice = (Option<String>, Option<PendingBgVariant>);

/// Captured snapshot validated at `propose(apply_sfx_outcome)` and committed at `confirm`.
#[derive(Clone)]
pub(crate) struct SfxCommitPayload {
    pub folder: String,
    pub lang: String,
    pub page: String,
    pub expected_revision: u64,
    pub source_sha256: String,
    pub outcome: SfxOutcome,
    pub rect: [u32; 4],
    pub sfx_item: SfxLayerItem,
    pub rebuild_clean_base: bool,
    pub pending_bg_variant: Option<PendingBgVariant>,
    pub existing_layers: Vec<RedrawLayerRef>,
}

fn rects_overlap_u32(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
}

fn find_overlapping_block_ids(
    blocks: &[TextBlock],
    rect: [u32; 4],
    linked: Option<i64>,
) -> Vec<i64> {
    let mut ids = Vec::new();
    for b in blocks {
        if b.is_deleted {
            continue;
        }
        if linked == Some(b.id) {
            ids.push(b.id);
            continue;
        }
        if !b.is_free_text {
            continue;
        }
        let br = [
            b.bbox[0].max(0) as u32,
            b.bbox[1].max(0) as u32,
            b.bbox[2].max(0) as u32,
            b.bbox[3].max(0) as u32,
        ];
        let ix0 = br[0].max(rect[0]);
        let iy0 = br[1].max(rect[1]);
        let ix1 = br[2].min(rect[2]);
        let iy1 = br[3].min(rect[3]);
        if ix1 > ix0 && iy1 > iy0 {
            let inter = ((ix1 - ix0) as u64) * ((iy1 - iy0) as u64);
            let ba =
                ((br[2].saturating_sub(br[0])) as u64) * ((br[3].saturating_sub(br[1])) as u64);
            if ba > 0 && inter * 100 >= ba * 45 {
                ids.push(b.id);
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn build_sfx_item(req: &SfxPreviewRequest, bg_layer_id: Option<String>) -> SfxLayerItem {
    let cx = (req.rect[0] as f32 + req.rect[2] as f32) * 0.5;
    let cy = (req.rect[1] as f32 + req.rect[3] as f32) * 0.5;
    let id = req
        .sfx_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            format!(
                "sfx_{}_{}_{}_{}",
                req.rect[0], req.rect[1], req.rect[2], req.rect[3]
            )
        });
    SfxLayerItem {
        id,
        candidate_id: req.candidate_id.clone(),
        outcome: req.outcome,
        rect: req.rect,
        background_layer_id: bg_layer_id,
        source_original_text: req.source_original_text.clone(),
        text: req.text.clone().unwrap_or_default(),
        pos: req.pos.unwrap_or([cx, cy]),
        angle: req.angle.unwrap_or(0.0).clamp(-180.0, 180.0),
        scale: req.scale.unwrap_or(1.0).clamp(0.25, 4.0),
        font_size: req.font_size.unwrap_or(34).clamp(10, 180),
        font_family: req.font_family.clone(),
        fill_color: req
            .fill_color
            .clone()
            .unwrap_or_else(|| "#141418".to_string()),
        stroke_color: req
            .stroke_color
            .clone()
            .unwrap_or_else(|| "#FFFFFF".to_string()),
        stroke_width: req.stroke_width.unwrap_or(4).clamp(0, 16),
        enabled: true,
        linked_block_id: req.linked_block_id,
    }
}

fn count_diff_pixels_in_rect(a: &RgbImage, b: &RgbImage, rect: [u32; 4]) -> usize {
    let mut diffs = 0usize;
    let x1 = rect[2].min(a.width()).min(b.width());
    let y1 = rect[3].min(a.height()).min(b.height());
    for y in rect[1]..y1 {
        for x in rect[0]..x1 {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let max_d = pa[0]
                .abs_diff(pb[0])
                .max(pa[1].abs_diff(pb[1]))
                .max(pa[2].abs_diff(pb[2]));
            if max_d >= 12 {
                diffs += 1;
            }
        }
    }
    diffs
}

#[allow(clippy::too_many_arguments)]
fn resolve_background_selection(
    session: &mut super::Session,
    folder: &str,
    lang: &str,
    page: &str,
    expected_revision: u64,
    live_src_sha: &str,
    existing_layers: &[RedrawLayerRef],
    rect: [u32; 4],
    bg_layer_id: Option<&str>,
    bg_job_id: Option<&str>,
    bg_variant_id: Option<&str>,
) -> ActionResult<ResolvedBgChoice> {
    if let Some(lid) = bg_layer_id.map(str::trim).filter(|s| !s.is_empty()) {
        let layer = existing_layers
            .iter()
            .find(|l| l.id == lid && l.enabled)
            .ok_or_else(|| {
                ActionError::msg(
                    StatusCode::CONFLICT,
                    "Указанный слой фона не найден или отключён — выберите фон перед удалением/заменой SFX",
                )
            })?;
        if !rects_overlap_u32(layer.rect, rect) {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Выбранный слой фона не покрывает область звука SFX",
            ));
        }
        return Ok((Some(layer.id.clone()), None));
    }

    if let (Some(jid), Some(vid)) = (
        bg_job_id.map(str::trim).filter(|s| !s.is_empty()),
        bg_variant_id.map(str::trim).filter(|s| !s.is_empty()),
    ) {
        let job = session
            .redraw
            .get_job(jid)
            .or_else(|| session.smart.get_gallery_item_job(jid))
            .ok_or_else(|| {
                ActionError::msg(
                    StatusCode::CONFLICT,
                    "Вариант фона не найден или устарел — выберите фон повторно",
                )
            })?;
        if job.folder != folder
            || job.lang != lang
            || job.page != page
            || job.page_revision != expected_revision
            || job.source_sha256 != live_src_sha
        {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Вариант фона относится к другой странице/ревизии",
            ));
        }
        let g = job.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.phase != RedrawJobPhase::Done {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Расчёт варианта фона не завершён или устарел",
            ));
        }
        let variant = g
            .variants
            .iter()
            .find(|v| v.variant_id == vid)
            .cloned()
            .ok_or_else(|| {
                ActionError::msg(StatusCode::CONFLICT, "Вариант фона не найден в задании")
            })?;
        let cb_rgb = g
            .clean_base_rgb
            .clone()
            .ok_or_else(|| ActionError::msg(StatusCode::CONFLICT, "Буфер основы освобождён"))?;
        return Ok((
            None,
            Some((
                variant,
                cb_rgb,
                g.algo_version.clone(),
                g.clean_state_hash.clone(),
                job.expand_px,
            )),
        ));
    }

    Err(ActionError::msg(
        StatusCode::CONFLICT,
        "Удаление или замена звука возможны только после выбора фона (MA-12.3): выберите принятый слой фона или вариант ретуши",
    ))
}

/// `POST /ai/sfx/preview` — read-only preview of all 3 SFX outcomes with zero disk writes:
/// - `keep_japanese`: detects whether original SFX was already cleaned and previews clean-base rebuild with exclusion;
/// - `remove`: enforces chosen background first and compares original vs cleaned background;
/// - `replace_russian`: enforces chosen background, validates Cyrillic glyphs & neighbor speech bubbles,
///   renders slanted Cyrillic SFX onto background, and compares with original.
pub(crate) async fn preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Локализация SFX (MA-12.3) отключена (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let req: SfxPreviewRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, page_val, live_src_sha) = validate_live_page_state(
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
    let (pw, ph) = check_image_bounds(&src_p)?;
    if req.rect[0] >= req.rect[2]
        || req.rect[1] >= req.rect[3]
        || req.rect[2] > pw
        || req.rect[3] > ph
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            format!(
                "Некорректная область SFX {:?} для страницы {pw}×{ph}",
                req.rect
            ),
        ));
    }

    let (existing_cb, existing_layers, existing_excl) = if page_val.is_object() {
        parse_page_layer_meta(&page_val).map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?
    } else {
        (None, Vec::new(), Vec::new())
    };
    let blocks: Vec<TextBlock> = if page_val.is_object() {
        serde_json::from_value(page_val["blocks"].clone()).unwrap_or_default()
    } else {
        Vec::new()
    };

    // Enforce background choice before Remove or ReplaceRussian (MA-12.3)
    let (resolved_bg_id, pending_bg) = match req.outcome {
        SfxOutcome::KeepJapanese => (None, None),
        SfxOutcome::Remove | SfxOutcome::ReplaceRussian => {
            own_tab_session(&state, &h, &req.conversation_id, false, |session| {
                resolve_background_selection(
                    session,
                    &scope.folder,
                    &scope.lang,
                    &page_name,
                    req.expected_revision,
                    &live_src_sha,
                    &existing_layers,
                    req.rect,
                    req.background_layer_id.as_deref(),
                    req.background_job_id.as_deref(),
                    req.background_variant_id.as_deref(),
                )
            })?
        }
    };

    let sfx_item = build_sfx_item(&req, resolved_bg_id.clone());
    let overlap_blocks = find_overlapping_block_ids(&blocks, req.rect, req.linked_block_id);
    let cyrillic_fonts: Vec<Value> = list_available_fonts(&state.base_dir.join("fonts"))
        .into_iter()
        .filter(|f| f.supports_ru)
        .map(|f| json!({"id": f.id, "name": f.name, "filename": f.filename}))
        .collect();

    let st_c = state.clone();
    let out_dir_c = scope.out_dir.clone();
    let page_val_c = page_val.clone();
    let rect = req.rect;
    let outcome = req.outcome;
    let sfx_item_c = sfx_item.clone();

    let preview_json = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let orig_rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования оригинала: {e}"))?
            .to_rgb8();
        let cfg = st_c
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        clean_opts.sfx_exclusions = existing_excl.clone();

        let current_prepared = prepare_page_canvas(
            &st_c,
            "SFX · просмотр текущей основы",
            Some(&src_p),
            Some(&out_dir_c),
            page_val_c.is_object().then_some(&page_val_c),
            &orig_rgb,
            &blocks,
            clean_opts.clone(),
        )?;
        let cmp_rect = compute_compare_rect(
            [
                rect[0] as i32,
                rect[1] as i32,
                rect[2] as i32,
                rect[3] as i32,
            ],
            pw,
            ph,
        );
        let (orig_crop_url, _) = encode_png_data_url(&crop_rgb_image(&orig_rgb, cmp_rect))?;
        let (cur_base_url, _) =
            encode_png_data_url(&crop_rgb_image(&current_prepared.canvas, cmp_rect))?;

        match outcome {
            SfxOutcome::KeepJapanese => {
                let diff_px = count_diff_pixels_in_rect(&orig_rgb, &current_prepared.canvas, rect);
                let already_cleaned = diff_px > 0;
                let mut next_excl = existing_excl.clone();
                let excl_id = format!("sfx_keep_{}_{}_{}_{}", rect[0], rect[1], rect[2], rect[3]);
                if !next_excl.iter().any(|e| e.rect == rect) {
                    next_excl.push(SfxExclusionRect {
                        id: excl_id,
                        rect,
                        reason: "Оставить японский SFX (MA-12.3)".into(),
                    });
                }
                // Recompute clean base WITH SFX exclusion purely in memory (zero disk writes)
                let mut rebuild_opts = translation::clean_options(&cfg.pipeline_mode, false);
                rebuild_opts.sfx_exclusions = next_excl.clone();
                rebuild_opts.source_sha256 = Some(live_src_sha.clone());
                let rebuilt = prepare_page_canvas(
                    &st_c,
                    "SFX · предпросмотр пересборки основы",
                    Some(&src_p),
                    None,
                    None,
                    &orig_rgb,
                    &blocks,
                    rebuild_opts,
                )?;
                let restored_diff = count_diff_pixels_in_rect(&orig_rgb, &rebuilt.canvas, rect);
                let (rebuilt_url, _) =
                    encode_png_data_url(&crop_rgb_image(&rebuilt.canvas, cmp_rect))?;
                let overlapping_layers: Vec<String> = existing_layers
                    .iter()
                    .filter(|l| l.enabled && rects_overlap_u32(l.rect, rect))
                    .map(|l| l.id.clone())
                    .collect();
                Ok(json!({
                    "status": "ok",
                    "outcome": "keep_japanese",
                    "page": page_name,
                    "page_revision": req.expected_revision,
                    "rect": rect,
                    "compare_rect": cmp_rect,
                    "already_cleaned": already_cleaned,
                    "requires_base_rebuild": already_cleaned || existing_cb.is_some(),
                    "cleaned_diff_pixels": diff_px,
                    "rebuilt_diff_vs_original": restored_diff,
                    "overlapping_layer_ids": overlapping_layers,
                    "suppressed_block_ids": overlap_blocks,
                    "original_crop_data_url": orig_crop_url,
                    "current_base_crop_data_url": cur_base_url,
                    "rebuilt_base_crop_data_url": rebuilt_url,
                    "preview_crop_data_url": rebuilt_url,
                    "disk_writes": 0,
                }))
            }
            SfxOutcome::Remove | SfxOutcome::ReplaceRussian => {
                // Start from current canvas and paste pending background variant if supplied
                let mut bg_canvas = (*current_prepared.canvas).clone();
                if let Some((ref var, _, _, _, _)) = pending_bg {
                    let vr = var.rect;
                    let vw = (vr[2] - vr[0]) as usize;
                    let vh = (vr[3] - vr[1]) as usize;
                    for ly in 0..vh {
                        for lx in 0..vw {
                            let i = ly * vw + lx;
                            if var.mask_a[i] > 0 {
                                let o = i * 3;
                                bg_canvas.put_pixel(
                                    (vr[0] + lx as i32) as u32,
                                    (vr[1] + ly as i32) as u32,
                                    image::Rgb([
                                        var.patch_rgb[o],
                                        var.patch_rgb[o + 1],
                                        var.patch_rgb[o + 2],
                                    ]),
                                );
                            }
                        }
                    }
                }
                let def_font = cfg.resolve_default_font_path(&st_c.base_dir);
                let mut preview_canvas = bg_canvas.clone();
                let validation = if outcome == SfxOutcome::ReplaceRussian {
                    let v = st_c.renderer.validate_sfx_item(
                        &sfx_item_c,
                        (pw, ph),
                        &blocks,
                        def_font.as_deref(),
                    );
                    if v.valid {
                        let _ = st_c.renderer.render_sfx_layers(
                            &mut preview_canvas,
                            std::slice::from_ref(&sfx_item_c),
                            &blocks,
                            def_font.as_deref(),
                        );
                    }
                    Some(v)
                } else {
                    None
                };

                let (bg_url, _) = encode_png_data_url(&crop_rgb_image(&bg_canvas, cmp_rect))?;
                let (prev_url, _) =
                    encode_png_data_url(&crop_rgb_image(&preview_canvas, cmp_rect))?;
                Ok(json!({
                    "status": "ok",
                    "outcome": outcome.as_str(),
                    "page": page_name,
                    "page_revision": req.expected_revision,
                    "rect": rect,
                    "compare_rect": cmp_rect,
                    "background_ready": true,
                    "background_layer_id": resolved_bg_id,
                    "suppressed_block_ids": overlap_blocks,
                    "sfx_item": sfx_item_c,
                    "validation": validation,
                    "cyrillic_fonts": cyrillic_fonts,
                    "original_crop_data_url": orig_crop_url,
                    "background_crop_data_url": bg_url,
                    "preview_crop_data_url": prev_url,
                    "disk_writes": 0,
                }))
            }
        }
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    Ok(no_store_json(StatusCode::OK, preview_json))
}

/// Prepares verified MA-05 proposal payload for `ActionKind::ApplySfxOutcome`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_apply_sfx_proposal(
    state: &AppState,
    session: &mut super::Session,
    folder: &str,
    lang: &str,
    allowed_pages: &[String],
    args: &SfxPreviewRequest,
) -> ActionResult<(Value, SfxCommitPayload)> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Локализация SFX (MA-12.3) отключена (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let page_name = safe_page_key(&args.page)?.to_string();
    if !allowed_pages.is_empty() && !allowed_pages.iter().any(|p| p == &page_name) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы выбранной области чтения",
        ));
    }
    let (src_dir, out_dir) =
        chapter_book::paths(state, folder, lang).map_err(|(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    let (src_p, _dest_p, page_val, live_src_sha) =
        validate_live_page_state(&src_dir, &out_dir, &page_name, args.expected_revision)?;
    let (pw, ph) = check_image_bounds(&src_p)?;
    if args.rect[0] >= args.rect[2]
        || args.rect[1] >= args.rect[3]
        || args.rect[2] > pw
        || args.rect[3] > ph
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Некорректная область SFX",
        ));
    }

    let (_existing_cb, existing_layers, _existing_excl) = if page_val.is_object() {
        parse_page_layer_meta(&page_val).map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?
    } else {
        (None, Vec::new(), Vec::new())
    };
    let blocks: Vec<TextBlock> = if page_val.is_object() {
        serde_json::from_value(page_val["blocks"].clone()).unwrap_or_default()
    } else {
        Vec::new()
    };

    let (resolved_bg_id, pending_bg) = match args.outcome {
        SfxOutcome::KeepJapanese => (None, None),
        SfxOutcome::Remove | SfxOutcome::ReplaceRussian => resolve_background_selection(
            session,
            folder,
            lang,
            &page_name,
            args.expected_revision,
            &live_src_sha,
            &existing_layers,
            args.rect,
            args.background_layer_id.as_deref(),
            args.background_job_id.as_deref(),
            args.background_variant_id.as_deref(),
        )?,
    };

    let sfx_item = build_sfx_item(args, resolved_bg_id.clone());
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let def_font = cfg.resolve_default_font_path(&state.base_dir);

    let validation = if args.outcome == SfxOutcome::ReplaceRussian {
        if sfx_item.text.trim().is_empty() {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Укажите русский текст для замены звука (SFX)",
            ));
        }
        let v = state
            .renderer
            .validate_sfx_item(&sfx_item, (pw, ph), &blocks, def_font.as_deref());
        if !v.valid {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                format!(
                    "Выбранный шрифт не поддерживает все глифы текста SFX (пропущены: {:?})",
                    v.missing_glyphs
                ),
            ));
        }
        Some(v)
    } else {
        None
    };

    let rebuild_clean_base = args.outcome == SfxOutcome::KeepJapanese;

    let payload = SfxCommitPayload {
        folder: folder.to_string(),
        lang: lang.to_string(),
        page: page_name.clone(),
        expected_revision: args.expected_revision,
        source_sha256: live_src_sha,
        outcome: args.outcome,
        rect: args.rect,
        sfx_item: sfx_item.clone(),
        rebuild_clean_base,
        pending_bg_variant: pending_bg,
        existing_layers,
    };

    let preview = json!({
        "action": "apply_sfx_outcome",
        "category": "mutate",
        "title": format!("Применить исход звука SFX: {}", args.outcome.label_ru()),
        "page": page_name,
        "expected_revision": args.expected_revision,
        "outcome": args.outcome.as_str(),
        "outcome_label": args.outcome.label_ru(),
        "rect": args.rect,
        "rebuild_clean_base": rebuild_clean_base,
        "background_layer_id": resolved_bg_id,
        "sfx_item": sfx_item,
        "validation": validation,
        "write_bounds": {
            "max_pages": 1,
            "source_original_modified": false,
        },
        "rollback_note": "Создастся новая ревизия страницы; откат к предыдущей ревизии доступен в истории без модели.",
    });

    Ok((preview, payload))
}

/// Executes confirmed MA-12.3 SFX outcome publication atomically via `page_store::publish`.
pub(super) async fn commit_sfx_outcome(
    state: Arc<AppState>,
    payload: SfxCommitPayload,
) -> ActionResult<Value> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Локализация SFX (MA-12.3) отключена (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let (src_dir, out_dir) = chapter_book::paths(&state, &payload.folder, &payload.lang).map_err(
        |(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        },
    )?;

    let st_clone = state.clone();
    let published = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (src_p, dest_p, page_val, live_src_sha) =
            validate_live_page_state(&src_dir, &out_dir, &payload.page, payload.expected_revision)
                .map_err(|e| e.detail().to_owned())?;
        if live_src_sha != payload.source_sha256 {
            return Err("Конфликт: исходник страницы изменился перед применением SFX".into());
        }

        let (mut live_cb, mut live_layers, mut live_excl) = if page_val.is_object() {
            parse_page_layer_meta(&page_val)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        let live_ids: Vec<&str> = live_layers.iter().map(|l| l.id.as_str()).collect();
        let exp_ids: Vec<&str> = payload
            .existing_layers
            .iter()
            .map(|l| l.id.as_str())
            .collect();
        if live_ids != exp_ids {
            return Err("Конфликт: список слоёв страницы изменился после предпросмотра SFX".into());
        }
        let mut live_sfx_layers = if page_val.is_object() {
            parse_page_sfx_layers(&page_val)
        } else {
            Vec::new()
        };
        let mut blocks: Vec<TextBlock> = if page_val.is_object() {
            serde_json::from_value(page_val["blocks"].clone()).unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut pin_guard = PendingArtifactsGuard::new(&st_clone);
        let mut final_sfx_item = payload.sfx_item.clone();
        let mut newly_committed_bg_layer_id: Option<String> = None;

        // Suppress overlapping/linked free-text dialogue blocks to guarantee ZERO double appearance!
        let suppress_ids =
            find_overlapping_block_ids(&blocks, payload.rect, final_sfx_item.linked_block_id);
        let suppress_tag = match payload.outcome {
            SfxOutcome::KeepJapanese => "sfx_kept_japanese",
            SfxOutcome::Remove => "sfx_removed",
            SfxOutcome::ReplaceRussian => "sfx_replaced_russian",
        };
        for blk in &mut blocks {
            if suppress_ids.contains(&blk.id) {
                blk.skip_reason = Some(suppress_tag.to_string());
            }
        }

        let orig_rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования оригинала: {e}"))?
            .to_rgb8();
        let cfg = st_clone
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        match payload.outcome {
            SfxOutcome::KeepJapanese => {
                // Add exclusion rect so standard cleaning never erases the original Japanese SFX
                if !live_excl.iter().any(|e| e.rect == payload.rect) {
                    live_excl.push(SfxExclusionRect {
                        id: format!(
                            "sfx_keep_{}_{}_{}_{}",
                            payload.rect[0], payload.rect[1], payload.rect[2], payload.rect[3]
                        ),
                        rect: payload.rect,
                        reason: "Оставить японский SFX (MA-12.3)".into(),
                    });
                }
                // Rebuild & pin clean base B with SFX exclusion on this blocking thread (no async block_on!)
                if payload.rebuild_clean_base {
                    let mut rebuild_opts = translation::clean_options(&cfg.pipeline_mode, false);
                    rebuild_opts.sfx_exclusions = live_excl.clone();
                    rebuild_opts.source_sha256 = Some(live_src_sha.clone());
                    let rebuilt = prepare_page_canvas(
                        &st_clone,
                        "SFX · пересборка основы с защитой звука",
                        Some(&src_p),
                        None,
                        None,
                        &orig_rgb,
                        &blocks,
                        rebuild_opts,
                    )?;
                    let rebuilt_rgb = &rebuilt.canvas;
                    let sfx_hash = compute_sfx_exclusion_hash(&live_excl);
                    let px_sha = compute_rgb_pixels_sha256(
                        rebuilt_rgb.as_raw(),
                        rebuilt_rgb.width(),
                        rebuilt_rgb.height(),
                    );
                    let (_, fname) =
                        predict_clean_base_filename(&live_src_sha, &px_sha, &sfx_hash);
                    pin_guard.pin(fname);
                    let pinned = pin_clean_base(
                        &out_dir,
                        &src_p,
                        rebuilt_rgb,
                        &live_excl,
                        CLEAN_ALGO_VERSION,
                        &px_sha,
                    )?;
                    // Drop any redraw layers that belonged to the obsolete base before SFX restore
                    live_layers.retain(|l| l.base_id == pinned.id);
                    live_cb = Some(pinned);
                }
                // Remove any Russian replacement SFX on the same rect
                live_sfx_layers.retain(|s| s.id != final_sfx_item.id && s.rect != payload.rect);
                live_sfx_layers.push(final_sfx_item.clone());
            }
            SfxOutcome::Remove | SfxOutcome::ReplaceRussian => {
                // Commit pending background redraw variant atomically if user picked an unapplied variant
                if let Some((ref var, ref cb_rgb, ref algo_ver, ref clean_hash, exp_px)) =
                    payload.pending_bg_variant
                {
                    let sfx_hash = compute_sfx_exclusion_hash(&live_excl);
                    let cb_sha =
                        compute_rgb_pixels_sha256(cb_rgb.as_raw(), cb_rgb.width(), cb_rgb.height());
                    let (_, base_fname) =
                        predict_clean_base_filename(&live_src_sha, &cb_sha, &sfx_hash);
                    pin_guard.pin(base_fname);
                    let base = if let Some(b) = live_cb.clone() {
                        load_verified_clean_base(&out_dir, &b, Some(&live_src_sha))?;
                        b
                    } else {
                        pin_clean_base(
                            &out_dir,
                            &src_p,
                            cb_rgb,
                            &live_excl,
                            algo_ver,
                            clean_hash,
                        )?
                    };

                    let vr = var.rect;
                    let vw = (vr[2] - vr[0]) as u32;
                    let vh = (vr[3] - vr[1]) as u32;
                    let rect_u32 = [vr[0] as u32, vr[1] as u32, vr[2] as u32, vr[3] as u32];
                    let patch_img = RgbImage::from_raw(vw, vh, var.patch_rgb.clone())
                        .ok_or_else(|| "Некорректный буфер фона SFX".to_string())?;
                    let mask_img = GrayImage::from_raw(vw, vh, var.mask_a.clone())
                        .ok_or_else(|| "Некорректная маска фона SFX".to_string())?;
                    let pred_sha =
                        compute_predecessor_chain_sha256(&base.pixels_sha256, &live_layers);
                    let px_sha = compute_rgb_pixels_sha256(patch_img.as_raw(), vw, vh);
                    let m_sha = compute_l8_pixels_sha256(mask_img.as_raw(), vw, vh);
                    let (_, px_f, m_f) = predict_layer_artifact_names(
                        &base.id,
                        &pred_sha,
                        rect_u32,
                        &px_sha,
                        &m_sha,
                        payload.expected_revision,
                    );
                    pin_guard.pin(px_f);
                    pin_guard.pin(m_f);

                    let safe_params = json!({
                        "executor": var.executor.as_str(),
                        "resolved_method": var.resolved_method,
                        "expand_px": exp_px,
                        "sfx_background_for": final_sfx_item.id,
                    });
                    let bg_layer = stage_and_commit_layer(
                        &out_dir,
                        &NewLayerInput {
                            base: &base,
                            basis_revision: payload.expected_revision,
                            predecessors: &live_layers,
                            rect: rect_u32,
                            patch_rgb: &patch_img,
                            mask_l8: &mask_img,
                            method: &var.resolved_method,
                            method_version: "ma12-sfx-bg-v1",
                            origin: "sfx_background",
                            reason: "Фон для локализации SFX (MA-12.3)",
                            params: &safe_params,
                        },
                    )?;
                    newly_committed_bg_layer_id = Some(bg_layer.id.clone());
                    final_sfx_item.background_layer_id = Some(bg_layer.id.clone());
                    live_cb = Some(base);
                    live_layers.push(bg_layer);
                }

                // Update or insert editable SFX layer item
                if let Some(pos) = live_sfx_layers.iter().position(|s| s.id == final_sfx_item.id) {
                    live_sfx_layers[pos] = final_sfx_item.clone();
                } else {
                    live_sfx_layers.push(final_sfx_item.clone());
                }
            }
        }

        let next_meta = json!({
            "clean_base": live_cb,
            "redraw_layers": live_layers,
            "sfx_exclusions": live_excl,
            "sfx_layers": live_sfx_layers,
        });
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.sfx_exclusions = live_excl.clone();

        let prepared = prepare_page_canvas(
            &st_clone,
            "SFX · публикация результата",
            Some(&src_p),
            Some(&out_dir),
            Some(&next_meta),
            &orig_rgb,
            &blocks,
            clean_opts,
        )?;

        let uppercase = page_val["uppercase"].as_bool().unwrap_or(cfg.uppercase);
        let min_fs = page_val["min_font_size"]
            .as_i64()
            .unwrap_or(cfg.min_font_size as i64) as i32;
        let max_fs = page_val["max_font_size"]
            .as_i64()
            .unwrap_or(cfg.max_font_size as i64) as i32;
        let scale_pct = page_val["font_scale_pct"]
            .as_u64()
            .unwrap_or(cfg.font_scale_pct as u64) as u32;
        let overflow_mode = page_val["overflow_mode"]
            .as_str()
            .unwrap_or(&cfg.overflow_mode)
            .to_owned();
        let font = page_val["default_font"]
            .as_str()
            .unwrap_or(&cfg.default_font)
            .to_owned();
        let mut style_cfg = cfg.clone();
        style_cfg.default_font = font.clone();
        let typo_sig = json!({
            "font": font,
            "min": min_fs,
            "max": max_fs,
            "scale": scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });

        let (rr, sfx_rep) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &live_sfx_layers,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: scale_pct,
                    uppercase,
                    overflow_mode: overflow_mode.clone(),
                    default_font_path: style_cfg.resolve_default_font_path(&st_clone.base_dir),
                },
            )
            .map_err(|e| e.to_string())?;

        let mut page_data = store::page_data(&blocks);
        page_data["target_lang"] = json!(payload.lang);
        page_data["uppercase"] = json!(uppercase);
        page_data["min_font_size"] = json!(min_fs);
        page_data["max_font_size"] = json!(max_fs);
        page_data["font_scale_pct"] = json!(scale_pct);
        page_data["overflow_mode"] = json!(overflow_mode);
        page_data["default_font"] = json!(font);
        page_data["source_sha256"] = json!(prepared.source_sha256);
        page_data["composite_hash"] = json!(prepared.composite_hash);
        page_data["final_render_key"] = json!(compute_final_render_key_with_sfx(
            &prepared.composite_hash,
            &blocks,
            &typo_sig,
            &live_excl,
            &live_sfx_layers,
        ));
        page_data["clean_base"] = next_meta["clean_base"].clone();
        page_data["redraw_layers"] = next_meta["redraw_layers"].clone();
        page_data["sfx_exclusions"] = next_meta["sfx_exclusions"].clone();
        page_data["sfx_layers"] = next_meta["sfx_layers"].clone();

        let source_stamp = store::stamp(&src_p);
        let encoded = store::encode(&dest_p, &rr.rendered)?;
        let version = store::publish(
            &src_p,
            &dest_p,
            payload.expected_revision,
            &source_stamp,
            page_data,
            &encoded,
        )?;
        store::mirror(&st_clone, &src_p, &payload.lang, &source_stamp, &blocks);
        let _ = file_stamp_ns(&src_p);
        let preview = encode_rgb_to_data_url(&rr.rendered, "png").ok();

        Ok(json!({
            "status": "ok",
            "page": payload.page,
            "outcome": payload.outcome.as_str(),
            "previous_revision": payload.expected_revision,
            "revision": version["revision"],
            "version": version,
            "sfx_item": final_sfx_item,
            "sfx_layers_count": live_sfx_layers.len(),
            "sfx_rendered_count": sfx_rep.rendered_count,
            "background_layer_id": newly_committed_bg_layer_id.or(final_sfx_item.background_layer_id),
            "suppressed_block_ids": suppress_ids,
            "blocks_rendered": rr.blocks_rendered,
            "blocks": blocks,
            "preview_data_url": preview,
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

    Ok(published)
}
