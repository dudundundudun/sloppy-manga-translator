//! MA-10 Layers, history, export, recovery, and safe GC endpoints (`/ai/layers/*`).
//! Read, export, rollback/restore, and incomplete-output recovery remain available
//! even when the layer editor is disabled via `--no-ai-layers` (MA-10.4).
use super::actions::{
    own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
};
use crate::{
    chapter_book,
    folder_job::file_stamp_ns,
    page_store as store,
    redraw_store::{
        self, backup_inventory, compose_layers, file_sha256, gc_redraw_artifacts_with,
        inspect_page_layers, load_verified_clean_base, load_verified_layer, measure_redraw_storage,
        parse_page_layer_meta, prepare_page_canvas,
    },
    studio::encode_rgb_to_data_url,
    translation, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::ImageFormat;
use miko_core::TextBlock;
use miko_renderer::RenderOptions;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{io::Cursor, path::Path, sync::Arc};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayersListRequest {
    conversation_id: String,
    #[serde(default)]
    page: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayersExportRequest {
    conversation_id: String,
    page: String,
    /// `"composed"` | `"clean_base"` | `"layer_pixels"` | `"layer_mask"`
    #[serde(default = "default_export_target")]
    target: String,
    #[serde(default)]
    layer_id: Option<String>,
}

fn default_export_target() -> String {
    "composed".to_string()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayersRestoreRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    target_revision: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayersRecoverRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayersGcRequest {
    conversation_id: String,
}

fn safe_page_key(name: &str) -> ActionResult<&str> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.contains(['/', '\\', ':', '*', '?', '"', '|', '<', '>', '\0'])
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Некорректное имя страницы",
        ));
    }
    Ok(trimmed)
}

struct AuthorizedLayerScope {
    src_dir: std::path::PathBuf,
    out_dir: std::path::PathBuf,
    lang: String,
    pages: Vec<String>,
}

fn ensure_page_in_scope(scope: &AuthorizedLayerScope, page: &str) -> ActionResult<()> {
    if !scope.pages.is_empty() && !scope.pages.iter().any(|p| p == page) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы выбранной области чтения",
        ));
    }
    Ok(())
}

fn resolve_scope_paths(
    state: &AppState,
    h: &HeaderMap,
    conversation_id: &str,
) -> ActionResult<AuthorizedLayerScope> {
    let scope = own_tab_session(state, h, conversation_id, false, |s| {
        resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Сначала откройте главу в области чтения Мико",
            )
        })
    })?;
    let (src_dir, out_dir) =
        chapter_book::paths(state, &scope.folder, &scope.lang).map_err(|(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    Ok(AuthorizedLayerScope {
        src_dir,
        out_dir,
        lang: scope.lang,
        pages: scope.pages,
    })
}

fn describe_page_layers(
    src_dir: &Path,
    out_dir: &Path,
    manifest: &Value,
    page_name: &str,
) -> Value {
    let page = &manifest["pages"][page_name];
    let src_path = src_dir.join(page_name);
    let live_src_sha = file_sha256(&src_path).ok();
    let verif = inspect_page_layers(out_dir, page, live_src_sha.as_deref());
    let output_integrity = store::inspect_output_state(out_dir, manifest, page_name);
    let (integrity_code, integrity_detail) = match &output_integrity {
        store::OutputIntegrity::Verified => ("verified", Value::Null),
        store::OutputIntegrity::LegacyOk => ("legacy_ok", Value::Null),
        store::OutputIntegrity::Incomplete { reason } => ("incomplete", json!(reason)),
        store::OutputIntegrity::TamperedConflict {
            expected_sha256,
            actual_sha256,
            stamp_matched,
        } => (
            "tampered_conflict",
            json!({
                "expected_sha256": expected_sha256,
                "actual_sha256": actual_sha256,
                "stamp_matched": stamp_matched,
            }),
        ),
    };

    let (clean_base_opt, layers_vec, sfx_vec) =
        parse_page_layer_meta(page).unwrap_or((None, Vec::new(), Vec::new()));

    let history_entries: Vec<Value> = manifest["history"][page_name]
        .as_array()
        .into_iter()
        .flatten()
        .rev()
        .map(|h| {
            let rev = store::revision(h);
            let lc = h["redraw_layers"].as_array().map_or(0, Vec::len);
            let has_base = h["clean_base"].is_object();
            let restorable = store::current(h, &src_path);
            json!({
                "revision": rev,
                "updated_at": h["updated_at"],
                "blocks_count": h["blocks_count"],
                "layers_count": lc,
                "has_clean_base": has_base,
                "output_sha256": h["output_sha256"],
                "restorable": restorable,
            })
        })
        .collect();

    match verif {
        Ok(v) => {
            let layers_json: Vec<Value> = layers_vec
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let check = v.items.get(idx);
                    json!({
                        "id": l.id,
                        "index": idx,
                        "base_id": l.base_id,
                        "basis_revision": l.basis_revision,
                        "predecessor_ids": l.predecessor_ids,
                        "rect": l.rect,
                        "method": l.method,
                        "method_version": l.method_version,
                        "origin": l.origin,
                        "reason": l.reason,
                        "enabled": l.enabled,
                        "created_at": l.created_at,
                        "status": check.map(|c| c.status.as_str()).unwrap_or("ok"),
                        "detail": check.and_then(|c| c.detail.clone()),
                    })
                })
                .collect();
            let clean_base_json = clean_base_opt.map(|b| {
                let bytes = std::fs::metadata(redraw_store::redraw_dir(out_dir).join(&b.file))
                    .map(|m| m.len())
                    .unwrap_or(0);
                json!({
                    "id": b.id,
                    "file": b.file,
                    "width": b.width,
                    "height": b.height,
                    "format": b.format,
                    "algo_version": b.algo_version,
                    "sfx_exclusion_hash": b.sfx_exclusion_hash,
                    "verified": v.clean_base_verified,
                    "bytes": bytes,
                })
            });
            json!({
                "page": page_name,
                "revision": store::revision(page),
                "layer_state": v.state,
                "has_clean_base": v.has_clean_base,
                "clean_base_verified": v.clean_base_verified,
                "clean_base": clean_base_json,
                "layers_count": layers_json.len(),
                "layers": layers_json,
                "sfx_exclusions_count": sfx_vec.len(),
                "missing_refs": v.missing_refs,
                "blocked_layer_ids": v.blocked_layer_ids,
                "output_integrity": integrity_code,
                "output_integrity_detail": integrity_detail,
                "output_sha256": page["output_sha256"],
                "history": history_entries,
            })
        }
        Err(err) => json!({
            "page": page_name,
            "revision": store::revision(page),
            "layer_state": "missing_ref",
            "has_clean_base": false,
            "clean_base_verified": false,
            "clean_base": Value::Null,
            "layers_count": 0,
            "layers": [],
            "sfx_exclusions_count": 0,
            "missing_refs": [err],
            "blocked_layer_ids": [],
            "output_integrity": integrity_code,
            "output_integrity_detail": integrity_detail,
            "output_sha256": page["output_sha256"],
            "history": history_entries,
        }),
    }
}

/// `POST /ai/layers/list` — read-only inspection of layers, pinned clean bases,
/// output integrity, history revisions, and `.miko/redraw/` storage quotas.
pub(crate) async fn list(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    let req: LayersListRequest = parse_strict_body(&body)?;
    let scope = resolve_scope_paths(&state, &h, &req.conversation_id)?;
    let manifest = store::read(&scope.out_dir)
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Ошибка манифеста: {e}")))?;

    let mut page_names: Vec<String> = if let Some(ref wanted) = req.page {
        let key = safe_page_key(wanted)?;
        ensure_page_in_scope(&scope, key)?;
        vec![key.to_string()]
    } else if !scope.pages.is_empty() {
        scope.pages.clone()
    } else {
        let mut names: Vec<String> = manifest["pages"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, _)| k.clone())
            .collect();
        names.sort_by(|a, b| crate::folder_index::natural_cmp(a, b));
        names
    };

    if page_names.is_empty() {
        page_names = crate::folder_index::collect_folder_images(&scope.src_dir)
            .into_iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
            .collect();
    }

    let pages: Vec<Value> = page_names
        .iter()
        .map(|name| describe_page_layers(&scope.src_dir, &scope.out_dir, &manifest, name))
        .collect();
    let storage = measure_redraw_storage(&scope.out_dir);
    let backup = backup_inventory(&scope.out_dir).unwrap_or_else(|_| json!({}));
    let editor_enabled = state.layers_editor_enabled();

    Ok(Json(json!({
        "status": "ok",
        "target_lang": scope.lang,
        "editor_enabled": editor_enabled,
        "creation_available": editor_enabled,
        "creation_note": if editor_enabled {
            "Создание слоёв с ручной маской AI Redraw (Fast) доступно в редакторе."
        } else {
            "Редактор слоёв отключён (--no-ai-layers). Доступны просмотр, экспорт и откат принятых слоёв."
        },
        "pages": pages,
        "storage": storage,
        "backup": backup,
    })))
}

/// `POST /ai/layers/export` — read-only lossless PNG export of an accepted layer,
/// its mask, pinned clean base, or composed page without calling any model or ONNX.
pub(crate) async fn export_artifact(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    let req: LayersExportRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope_paths(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_dir, out_dir) = (scope.src_dir, scope.out_dir);
    let src_path = src_dir.join(&page_name);
    if !src_path.is_file() || !state.allowed_roots.is_within_allowed_roots(&src_path) {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Исходный файл страницы не найден",
        ));
    }
    let manifest = store::read(&out_dir)
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Ошибка манифеста: {e}")))?;
    let page = &manifest["pages"][&page_name];
    if !page.is_object() {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Страница отсутствует в манифесте",
        ));
    }

    let live_src_sha = file_sha256(&src_path).map_err(|e| {
        ActionError::msg(
            StatusCode::CONFLICT,
            format!("Ошибка чтения исходника: {e}"),
        )
    })?;
    let verif = inspect_page_layers(&out_dir, page, Some(&live_src_sha))
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
    match verif.state.as_str() {
        "empty" => {
            return Err(ActionError::msg(
                StatusCode::NOT_FOUND,
                "На этой странице нет принятых слоёв или закреплённой основы",
            ));
        }
        "stale_source" => {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Исходник страницы изменился — экспорт устаревшего слоя отклонён",
            ));
        }
        "missing_ref" => {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                format!("Потеряны файлы слоёв: {}", verif.missing_refs.join("; ")),
            ));
        }
        "blocked_tail" => {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                format!(
                    "Зависимые слои заблокированы после изменения раннего слоя: {}",
                    verif.blocked_layer_ids.join(", ")
                ),
            ));
        }
        _ => {}
    }

    let (clean_base_opt, layers, _) =
        parse_page_layer_meta(page).map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
    let base = clean_base_opt.ok_or_else(|| {
        ActionError::msg(StatusCode::CONFLICT, "Отсутствует закреплённая основа B")
    })?;
    let base_rgb = load_verified_clean_base(&out_dir, &base, Some(&live_src_sha))
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let target = req.target.trim().to_ascii_lowercase();
    let (png_bytes, width, height, filename, layers_applied) = match target.as_str() {
        "clean_base" => {
            let mut buf = Cursor::new(Vec::new());
            base_rgb
                .write_to(&mut buf, ImageFormat::Png)
                .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let (w, h) = base_rgb.dimensions();
            (
                buf.into_inner(),
                w,
                h,
                format!("{}_clean_base.png", page_name),
                0usize,
            )
        }
        "layer_pixels" | "layer_mask" => {
            let wanted_id = req.layer_id.as_deref().ok_or_else(|| {
                ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Укажите layer_id для экспорта слоя",
                )
            })?;
            let layer = layers.iter().find(|l| l.id == wanted_id).ok_or_else(|| {
                ActionError::msg(StatusCode::NOT_FOUND, "Слой с указанным ID не найден")
            })?;
            let (patch, mask) = load_verified_layer(&out_dir, layer, &base)
                .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
            let mut buf = Cursor::new(Vec::new());
            if target == "layer_pixels" {
                patch.write_to(&mut buf, ImageFormat::Png).map_err(|e| {
                    ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
                })?;
                let (w, h) = patch.dimensions();
                (
                    buf.into_inner(),
                    w,
                    h,
                    format!("{}_{}_px.png", page_name, layer.id),
                    1usize,
                )
            } else {
                mask.write_to(&mut buf, ImageFormat::Png).map_err(|e| {
                    ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
                })?;
                let (w, h) = mask.dimensions();
                (
                    buf.into_inner(),
                    w,
                    h,
                    format!("{}_{}_mask.png", page_name, layer.id),
                    1usize,
                )
            }
        }
        "composed" => {
            let mut loaded = Vec::with_capacity(layers.len());
            for l in &layers {
                if !l.enabled {
                    continue;
                }
                let (patch, mask) = load_verified_layer(&out_dir, l, &base)
                    .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
                loaded.push((l.clone(), patch, mask));
            }
            let composed = compose_layers(&base_rgb, &loaded);
            let mut buf = Cursor::new(Vec::new());
            composed
                .write_to(&mut buf, ImageFormat::Png)
                .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let (w, h) = composed.dimensions();
            (
                buf.into_inner(),
                w,
                h,
                format!("{}_composed_layers.png", page_name),
                loaded.len(),
            )
        }
        _ => {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Поддерживаются target: composed, clean_base, layer_pixels, layer_mask",
            ));
        }
    };

    let sha256 = hex::encode(Sha256::digest(&png_bytes));
    let data_url = format!("data:image/png;base64,{}", BASE64.encode(&png_bytes));

    Ok(Json(json!({
        "status": "ok",
        "page": page_name,
        "revision": store::revision(page),
        "target": target,
        "filename": filename,
        "width": width,
        "height": height,
        "bytes": png_bytes.len(),
        "sha256": sha256,
        "used_pinned_base": true,
        "layers_applied": layers_applied,
        "image_data_url": data_url,
    })))
}

/// `POST /ai/layers/restore` — reverts a page to a historical revision (creating a NEW revision),
/// reproducing cleanly from pinned `.miko/redraw/` artifacts without calling ONNX or any model.
/// Remains available even when `--no-ai-layers` disables the layer editor (MA-10.4).
pub(crate) async fn restore_revision(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    let req: LayersRestoreRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope_paths(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_dir, out_dir, lang) = (scope.src_dir, scope.out_dir, scope.lang);
    let src_p = src_dir.join(&page_name);
    let dest_p = out_dir.join(&page_name);
    if !src_p.is_file() || !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Исходный файл страницы не найден",
        ));
    }

    let expected =
        store::edit_snapshot(&src_p, &dest_p, Some(req.expected_revision)).map_err(|e| {
            let code = if e.starts_with("Конфликт") {
                StatusCode::CONFLICT
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            ActionError::msg(code, e)
        })?;
    let manifest = store::read(&out_dir)
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Ошибка манифеста: {e}")))?;
    let saved = manifest["history"][&page_name]
        .as_array()
        .into_iter()
        .flatten()
        .find(|v| store::revision(v) == req.target_revision)
        .cloned()
        .ok_or_else(|| {
            ActionError::msg(
                StatusCode::NOT_FOUND,
                "Запрошенная ревизия не найдена в истории",
            )
        })?;
    if !store::current(&saved, &src_p) {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Конфликт версий исходника. Восстановление на другой оригинал отменено.",
        ));
    }

    let mut blocks: Vec<TextBlock> =
        serde_json::from_value(saved["blocks"].clone()).map_err(|e| {
            ActionError::msg(
                StatusCode::CONFLICT,
                format!("Повреждены блоки истории: {e}"),
            )
        })?;
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let source_stamp = store::stamp(&src_p);
    let st_clone = state.clone();
    let src_clone = src_p.clone();
    let dest_clone = dest_p.clone();
    let lang_clone = lang.clone();
    let saved_clone = saved.clone();

    let published = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let rgb = image::open(&src_clone)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let restored_meta = json!({
            "clean_base": saved_clone.get("clean_base").cloned().unwrap_or(Value::Null),
            "redraw_layers": saved_clone.get("redraw_layers").cloned().unwrap_or_else(|| json!([])),
            "sfx_exclusions": saved_clone.get("sfx_exclusions").cloned().unwrap_or_else(|| json!([])),
            "sfx_layers": saved_clone.get("sfx_layers").cloned().unwrap_or_else(|| json!([])),
        });
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        let prepared = prepare_page_canvas(
            &st_clone,
            "Слои · откат ревизии",
            Some(&src_clone),
            dest_clone.parent(),
            Some(&restored_meta),
            &rgb,
            &blocks,
            clean_opts,
        )?;

        let uppercase = saved_clone["uppercase"].as_bool().unwrap_or(cfg.uppercase);
        let min_fs = saved_clone["min_font_size"]
            .as_i64()
            .unwrap_or(cfg.min_font_size as i64) as i32;
        let max_fs = saved_clone["max_font_size"]
            .as_i64()
            .unwrap_or(cfg.max_font_size as i64) as i32;
        let scale_pct = saved_clone["font_scale_pct"]
            .as_u64()
            .unwrap_or(cfg.font_scale_pct as u64) as u32;
        let overflow_mode = saved_clone["overflow_mode"]
            .as_str()
            .unwrap_or(&cfg.overflow_mode)
            .to_owned();
        let font = saved_clone["default_font"]
            .as_str()
            .unwrap_or(&cfg.default_font)
            .to_owned();
        let mut style_cfg = cfg.clone();
        style_cfg.default_font = font.clone();
        let default_font_path = style_cfg.resolve_default_font_path(&st_clone.base_dir);
        let typo_sig = json!({
            "font": font,
            "min": min_fs,
            "max": max_fs,
            "scale": scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });

        let restored_sfx_layers = crate::redraw_store::parse_page_sfx_layers(&restored_meta);
        let (rr, _) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &restored_sfx_layers,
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
        let rendered_rgb = rr.rendered;

        let mut page = store::page_data(&blocks);
        page["target_lang"] = json!(lang_clone);
        page["uppercase"] = json!(uppercase);
        page["min_font_size"] = json!(min_fs);
        page["max_font_size"] = json!(max_fs);
        page["font_scale_pct"] = json!(scale_pct);
        page["overflow_mode"] = json!(overflow_mode);
        page["default_font"] = json!(font);
        let restored_sfx: Vec<miko_core::SfxExclusionRect> =
            serde_json::from_value(restored_meta["sfx_exclusions"].clone()).unwrap_or_default();
        page["source_sha256"] = json!(prepared.source_sha256);
        page["composite_hash"] = json!(prepared.composite_hash);
        page["final_render_key"] = json!(crate::redraw_store::compute_final_render_key_with_sfx(
            &prepared.composite_hash,
            &blocks,
            &typo_sig,
            &restored_sfx,
            &restored_sfx_layers,
        ));
        page["clean_base"] = restored_meta["clean_base"].clone();
        page["redraw_layers"] = restored_meta["redraw_layers"].clone();
        page["sfx_exclusions"] = restored_meta["sfx_exclusions"].clone();
        page["sfx_layers"] = restored_meta["sfx_layers"].clone();

        let encoded = store::encode(&dest_clone, &rendered_rgb)?;
        let version = store::publish(&src_clone, &dest_clone, expected, &source_stamp, page, &encoded)?;
        store::mirror(&st_clone, &src_clone, &lang_clone, &source_stamp, &blocks);
        if st_clone.persist_config {
            crate::compat::append_log_to_disk(
                &st_clone.base_dir,
                &format!(
                    "[Redraw] RESTORE page={} rev={}->{} target={} layers={}",
                    page_name,
                    expected,
                    version["revision"].as_u64().unwrap_or(0),
                    req.target_revision,
                    prepared.layers_applied
                ),
            );
        }
        let preview = encode_rgb_to_data_url(&rendered_rgb, "png").ok();
        let _ = file_stamp_ns(&src_clone);
        Ok(json!({
            "status": "ok",
            "page": page_name,
            "restored_from_revision": req.target_revision,
            "previous_revision": expected,
            "revision": version["revision"],
            "version": version,
            "used_pinned_base": prepared.used_pinned_base,
            "layers_applied": prepared.layers_applied,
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

    Ok(Json(published))
}

/// `POST /ai/layers/recover` — recovers a confirmed incomplete output image on disk
/// without invoking any model or ONNX (when clean_base is pinned). Rejects unknown
/// external tampering (`TamperedConflict`) with HTTP 409 (MA-10.3).
pub(crate) async fn recover_output(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    let req: LayersRecoverRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope_paths(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_dir, out_dir) = (scope.src_dir, scope.out_dir);
    let src_p = src_dir.join(&page_name);
    let dest_p = out_dir.join(&page_name);
    if !src_p.is_file() || !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Исходный файл страницы не найден",
        ));
    }

    let manifest = store::read(&out_dir)
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Ошибка манифеста: {e}")))?;
    let page = manifest["pages"][&page_name].clone();
    if !page.is_object() {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Страница отсутствует в манифесте",
        ));
    }
    if store::revision(&page) != req.expected_revision {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Конфликт версий страницы",
        ));
    }
    if !store::current(&page, &src_p) {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Конфликт: оригинал страницы изменился",
        ));
    }

    match store::inspect_output_state(&out_dir, &manifest, &page_name) {
        store::OutputIntegrity::TamperedConflict { stamp_matched, .. } => {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                format!(
                    "Конфликт выходного файла ({page_name}): обнаружена неизвестная подмена байтов{}. Автовосстановление отменено.",
                    if stamp_matched { " при совпадающих размере и времени" } else { "" }
                ),
            ));
        }
        store::OutputIntegrity::Verified | store::OutputIntegrity::LegacyOk => {
            return Ok(Json(json!({
                "status": "ok",
                "recovered": false,
                "page": page_name,
                "revision": store::revision(&page),
            })));
        }
        store::OutputIntegrity::Incomplete { .. } => {}
    }

    let mut blocks: Vec<TextBlock> = serde_json::from_value(page["blocks"].clone())
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Повреждены блоки: {e}")))?;
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let st_clone = state.clone();

    let recovered = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        let prepared = prepare_page_canvas(
            &st_clone,
            "Слои · восстановление вывода",
            Some(&src_p),
            Some(&out_dir),
            Some(&page),
            &rgb,
            &blocks,
            clean_opts,
        )?;
        let rec_sfx_layers = crate::redraw_store::parse_page_sfx_layers(&page);
        let rendered_rgb = {
            let uppercase = page["uppercase"].as_bool().unwrap_or(cfg.uppercase);
            let min_fs = page["min_font_size"]
                .as_i64()
                .unwrap_or(cfg.min_font_size as i64) as i32;
            let max_fs = page["max_font_size"]
                .as_i64()
                .unwrap_or(cfg.max_font_size as i64) as i32;
            let scale_pct = page["font_scale_pct"]
                .as_u64()
                .unwrap_or(cfg.font_scale_pct as u64) as u32;
            let overflow_mode = page["overflow_mode"]
                .as_str()
                .unwrap_or(&cfg.overflow_mode)
                .to_owned();
            let mut style_cfg = cfg.clone();
            if let Some(f) = page["default_font"].as_str() {
                style_cfg.default_font = f.to_owned();
            }
            let (rr, _) = st_clone
                .renderer
                .render_page_with_sfx(
                    &prepared.canvas,
                    &mut blocks,
                    &rec_sfx_layers,
                    &RenderOptions {
                        min_font_size: min_fs,
                        max_font_size: max_fs,
                        font_scale_pct: scale_pct,
                        uppercase,
                        overflow_mode,
                        default_font_path: style_cfg.resolve_default_font_path(&st_clone.base_dir),
                    },
                )
                .map_err(|e| e.to_string())?;
            rr.rendered
        };
        let encoded = store::encode(&dest_p, &rendered_rgb)?;
        let version = store::recover_incomplete_output(
            &out_dir,
            &page_name,
            req.expected_revision,
            &encoded,
        )?;
        Ok(json!({
            "status": "ok",
            "recovered": true,
            "page": page_name,
            "revision": version["revision"],
            "used_pinned_base": prepared.used_pinned_base,
            "layers_applied": prepared.layers_applied,
            "version": version,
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

    Ok(Json(recovered))
}

/// `POST /ai/layers/gc` — safe orphan cleanup in `.miko/redraw/` after double-checking
/// manifest, history, `.bak`, and pending operations/drafts/previews (MA-10.4).
pub(crate) async fn gc(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв отключён (--no-ai-layers). Доступны только просмотр, экспорт и откат.",
        ));
    }
    let req: LayersGcRequest = parse_strict_body(&body)?;
    let scope = resolve_scope_paths(&state, &h, &req.conversation_id)?;
    let out_dir = scope.out_dir;
    let report = gc_redraw_artifacts_with(&out_dir, || state.pending_redraw_artifacts_snapshot())
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
    Ok(Json(json!({
        "status": "ok",
        "gc": report,
        "storage": measure_redraw_storage(&out_dir),
    })))
}
