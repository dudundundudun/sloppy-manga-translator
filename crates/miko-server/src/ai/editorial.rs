//! MA-06 pure non-writing editorial drafting and preview endpoints
//! (`/ai/editorial/draft`, `/ai/editorial/preview_replace`, `/ai/editorial/preview_glossary`)
//! plus shared glossary diff/apply services used by MA-05 unified confirmations.
use super::{
    actions::{
        own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
        GlossaryChangeItem, GlossaryChangeOp,
    },
    selection,
};
use crate::{
    chapter_book::{self, ScopedBlockEdit},
    folder_job::unwrap_source_folder,
    page_store as store, translation, AppState,
};
use axum::{body::Bytes, extract::State, http::HeaderMap, http::StatusCode, Json};
use miko_core::{GlossaryEntry, TextBlock};
use miko_translator::{detect_ambiguous_names, EditorialDraftMode};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::Arc,
};

const MAX_INSTRUCTION_BYTES: usize = 512;
const MAX_EXCLUDE_KEYS: usize = 512;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum DraftRequestMode {
    ThreeVariants,
    Shorten,
    RoughTone,
    NaturalTone,
    KeepAddress,
    Proofread,
}

impl DraftRequestMode {
    fn code(self) -> &'static str {
        match self {
            Self::ThreeVariants => "three_variants",
            Self::Shorten => "shorten",
            Self::RoughTone => "rough_tone",
            Self::NaturalTone => "natural_tone",
            Self::KeepAddress => "keep_address",
            Self::Proofread => "proofread",
        }
    }

    fn to_variant_mode(self) -> Option<EditorialDraftMode> {
        match self {
            Self::ThreeVariants => Some(EditorialDraftMode::ThreeVariants),
            Self::Shorten => Some(EditorialDraftMode::Shorten),
            Self::RoughTone => Some(EditorialDraftMode::RoughTone),
            Self::NaturalTone => Some(EditorialDraftMode::NaturalTone),
            Self::KeepAddress => Some(EditorialDraftMode::KeepAddress),
            Self::Proofread => None,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DraftRequest {
    conversation_id: String,
    mode: DraftRequestMode,
    page: String,
    #[serde(default)]
    block_id: Option<i64>,
    #[serde(default)]
    instruction: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewReplaceRequest {
    conversation_id: String,
    find_text: String,
    #[serde(default)]
    replace_text: String,
    #[serde(default)]
    match_case: bool,
    #[serde(default = "default_search_in")]
    search_in: String,
    #[serde(default)]
    exclude_keys: Vec<String>,
}

fn default_search_in() -> String {
    "translated".to_string()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewGlossaryRequest {
    conversation_id: String,
    scope: String,
    changes: Vec<GlossaryChangeItem>,
}

fn safe_page(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.contains(['/', '\\', ':', '\0'])
        && name != "."
        && name != ".."
        && !name.starts_with('.')
}

/// Чистый расчёт редакторских вариантов или вычитки страницы строго через локальный GGUF.
/// Ничего не записывает на диск и освобождает устройство сразу после получения черновиков.
pub(crate) async fn draft(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.editorial_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редакторские предложения отключены",
        ));
    }
    let data: DraftRequest = parse_strict_body(&body)?;
    if !safe_page(&data.page) {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимое имя файла страницы",
        ));
    }
    if let Some(ref instr) = data.instruction {
        if instr.len() > MAX_INSTRUCTION_BYTES {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Инструкция редактора слишком длинная",
            ));
        }
    }

    let (scope, profile) = own_tab_session(&state, &headers, &data.conversation_id, true, |s| {
        let sc = resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала откройте область главы в чтении или Истории",
            )
        })?;
        let prof = selection(&state).map_err(|_| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Для редакторских предложений выберите локальную GGUF-модель",
            )
        })?;
        Ok((sc, prof))
    })?;

    if !scope.pages.is_empty() && !scope.pages.iter().any(|p| p == &data.page) {
        return Err(ActionError::with(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы открытой области",
        ));
    }

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let (src_dir, out_dir) = chapter_book::paths(&state, &scope.folder, &scope.lang)
        .map_err(|(code, _)| ActionError::with(code, "Глава недоступна для чтения"))?;
    let page_path = src_dir.join(&data.page);
    if !page_path.is_file() || !state.allowed_roots.is_within_allowed_roots(&page_path) {
        return Err(ActionError::with(
            StatusCode::NOT_FOUND,
            "Исходный файл страницы не найден",
        ));
    }
    let manifest = store::read(&out_dir)
        .map_err(|_| ActionError::with(StatusCode::CONFLICT, "Манифест главы недоступен"))?;
    let page_meta = manifest
        .get("pages")
        .and_then(|p| p.get(&data.page))
        .ok_or_else(|| {
            ActionError::with(
                StatusCode::NOT_FOUND,
                "Сохранённые блоки страницы отсутствуют",
            )
        })?;
    if !store::current(page_meta, &page_path) {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Исходный файл страницы изменился. Перечитайте область",
        ));
    }
    let expected_revision = store::revision(page_meta);
    let blocks: Vec<TextBlock> = serde_json::from_value(page_meta["blocks"].clone())
        .map_err(|_| ActionError::with(StatusCode::INTERNAL_SERVER_ERROR, "Повреждены блоки"))?;

    let glossary_digest = translation::glossary_digest(&state, &cfg, Some(&src_dir));
    let req = translation::local_editorial_request(
        &state,
        &cfg,
        &src_dir,
        &data.page,
        &scope.lang,
        &profile.model,
        &scope.pages,
    );
    let ambiguous_names = detect_ambiguous_names(&req.glossary, &blocks);
    let model_id = format!("llamacpp::{}", profile.model);

    if data.mode == DraftRequestMode::Proofread {
        let editable: Vec<bool> = blocks
            .iter()
            .map(|b| {
                !b.is_deleted
                    && !b.original_text.trim().is_empty()
                    && !b.translated_text.trim().is_empty()
                    && data.block_id.is_none_or(|bid| b.id == bid)
            })
            .collect();
        if !editable.iter().any(|v| *v) {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Нет переведённых реплик для вычитки",
            ));
        }
        let diffs = state
            .translator
            .draft_proofread_page(&req, &blocks, &editable)
            .await
            .map_err(|_| {
                ActionError::with(
                    StatusCode::BAD_GATEWAY,
                    "Локальная модель не вернула предложения вычитки",
                )
            })?;
        let edits: Vec<ScopedBlockEdit> = diffs
            .iter()
            .map(|(bid, before, after)| ScopedBlockEdit {
                page: data.page.clone(),
                block_id: *bid,
                expected_revision,
                before_text: before.clone(),
                after_text: after.clone(),
                is_original: false,
            })
            .collect();
        let preview_id = if edits.is_empty() {
            String::new()
        } else {
            chapter_book::compute_edits_preview_id(&state, &scope.folder, &scope.lang, &edits)
                .map_err(|(code, _)| {
                    ActionError::with(code, "Страница изменилась во время вычитки")
                })?
                .0
        };
        let suggestions: Vec<Value> = edits
            .iter()
            .map(|e| {
                json!({
                    "key": format!("{}#{}", e.page, e.block_id),
                    "page": e.page,
                    "block_id": e.block_id,
                    "expected_revision": e.expected_revision,
                    "before_text": e.before_text,
                    "after_text": e.after_text,
                })
            })
            .collect();
        return Ok(Json(json!({
            "status": "ok",
            "mode": data.mode.code(),
            "policy": "local_only",
            "model": model_id,
            "page": data.page,
            "expected_revision": expected_revision,
            "suggestions_count": suggestions.len(),
            "suggestions": suggestions,
            "edits": edits,
            "preview_id": preview_id,
            "glossary_digest": glossary_digest,
            "ambiguous_names": ambiguous_names,
        })));
    }

    let Some(block_id) = data.block_id else {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Укажите block_id реплики для подбора вариантов",
        ));
    };
    let Some(target) = blocks.iter().find(|b| b.id == block_id && !b.is_deleted) else {
        return Err(ActionError::with(
            StatusCode::NOT_FOUND,
            "Реплика не найдена на странице",
        ));
    };
    if target.original_text.trim().is_empty() && target.translated_text.trim().is_empty() {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "У выбранной реплики нет текста для редактирования",
        ));
    }

    let variant_mode = data
        .mode
        .to_variant_mode()
        .expect("non-proofread maps to variant mode");
    let variants = state
        .translator
        .draft_editorial_variants(
            &req,
            variant_mode,
            &target.original_text,
            &target.translated_text,
            data.instruction.as_deref(),
        )
        .await
        .map_err(|_| {
            ActionError::with(
                StatusCode::BAD_GATEWAY,
                "Локальная модель не вернула редакторские варианты",
            )
        })?;

    Ok(Json(json!({
        "status": "ok",
        "mode": data.mode.code(),
        "mode_label": variant_mode.label(),
        "policy": "local_only",
        "model": model_id,
        "page": data.page,
        "block_id": block_id,
        "expected_revision": expected_revision,
        "original_text": target.original_text,
        "current_translation": target.translated_text,
        "variants": variants,
        "glossary_digest": glossary_digest,
        "ambiguous_names": ambiguous_names,
    })))
}

/// Чистый `dry_run` предпросмотр массовой замены по открытой области с исключениями (MA-06.3).
pub(crate) async fn preview_replace(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.editorial_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редакторские предложения отключены",
        ));
    }
    let data: PreviewReplaceRequest = parse_strict_body(&body)?;
    if data.find_text.trim().is_empty()
        || data.find_text.len() > 256
        || data.replace_text.len() > 512
    {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Некорректные параметры поиска или замены",
        ));
    }
    if data.exclude_keys.len() > MAX_EXCLUDE_KEYS {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Слишком много исключений в запросе",
        ));
    }
    let scope = own_tab_session(&state, &headers, &data.conversation_id, false, |s| {
        resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала откройте область главы в чтении или Истории",
            )
        })
    })?;
    let exclude_set: HashSet<String> = data.exclude_keys.into_iter().collect();
    let preview = chapter_book::preview_replace_scoped(
        &state,
        &scope.folder,
        &scope.lang,
        &scope.pages,
        &data.find_text,
        &data.replace_text,
        data.match_case,
        &data.search_in,
        &exclude_set,
    )
    .map_err(|(code, _)| ActionError::with(code, "Не удалось построить предпросмотр замены"))?;
    Ok(Json(preview))
}

/// Чистый предпросмотр изменений глоссария с обратным планом отката (`rollback_changes`).
pub(crate) async fn preview_glossary(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.editorial_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редакторские предложения отключены",
        ));
    }
    let data: PreviewGlossaryRequest = parse_strict_body(&body)?;
    let scope_opt = own_tab_session(&state, &headers, &data.conversation_id, false, |s| {
        Ok(resolve_authorized_chapter(s))
    })?;
    let folder_opt = scope_opt.as_ref().map(|s| Path::new(s.folder.as_str()));
    let diff = compute_glossary_diff(&state, folder_opt, &data.scope, &data.changes)?;
    Ok(Json(diff.preview))
}

pub(super) struct GlossaryDiffPlan {
    pub db_scope: String,
    pub next_entries: Vec<GlossaryEntry>,
    pub current_digest: String,
    pub rollback_changes: Vec<GlossaryChangeItem>,
    pub preview: Value,
}

pub(super) fn compute_glossary_diff(
    state: &AppState,
    folder: Option<&Path>,
    scope_kind: &str,
    changes: &[GlossaryChangeItem],
) -> ActionResult<GlossaryDiffPlan> {
    if changes.is_empty() || changes.len() > 64 {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Укажите от 1 до 64 изменений глоссария",
        ));
    }
    let normalized_scope = scope_kind.trim().to_ascii_lowercase();
    let db_scope = match normalized_scope.as_str() {
        "global" => "global".to_string(),
        "folder" => {
            let dir = folder.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Для словаря главы сначала откройте область главы",
                )
            })?;
            let src = unwrap_source_folder(dir);
            if !state.allowed_roots.is_within_allowed_roots(&src) {
                return Err(ActionError::with(
                    StatusCode::FORBIDDEN,
                    "Папка главы вне разрешённых корней",
                ));
            }
            format!(
                "folder:{}",
                src.to_string_lossy().trim().to_ascii_lowercase()
            )
        }
        _ => {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Допустимы только области словаря global или folder",
            ));
        }
    };

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let current_digest = translation::glossary_digest(state, &cfg, folder);
    let current_entries = state
        .db
        .load_glossary(&db_scope)
        .map_err(|_| ActionError::status(StatusCode::SERVICE_UNAVAILABLE))?;

    let mut map: BTreeMap<String, GlossaryEntry> = BTreeMap::new();
    for e in &current_entries {
        map.insert(e.src.clone(), e.clone());
    }

    let mut diff_rows = Vec::new();
    let mut rollback_changes = Vec::new();
    let mut seen_src = HashSet::new();

    for ch in changes {
        let src = ch.src.trim();
        if src.is_empty() || src.len() > 256 || !seen_src.insert(src.to_string()) {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Некорректный или дублирующийся термин глоссария",
            ));
        }
        let prev = map.get(src).cloned();
        match ch.op {
            GlossaryChangeOp::Upsert => {
                let dst = ch.dst.trim();
                if dst.is_empty() || dst.len() > 256 || ch.note.len() > 512 {
                    return Err(ActionError::with(
                        StatusCode::BAD_REQUEST,
                        "Пустой перевод или слишком длинное примечание глоссария",
                    ));
                }
                let next_entry = GlossaryEntry {
                    src: src.to_string(),
                    dst: dst.to_string(),
                    note: ch.note.trim().to_string(),
                };
                if let Some(ref old) = prev {
                    rollback_changes.push(GlossaryChangeItem {
                        op: GlossaryChangeOp::Upsert,
                        src: old.src.clone(),
                        dst: old.dst.clone(),
                        note: old.note.clone(),
                    });
                } else {
                    rollback_changes.push(GlossaryChangeItem {
                        op: GlossaryChangeOp::Delete,
                        src: src.to_string(),
                        dst: String::new(),
                        note: String::new(),
                    });
                }
                diff_rows.push(json!({
                    "op": if prev.is_some() { "update" } else { "add" },
                    "src": src,
                    "before": prev.as_ref().map(|p| json!({"dst": p.dst, "note": p.note})),
                    "after": {"dst": next_entry.dst, "note": next_entry.note},
                }));
                map.insert(src.to_string(), next_entry);
            }
            GlossaryChangeOp::Delete => {
                if let Some(old) = map.remove(src) {
                    rollback_changes.push(GlossaryChangeItem {
                        op: GlossaryChangeOp::Upsert,
                        src: old.src.clone(),
                        dst: old.dst.clone(),
                        note: old.note.clone(),
                    });
                    diff_rows.push(json!({
                        "op": "delete",
                        "src": src,
                        "before": {"dst": old.dst, "note": old.note},
                        "after": Value::Null,
                    }));
                } else {
                    diff_rows.push(json!({
                        "op": "noop_missing",
                        "src": src,
                        "before": Value::Null,
                        "after": Value::Null,
                    }));
                }
            }
        }
    }

    let next_entries: Vec<GlossaryEntry> = map.into_values().collect();
    // Combine with the other layer to detect homonym/conflicting names across the effective glossary.
    let mut combined_for_check = translation::glossary(state, &cfg, folder, &[]);
    combined_for_check.extend(next_entries.iter().cloned());
    let ambiguous_names = detect_ambiguous_names(&combined_for_check, &[]);

    let preview = json!({
        "action": "glossary_change",
        "category": "mutate",
        "scope": normalized_scope,
        "changes_count": diff_rows.len(),
        "diff": diff_rows,
        "glossary_digest": current_digest,
        "ambiguous_names": ambiguous_names,
        "rollback_changes": rollback_changes,
    });

    Ok(GlossaryDiffPlan {
        db_scope,
        next_entries,
        current_digest,
        rollback_changes,
        preview,
    })
}

pub(super) fn apply_glossary_changes(
    state: &AppState,
    folder: Option<&Path>,
    scope_kind: &str,
    changes: &[GlossaryChangeItem],
    expected_glossary_digest: &str,
) -> ActionResult<Value> {
    let plan = compute_glossary_diff(state, folder, scope_kind, changes)?;
    if plan.current_digest != expected_glossary_digest {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Словарь изменился после предпросмотра. Пересчитайте предпросмотр",
        ));
    }
    state
        .db
        .replace_glossary(&plan.db_scope, &plan.next_entries)
        .map_err(|_| {
            ActionError::with(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Не удалось сохранить изменения глоссария",
            )
        })?;
    if plan.db_scope == "global" {
        if let Ok(mut cfg_guard) = state.config.write() {
            cfg_guard.glossary = plan.next_entries.clone();
        }
    }
    let cfg_after = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let new_digest = translation::glossary_digest(state, &cfg_after, folder);
    Ok(json!({
        "status": "ok",
        "scope": scope_kind.trim().to_ascii_lowercase(),
        "applied_count": changes.len(),
        "previous_glossary_digest": plan.current_digest,
        "glossary_digest": new_digest,
        "total_entries": plan.next_entries.len(),
        "rollback_changes": plan.rollback_changes,
    }))
}
