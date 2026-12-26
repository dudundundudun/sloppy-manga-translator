//! MA-09 Series Memory service: read-only spoiler-safe indexed queries,
//! staleness checks, export projections, local-only R07 translation injection,
//! and preview/execute helpers routed through MA-05's single confirmation pipeline.
use super::actions::{
    own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
};
use crate::{chapter_book::snapshot, folder_job, AppState};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use miko_core::{
    atomic::atomic_write,
    security::reject_unc_path,
    storage::memory::{
        compute_r07_memory_signature, format_memory_prompt_block, validate_evidence_type,
        validate_fact_kind, validate_fact_origin, MemoryFactRecord, MemoryQueryParams,
        MemorySourceInput, UpsertFactInput,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

pub const MEMORY_PROMPT_VERSION: &str = "miko-memory-v1";
pub const BACKUP_FATE_NOTICE: &str =
    "Операции памяти затрагивают только таблицы ai_series/ai_fact и производные индексы в miko_studio.db. Исходные страницы манги, переводы, манифесты, сохранённые экспорты и резервные комплекты .miko/pre-ai-* не удаляются.";

#[derive(Clone, Debug, Default)]
pub(crate) struct ResolvedTranslationMemory {
    pub prompt: String,
    pub signature: String,
    pub ambiguous_terms: Vec<String>,
}

fn canonical_folder_key(p: &Path) -> String {
    let norm = folder_job::unwrap_source_folder(p);
    let canon = fs::canonicalize(&norm).unwrap_or(norm);
    let s = canon.to_string_lossy().to_string();
    #[cfg(windows)]
    let s = s.trim_start_matches(r"\\?\").to_string();
    s
}

fn snapshot_rev_digest(snap: &snapshot::Snapshot) -> String {
    let mut h = Sha256::new();
    for p in &snap.pages {
        h.update(p.name.as_bytes());
        h.update(b":");
        h.update(p.revision.to_le_bytes());
        h.update(b":");
        h.update(p.fingerprint.as_bytes());
        h.update(b"\n");
    }
    hex::encode(h.finalize())[..24].to_owned()
}

/// Resolves verified local-only series memory for translation (MA-09.4).
/// Strictly respects the chapter's `order_index` spoiler boundary and never
/// returns data when memory is disabled or no explicit binding exists.
pub(crate) fn resolve_translation_memory(
    state: &AppState,
    folder_path: &Path,
    target_lang: &str,
    explicit_series_id: Option<&str>,
    name_lock: bool,
) -> Option<ResolvedTranslationMemory> {
    if !state.memory_enabled() {
        return None;
    }
    let key = canonical_folder_key(folder_path);
    let bindings = state
        .db
        .find_chapter_binding_by_folder(&key, target_lang)
        .ok()?;
    let binding = if let Some(sid) = explicit_series_id {
        bindings.into_iter().find(|b| b.series_id == sid)
    } else if bindings.len() == 1 {
        bindings.into_iter().next()
    } else {
        None
    }?;
    if binding.status != "active" {
        return None;
    }
    let query = state
        .db
        .query_memory(&MemoryQueryParams {
            series_id: binding.series_id.clone(),
            target_lang: Some(target_lang.to_owned()),
            max_order_index: Some(binding.order_index),
            include_unconfirmed: false,
            limit: 32,
            ..Default::default()
        })
        .ok()?;
    if query.facts.is_empty() {
        return None;
    }
    let signature = compute_r07_memory_signature(
        &binding.series_id,
        target_lang,
        Some(binding.order_index),
        name_lock,
        MEMORY_PROMPT_VERSION,
        &query.facts,
    );
    let prompt = format_memory_prompt_block(&query.facts);
    let ambiguous_terms: Vec<String> = query
        .facts
        .iter()
        .filter(|f| {
            matches!(
                f.kind.as_str(),
                "address" | "speech" | "name" | "alias" | "term"
            )
        })
        .map(|f| f.subject.clone())
        .collect();
    Some(ResolvedTranslationMemory {
        prompt,
        signature,
        ambiguous_terms,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeriesListRequest {
    conversation_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryQueryRequest {
    conversation_id: String,
    series_id: String,
    #[serde(default)]
    target_lang: Option<String>,
    #[serde(default)]
    max_order_index: Option<i64>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    kinds: Vec<String>,
    #[serde(default)]
    include_unconfirmed: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MemorySeriesIdRequest {
    conversation_id: String,
    series_id: String,
    #[serde(default)]
    format: Option<String>,
}

fn ensure_memory_enabled(state: &AppState) -> ActionResult<()> {
    if !state.memory_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Память произведения отключена (--no-ai-memory). Сохранённые данные не удалены.",
        ));
    }
    Ok(())
}

/// `POST /ai/memory/series_list` — read-only inventory of series, chapter bindings, and SQLite stats.
pub(crate) async fn series_list(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    ensure_memory_enabled(&state)?;
    let req: SeriesListRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;

    let list = state.db.list_series().map_err(|_| {
        ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка чтения БД памяти")
    })?;
    let mut series_out = Vec::with_capacity(list.len());
    for s in list {
        let chapters = state.db.list_series_chapters(&s.id).unwrap_or_default();
        let facts = state.db.list_all_series_facts(&s.id).unwrap_or_default();
        let active_facts = facts.iter().filter(|f| f.status == "active").count();
        let review_facts = facts.iter().filter(|f| f.status == "needs_review").count();
        let stale_facts = facts.iter().filter(|f| f.status == "stale").count();
        series_out.push(json!({
            "id": s.id,
            "title": s.title,
            "notes": s.notes,
            "created_at": s.created_at,
            "updated_at": s.updated_at,
            "chapters": chapters.into_iter().map(|c| json!({
                "id": c.id,
                "order_index": c.order_index,
                "title": c.title,
                "target_lang": c.target_lang,
                "snapshot_version": c.snapshot_version,
                "status": c.status,
                "updated_at": c.updated_at,
            })).collect::<Vec<_>>(),
            "fact_counts": {
                "total": facts.len(),
                "active": active_facts,
                "needs_review": review_facts,
                "stale": stale_facts,
            },
        }));
    }
    let stats = state.db.memory_stats().unwrap_or_default();
    Ok(Json(json!({
        "series": series_out,
        "stats": stats,
        "write_enabled": state.memory_write_enabled(),
        "backup_notice": BACKUP_FATE_NOTICE,
    })))
}

/// `POST /ai/memory/query` — spoiler-safe indexed SQLite memory query (MA-09.3).
pub(crate) async fn query(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    ensure_memory_enabled(&state)?;
    let req: MemoryQueryRequest = parse_strict_body(&body)?;
    let scope_opt = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        Ok(resolve_authorized_chapter(s))
    })?;

    let series = state
        .db
        .get_series(&req.series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка чтения БД памяти"))?
        .ok_or_else(|| ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"))?;

    for k in &req.kinds {
        if !validate_fact_kind(k) {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Недопустимый тип факта памяти",
            ));
        }
    }

    // If caller didn't pass max_order_index, infer strict spoiler boundary from
    // the currently authorized chapter if it is bound to this series.
    let mut effective_max_order = req.max_order_index;
    if effective_max_order.is_none() {
        if let Some(ref sc) = scope_opt {
            let key = canonical_folder_key(Path::new(&sc.folder));
            if let Ok(bindings) = state.db.find_chapter_binding_by_folder(&key, &sc.lang) {
                if let Some(b) = bindings.into_iter().find(|b| b.series_id == req.series_id) {
                    effective_max_order = Some(b.order_index);
                }
            }
        }
    }

    let cfg_name_lock = state.config.read().map(|c| c.name_lock).unwrap_or(true);
    let target_lang = req.target_lang.clone();
    let res = state
        .db
        .query_memory(&MemoryQueryParams {
            series_id: req.series_id.clone(),
            target_lang: target_lang.clone(),
            max_order_index: effective_max_order,
            query: req.query.clone(),
            kinds: req.kinds.clone(),
            include_unconfirmed: req.include_unconfirmed.unwrap_or(false),
            limit: req.limit.unwrap_or(32).clamp(1, 64),
        })
        .map_err(|_| {
            ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка поиска в БД памяти")
        })?;

    let lang_for_sig = target_lang.as_deref().unwrap_or("ru");
    let r07_sig = compute_r07_memory_signature(
        &series.id,
        lang_for_sig,
        res.max_order_index,
        cfg_name_lock,
        MEMORY_PROMPT_VERSION,
        &res.facts,
    );
    let prompt_preview = format_memory_prompt_block(&res.facts);
    let stats = state.db.memory_stats().unwrap_or_default();

    Ok(Json(json!({
        "series_id": series.id,
        "series_title": series.title,
        "max_order_index": res.max_order_index,
        "facts": res.facts,
        "conflicts": res.conflicts,
        "r07_signature": r07_sig,
        "prompt_preview": prompt_preview,
        "query_ms": res.query_ms,
        "total_active_in_series": res.total_active_in_series,
        "empty_reason": res.empty_reason,
        "stats": stats,
    })))
}

/// `POST /ai/memory/check` — read-only staleness & folder-move verification for a series.
pub(crate) async fn check(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    ensure_memory_enabled(&state)?;
    let req: MemorySeriesIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;

    let series = state
        .db
        .get_series(&req.series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка чтения БД памяти"))?
        .ok_or_else(|| ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"))?;
    let chapters = state
        .db
        .list_series_chapters(&series.id)
        .unwrap_or_default();

    let mut chapter_checks = Vec::new();
    let mut stale_count = 0usize;
    for ch in chapters {
        if ch.status == "detached" {
            chapter_checks.push(json!({
                "binding_id": ch.id,
                "order_index": ch.order_index,
                "title": ch.title,
                "status": "detached",
                "needs_rebind": false,
                "stale": true,
            }));
            continue;
        }
        let p = Path::new(&ch.folder_path);
        if !p.is_dir() {
            stale_count += 1;
            chapter_checks.push(json!({
                "binding_id": ch.id,
                "order_index": ch.order_index,
                "title": ch.title,
                "status": "missing_folder",
                "needs_rebind": true,
                "stale": true,
                "reason": "Папка главы перемещена или недоступна — требуется ручная перепривязка",
            }));
            continue;
        }
        match snapshot::read(&state, &ch.folder_path, &ch.target_lang) {
            Ok(live) => {
                let rev_d = snapshot_rev_digest(&live);
                let changed = (!ch.snapshot_version.is_empty()
                    && live.version != ch.snapshot_version)
                    || (!ch.source_rev_digest.is_empty() && rev_d != ch.source_rev_digest);
                if changed {
                    stale_count += 1;
                }
                chapter_checks.push(json!({
                    "binding_id": ch.id,
                    "order_index": ch.order_index,
                    "title": ch.title,
                    "status": if changed { "stale" } else { "current" },
                    "needs_rebind": false,
                    "stale": changed,
                    "stored_snapshot_version": ch.snapshot_version,
                    "live_snapshot_version": live.version,
                }));
            }
            Err(_) => {
                stale_count += 1;
                chapter_checks.push(json!({
                    "binding_id": ch.id,
                    "order_index": ch.order_index,
                    "title": ch.title,
                    "status": "unreadable",
                    "needs_rebind": true,
                    "stale": true,
                }));
            }
        }
    }

    Ok(Json(json!({
        "series_id": series.id,
        "series_title": series.title,
        "stale_chapters_count": stale_count,
        "chapters": chapter_checks,
        "write_enabled": state.memory_write_enabled(),
    })))
}

/// `POST /ai/memory/export` — read-only export projection (JSON or Markdown) without writing files.
pub(crate) async fn export_preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    ensure_memory_enabled(&state)?;
    let req: MemorySeriesIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;

    let fmt = req.format.as_deref().unwrap_or("json");
    if !matches!(fmt, "json" | "markdown") {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Поддерживаются форматы экспорта json или markdown",
        ));
    }
    let (content, facts_count) = build_export_payload(&state, &req.series_id, fmt)?;
    Ok(Json(json!({
        "series_id": req.series_id,
        "format": fmt,
        "facts_count": facts_count,
        "bytes": content.len(),
        "content": content,
        "backup_notice": BACKUP_FATE_NOTICE,
    })))
}

pub(super) fn build_export_payload(
    state: &AppState,
    series_id: &str,
    format: &str,
) -> ActionResult<(String, usize)> {
    let series = state
        .db
        .get_series(series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка чтения БД памяти"))?
        .ok_or_else(|| ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"))?;
    let chapters = state.db.list_series_chapters(series_id).unwrap_or_default();
    let facts = state
        .db
        .list_all_series_facts(series_id)
        .unwrap_or_default();
    let count = facts.len();
    if format == "markdown" {
        let mut md = format!("# Память серии: {}\n\n", series.title);
        if !series.notes.is_empty() {
            md.push_str(&format!("{}\n\n", series.notes));
        }
        md.push_str("## Главы\n");
        for c in &chapters {
            md.push_str(&format!(
                "- #{}: {} ({}, статус: {})\n",
                c.order_index, c.title, c.target_lang, c.status
            ));
        }
        md.push_str("\n## Факты\n");
        for f in &facts {
            let src = f
                .sources
                .first()
                .map(|s| {
                    format!(
                        "гл.{} {} rev {}",
                        s.chapter_order, s.page_name, s.page_revision
                    )
                })
                .unwrap_or_else(|| "ручная заметка".into());
            md.push_str(&format!(
                "- [{} | {} | {}] **{}** → {} ({})\n",
                f.kind, f.origin, f.status, f.subject, f.value, src
            ));
        }
        Ok((md, count))
    } else {
        let doc = json!({
            "schema": "miko-series-memory-export-v1",
            "series": {
                "id": series.id,
                "title": series.title,
                "notes": series.notes,
            },
            "chapters": chapters.iter().map(|c| json!({
                "id": c.id,
                "order_index": c.order_index,
                "title": c.title,
                "target_lang": c.target_lang,
                "snapshot_version": c.snapshot_version,
                "status": c.status,
            })).collect::<Vec<_>>(),
            "facts": facts,
            "backup_notice": BACKUP_FATE_NOTICE,
        });
        let s = serde_json::to_string_pretty(&doc).map_err(|_| {
            ActionError::with(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Не удалось сериализовать экспорт",
            )
        })?;
        Ok((s, count))
    }
}

// ---------- MA-05 confirmed execution helpers (MA-09.5) ----------

fn ensure_memory_write_allowed(state: &AppState) -> ActionResult<()> {
    ensure_memory_enabled(state)?;
    if !state.memory_write_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Запись памяти отключена после сбоя целостности. Страницы глав не затронуты — восстановите БД на отдельной копии.",
        ));
    }
    Ok(())
}

pub(super) fn exec_create_series(
    state: &AppState,
    title: &str,
    notes: &str,
) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    let rec = state
        .db
        .create_series(title, notes)
        .map_err(|_| ActionError::with(StatusCode::BAD_REQUEST, "Не удалось создать серию"))?;
    Ok(json!({ "status": "ok", "series": rec }))
}

pub(super) fn exec_bind_chapter(
    state: &AppState,
    series_id: &str,
    binding_id: Option<&str>,
    order_index: i64,
    title: Option<&str>,
    folder_path: &str,
    target_lang: &str,
) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    if reject_unc_path(Some(folder_path), "folder_path").is_err() {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимый путь папки главы",
        ));
    }
    let norm = folder_job::unwrap_source_folder(Path::new(folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&norm) || !norm.is_dir() {
        return Err(ActionError::with(
            StatusCode::FORBIDDEN,
            "Папка главы вне разрешённых директорий или отсутствует",
        ));
    }
    if state
        .db
        .get_series(series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка БД памяти"))?
        .is_none()
    {
        return Err(ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"));
    }
    let live =
        snapshot::read(state, &norm.to_string_lossy(), target_lang).map_err(ActionError::status)?;
    let rev_digest = snapshot_rev_digest(&live);
    let canonical = canonical_folder_key(&norm);
    let effective_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&live.chapter);
    let rec = state
        .db
        .bind_or_update_chapter(
            binding_id,
            series_id,
            order_index,
            effective_title,
            &canonical,
            target_lang,
            &live.version,
            &rev_digest,
        )
        .map_err(|_| {
            ActionError::with(
                StatusCode::CONFLICT,
                "Не удалось привязать или перепривязать главу (проверьте уникальность и ID)",
            )
        })?;
    Ok(json!({
        "status": "ok",
        "binding": {
            "id": rec.id,
            "series_id": rec.series_id,
            "order_index": rec.order_index,
            "title": rec.title,
            "target_lang": rec.target_lang,
            "snapshot_version": rec.snapshot_version,
            "status": rec.status,
        }
    }))
}

pub(super) fn exec_unbind_chapter(
    state: &AppState,
    series_id: &str,
    binding_id: &str,
) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    let (stale_extracted, manual_review) =
        state
            .db
            .unbind_chapter(series_id, binding_id)
            .map_err(|_| {
                ActionError::with(StatusCode::NOT_FOUND, "Привязка главы в серии не найдена")
            })?;
    Ok(json!({
        "status": "ok",
        "series_id": series_id,
        "binding_id": binding_id,
        "stale_extracted_facts": stale_extracted,
        "manual_facts_for_review": manual_review,
        "backup_notice": BACKUP_FATE_NOTICE,
    }))
}

pub(super) fn exec_upsert_fact(state: &AppState, input: &UpsertFactInput) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    if !validate_fact_kind(&input.kind) {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимый тип факта памяти",
        ));
    }
    if !validate_fact_origin(&input.origin) {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимый источник факта (новеллизация и догадки запрещены)",
        ));
    }
    for s in &input.sources {
        if !validate_evidence_type(&s.evidence_type) {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Недопустимый тип свидетельства R07",
            ));
        }
    }
    if state
        .db
        .get_series(&input.series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка БД памяти"))?
        .is_none()
    {
        return Err(ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"));
    }
    let rec = state.db.upsert_memory_fact(input).map_err(|_| {
        ActionError::with(
            StatusCode::BAD_REQUEST,
            "Не удалось сохранить факт памяти (проверьте поля и привязку главы)",
        )
    })?;
    Ok(json!({ "status": "ok", "fact": rec }))
}

/// Rebuilds / re-verifies extracted facts for a series against current snapshots (MA-09.5).
/// - Drifted chapters mark extracted facts stale and manual notes `needs_review`.
/// - Current active chapters refresh `snapshot_version` & extract confirmed glossary/name facts.
pub(super) fn exec_rebuild_memory(state: &AppState, series_id: &str) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    if state
        .db
        .get_series(series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка БД памяти"))?
        .is_none()
    {
        return Err(ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"));
    }
    let chapters = state.db.list_series_chapters(series_id).unwrap_or_default();
    let mut refreshed_chapters = 0usize;
    let mut stale_chapters = 0usize;
    let mut extracted_facts = 0usize;
    let mut manual_needs_review = 0usize;

    for ch in chapters {
        if ch.status == "detached" {
            continue;
        }
        let p = Path::new(&ch.folder_path);
        let live = match p
            .is_dir()
            .then(|| snapshot::read(state, &ch.folder_path, &ch.target_lang))
        {
            Some(Ok(snap)) => snap,
            _ => {
                stale_chapters += 1;
                if let Ok((_, man_rev)) = state.db.mark_chapter_stale(series_id, &ch.id) {
                    manual_needs_review += man_rev;
                }
                continue;
            }
        };
        let rev_d = snapshot_rev_digest(&live);
        let changed = (!ch.snapshot_version.is_empty() && live.version != ch.snapshot_version)
            || (!ch.source_rev_digest.is_empty() && rev_d != ch.source_rev_digest);
        if changed {
            if let Ok((_, man_rev)) = state.db.mark_chapter_stale(series_id, &ch.id) {
                manual_needs_review += man_rev;
            }
        }
        let _ = state.db.bind_or_update_chapter(
            Some(&ch.id),
            series_id,
            ch.order_index,
            &ch.title,
            &ch.folder_path,
            &ch.target_lang,
            &live.version,
            &rev_d,
        );
        refreshed_chapters += 1;

        // Extract deterministic verified name-lock facts from the chapter's manifest (never novelization).
        let out_dir = folder_job::output_dir_for_folder(p, &ch.target_lang);
        let manifest = folder_job::load_manifest(&out_dir);
        let locks: Vec<miko_core::GlossaryEntry> =
            serde_json::from_value(manifest["name_lock"].clone()).unwrap_or_default();
        for g in locks.into_iter().take(24) {
            if g.src.trim().is_empty() || g.dst.trim().is_empty() {
                continue;
            }
            // Find first supporting page/line in live snapshot for R07 evidence.
            let mut evidence: Vec<MemorySourceInput> = Vec::new();
            'outer: for pg in &live.pages {
                for line in &pg.lines {
                    if line.original.contains(g.src.trim()) {
                        evidence.push(MemorySourceInput {
                            chapter_binding_id: ch.id.clone(),
                            chapter_order: ch.order_index,
                            page_name: pg.name.clone(),
                            page_index: pg.page as i64,
                            page_revision: pg.revision as i64,
                            source_fingerprint: pg.fingerprint.clone(),
                            block_id: Some(line.id),
                            quote: if !line.translation.is_empty() {
                                line.translation.clone()
                            } else {
                                line.original.clone()
                            },
                            evidence_type: if !line.translation.is_empty() {
                                "translation".into()
                            } else {
                                "ocr".into()
                            },
                            snapshot_version: live.version.clone(),
                        });
                        break 'outer;
                    }
                }
            }
            if evidence.is_empty() {
                continue;
            }
            let input = UpsertFactInput {
                id: None,
                series_id: series_id.to_owned(),
                chapter_binding_id: Some(ch.id.clone()),
                kind: "name".into(),
                entity_key: format!("name:{}", g.src.trim()),
                subject: g.src.trim().to_owned(),
                value: g.dst.trim().to_owned(),
                target_lang: ch.target_lang.clone(),
                origin: "extracted".into(),
                confirmed: false,
                confidence: 0.85,
                manual_note: g.note.clone(),
                sources: evidence,
            };
            if state.db.upsert_memory_fact(&input).is_ok() {
                extracted_facts += 1;
            }
        }
    }

    Ok(json!({
        "status": "ok",
        "series_id": series_id,
        "refreshed_chapters": refreshed_chapters,
        "stale_chapters": stale_chapters,
        "extracted_facts": extracted_facts,
        "manual_facts_for_review": manual_needs_review,
        "backup_notice": BACKUP_FATE_NOTICE,
    }))
}

pub(super) fn exec_export_file(
    state: &AppState,
    series_id: &str,
    format: &str,
) -> ActionResult<Value> {
    ensure_memory_enabled(state)?;
    let (content, facts_count) = build_export_payload(state, series_id, format)?;
    let ext = if format == "markdown" { "md" } else { "json" };
    let export_dir: PathBuf = state.base_dir.join(".miko").join("memory_exports");
    fs::create_dir_all(&export_dir).map_err(|_| {
        ActionError::with(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось создать каталог экспорта памяти",
        )
    })?;
    let nonce = super::chat::id().map_err(ActionError::status)?;
    let filename = format!(
        "series-{}-{}.{ext}",
        &series_id[..8.min(series_id.len())],
        &nonce[..8]
    );
    let target = export_dir.join(&filename);
    if target.exists() {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Файл экспорта с таким именем уже существует",
        ));
    }
    atomic_write(&target, content.as_bytes()).map_err(|_| {
        ActionError::with(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось атомарно сохранить экспорт памяти",
        )
    })?;
    Ok(json!({
        "status": "ok",
        "series_id": series_id,
        "format": format,
        "filename": filename,
        "facts_count": facts_count,
        "bytes": content.len(),
        "backup_notice": BACKUP_FATE_NOTICE,
    }))
}

pub(super) fn exec_clear_memory(
    state: &AppState,
    series_id: &str,
    delete_series: bool,
) -> ActionResult<Value> {
    ensure_memory_write_allowed(state)?;
    if state
        .db
        .get_series(series_id)
        .map_err(|_| ActionError::with(StatusCode::SERVICE_UNAVAILABLE, "Ошибка БД памяти"))?
        .is_none()
    {
        return Err(ActionError::with(StatusCode::NOT_FOUND, "Серия не найдена"));
    }
    let (deleted_facts, deleted_sources) = state
        .db
        .clear_series_memory(series_id, delete_series)
        .map_err(|_| {
        ActionError::with(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось очистить память серии",
        )
    })?;
    Ok(json!({
        "status": "ok",
        "series_id": series_id,
        "delete_series": delete_series,
        "deleted_facts": deleted_facts,
        "deleted_sources": deleted_sources,
        "pages_untouched": true,
        "backup_notice": BACKUP_FATE_NOTICE,
    }))
}

/// Exposes fact records helper for tests or internal consumers.
#[allow(dead_code)]
pub(crate) fn _keep_fact_record_import(_: &[MemoryFactRecord]) {}
