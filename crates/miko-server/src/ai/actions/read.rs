//! Read-only MA-05.2 operations over shared internal studio services.
//! Never writes files, never launches models, and never returns out-of-scope paths.
use super::registry::*;
use crate::{
    chapter_book::{self, snapshot},
    compat, folder_job, AppState,
};
use axum::http::StatusCode;
use serde_json::{json, Value};
use std::fs;

const MAX_REPORT_PREVIEW_BYTES: usize = 8192;

pub(in crate::ai) struct AuthorizedChapter {
    pub folder: String,
    pub lang: String,
    pub snapshot_version: String,
    pub chapter: String,
    pub pages: Vec<String>,
}

pub(super) fn execute_read(
    state: &AppState,
    scope: Option<&AuthorizedChapter>,
    action: &ValidatedAction,
) -> Result<Value, (StatusCode, &'static str)> {
    match action {
        ValidatedAction::ReadStatus => Ok(read_status(state)),
        ValidatedAction::ReadReport => {
            let sc = scope.ok_or((
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы для чтения отчёта",
            ))?;
            read_report(state, sc)
        }
        ValidatedAction::ReadQa(args) => {
            let sc = scope.ok_or((
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы для проверки QA",
            ))?;
            read_qa(state, sc, args.tiny_threshold_px.unwrap_or(14))
        }
        ValidatedAction::SearchChapter(args) => {
            let sc = scope.ok_or((
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы для поиска",
            ))?;
            search_chapter(state, sc, args)
        }
        ValidatedAction::ExplainLine(args) => {
            let sc = scope.ok_or((
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы для разбора реплики",
            ))?;
            explain_line(state, sc, args)
        }
        ValidatedAction::PlanSteps(args) => Ok(build_plan_view(args)),
        _ => Err((
            StatusCode::BAD_REQUEST,
            "Это действие требует предпросмотра и подтверждения",
        )),
    }
}

pub(super) fn read_status(state: &AppState) -> Value {
    let job = state
        .folder_job
        .read()
        .map(|j| j.clone())
        .unwrap_or_default();
    let recovery = state.db.folder_recovery().ok().flatten().map(|row| {
        json!({
            "run_id": row["run_id"],
            "done": row["done"],
            "total": row["total"],
            "target_lang": row["request"]["target_lang"],
        })
    });
    let run_id = job
        .live
        .get("run_id")
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    let pause_requested = job
        .live
        .get("pause_requested")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let pause_after_batch = job
        .live
        .get("pause_after_batch")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stop_requested = job
        .live
        .get("stop_requested")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let local_only_locked = job
        .live
        .get("local_only_locked")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let lifecycle_state = match job.status.as_str() {
        "stopping" => "stopping",
        "stopped" => "stopped",
        "starting" | "running" if job.phase == "paused" => "paused",
        "starting" | "running" if pause_requested || job.phase == "pause_requested" => {
            "pause_requested"
        }
        "starting" | "running" => "running",
        other => other,
    };
    json!({
        "action": "read_status",
        "status": job.status,
        "lifecycle_state": lifecycle_state,
        "phase": job.phase,
        "run_id": run_id,
        "sequence": job.sequence,
        "done": job.done,
        "total": job.total,
        "current_file": job.current_file,
        "target_lang": job.target_lang,
        "active_model": job.active_model,
        "message": job.message,
        "pause_requested": pause_requested,
        "pause_after_batch": pause_after_batch,
        "stop_requested": stop_requested,
        "local_only_locked": local_only_locked,
        "failed_count": job.failed_files.len(),
        "incomplete_count": job.incomplete_files.len(),
        "missing_blocks": job.missing_blocks,
        "needs_new_start": job.status == "stopped",
        "recovery": recovery,
    })
}

fn read_report(
    state: &AppState,
    scope: &AuthorizedChapter,
) -> Result<Value, (StatusCode, &'static str)> {
    let (_, out) = chapter_book::paths(state, &scope.folder, &scope.lang)
        .map_err(|_| (StatusCode::FORBIDDEN, "Папка главы недоступна"))?;
    let report_path = out.join("TRANSLATION_REPORT.txt");
    if !report_path.is_file() || !state.allowed_roots.is_within_allowed_roots(&report_path) {
        return Err((
            StatusCode::NOT_FOUND,
            "Сохранённый отчёт перевода для этой главы отсутствует",
        ));
    }
    let raw = fs::read_to_string(&report_path).map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось прочитать отчёт",
        )
    })?;
    // Sanitize absolute filesystem paths from report lines before returning to AI UI.
    let mut sanitized = String::new();
    let mut truncated = false;
    for line in raw.lines() {
        let cleaned = if line.starts_with("Source:") || line.starts_with("Output:") {
            let prefix = line.split(':').next().unwrap_or("");
            format!("{prefix}: [chapter]")
        } else {
            line.to_owned()
        };
        if sanitized.len() + cleaned.len() + 1 > MAX_REPORT_PREVIEW_BYTES {
            truncated = true;
            break;
        }
        sanitized.push_str(&cleaned);
        sanitized.push('\n');
    }
    Ok(json!({
        "action": "read_report",
        "chapter": scope.chapter,
        "target_lang": scope.lang,
        "truncated": truncated,
        "text": sanitized.trim_end(),
    }))
}

fn read_qa(
    state: &AppState,
    scope: &AuthorizedChapter,
    threshold_px: i32,
) -> Result<Value, (StatusCode, &'static str)> {
    let mut summary = compat::chapter_qa_summary(state, &scope.folder, &scope.lang, threshold_px)
        .map_err(|(code, _)| (code, "Не удалось выполнить проверку QA"))?;
    // Strip absolute filesystem paths from each issue before exposing to assistant context.
    if let Some(issues) = summary.get_mut("issues").and_then(|v| v.as_array_mut()) {
        for item in issues.iter_mut() {
            if let Some(obj) = item.as_object_mut() {
                obj.remove("source_path");
                obj.remove("dest_path");
            }
        }
        if issues.len() > 64 {
            issues.truncate(64);
        }
    }
    summary["action"] = json!("read_qa");
    summary["chapter"] = json!(scope.chapter);
    summary["target_lang"] = json!(scope.lang);
    Ok(summary)
}

fn search_chapter(
    state: &AppState,
    scope: &AuthorizedChapter,
    args: &SearchChapterArgs,
) -> Result<Value, (StatusCode, &'static str)> {
    let snap = snapshot::read(state, &scope.folder, &scope.lang)
        .map_err(|code| (code, "Не удалось прочитать снимок главы"))?;
    let allowed: std::collections::HashSet<&str> = scope.pages.iter().map(String::as_str).collect();
    let needle = args.query.trim().to_lowercase();
    let limit = args.limit.unwrap_or(20).clamp(1, 64);
    let mut matches = Vec::new();
    let mut total_matches = 0usize;
    for page in &snap.pages {
        if !allowed.is_empty() && !allowed.contains(page.name.as_str()) {
            continue;
        }
        for line in &page.lines {
            if line.original.to_lowercase().contains(&needle)
                || line.translation.to_lowercase().contains(&needle)
            {
                total_matches += 1;
                if matches.len() < limit {
                    matches.push(json!({
                        "page": page.page,
                        "name": page.name,
                        "revision": page.revision,
                        "block_id": line.id,
                        "original": line.original,
                        "translation": line.translation,
                    }));
                }
            }
        }
    }
    Ok(json!({
        "action": "search_chapter",
        "chapter": scope.chapter,
        "target_lang": scope.lang,
        "snapshot_version": snap.version,
        "query": args.query.trim(),
        "total_matches": total_matches,
        "matches": matches,
    }))
}

fn explain_line(
    state: &AppState,
    scope: &AuthorizedChapter,
    args: &ExplainLineArgs,
) -> Result<Value, (StatusCode, &'static str)> {
    if !scope.pages.is_empty() && !scope.pages.iter().any(|p| p == &args.page) {
        return Err((
            StatusCode::FORBIDDEN,
            "Страница вне выбранной области главы",
        ));
    }
    let snap = snapshot::read(state, &scope.folder, &scope.lang)
        .map_err(|code| (code, "Не удалось прочитать снимок главы"))?;
    let page = snap
        .pages
        .iter()
        .find(|p| p.name == args.page)
        .ok_or((StatusCode::NOT_FOUND, "Страница не найдена в снимке"))?;
    let pos = page
        .lines
        .iter()
        .position(|l| l.id == args.block_id)
        .ok_or((StatusCode::NOT_FOUND, "Реплика с указанным ID не найдена"))?;
    let line = &page.lines[pos];
    let prev = pos
        .checked_sub(1)
        .and_then(|i| page.lines.get(i))
        .map(|l| json!({"block_id": l.id, "original": l.original, "translation": l.translation}));
    let next = page
        .lines
        .get(pos + 1)
        .map(|l| json!({"block_id": l.id, "original": l.original, "translation": l.translation}));
    let cfg = state
        .config
        .read()
        .map(|c| c.clone())
        .unwrap_or_else(|e| e.into_inner().clone());
    let src_dir = folder_job::unwrap_source_folder(std::path::Path::new(&scope.folder));
    let out_dir = folder_job::output_dir_for_folder(&src_dir, &scope.lang);
    let manifest = folder_job::load_manifest(&out_dir);
    let locks: Vec<miko_core::GlossaryEntry> =
        serde_json::from_value(manifest["name_lock"].clone()).unwrap_or_default();
    let glossary = crate::translation::glossary(state, &cfg, Some(&src_dir), &locks);
    let matched_glossary: Vec<Value> = glossary
        .into_iter()
        .filter(|g| !g.src.is_empty() && line.original.contains(&g.src))
        .take(16)
        .map(|g| json!({"src": g.src, "dst": g.dst, "note": g.note}))
        .collect();

    Ok(json!({
        "action": "explain_line",
        "chapter": scope.chapter,
        "target_lang": scope.lang,
        "snapshot_version": snap.version,
        "page": page.page,
        "name": page.name,
        "revision": page.revision,
        "block_id": line.id,
        "original": line.original,
        "translation": line.translation,
        "confidence": line.confidence,
        "glossary_matches": matched_glossary,
        "neighbors": {"previous": prev, "next": next},
    }))
}

pub(super) fn build_plan_view(args: &PlanStepsArgs) -> Value {
    let steps: Vec<Value> = args
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "index": i + 1,
                "action": s.action.code(),
                "category": s.action.category(),
                "title": s.action.title(),
                "requires_confirmation": s.action.requires_confirmation(),
                "note": s.note.trim(),
            })
        })
        .collect();
    json!({
        "action": "plan_steps",
        "mode": "plan_only",
        "auto_execute": false,
        "step_count": steps.len(),
        "steps": steps,
        "message": "Составной запрос показан как план. Автоматическая цепочка отключена — выберите и подтвердите один шаг.",
    })
}
