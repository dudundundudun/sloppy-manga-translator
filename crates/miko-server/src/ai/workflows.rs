//! MA-13: Local workflow coordinator endpoints (`/ai/workflows/*`), unified chat/button
//! preview & confirmation, Phase 4 human-choice decisions, safe stop (X12), crash/restart
//! reconciliation (MA-13.5), selective resume, and `--no-ai-workflows` rollback.
pub(crate) mod planner;
pub(crate) mod runner;

use super::{
    actions::{
        own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
    },
    one,
    redraw::{detect_lama_capability, no_store_json},
    selection, TAB,
};
use crate::{chapter_book, redraw_store::available_disk_bytes, AppState};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use miko_core::storage::{
    workflow::{
        NewStepInput, NewWorkflowInput, StepUpdatePatch, WorkflowRecord, WorkflowState,
        WorkflowStepState, WorkflowWithSteps,
    },
    StorageError,
};
use planner::{
    build_preset_plan, canonical_plan_hash, delete_workflow_template, load_workflow_templates,
    parse_chat_workflow_request, save_workflow_template, validate_workflow_plan, PlanReadiness,
    WorkflowOptions, WorkflowPlanSpec, WorkflowPreset, WorkflowStepSpec,
    ALLOWED_WORKFLOW_ACTION_KINDS, WORKFLOW_SCHEMA_VERSION,
};
use runner::{detect_drifted_steps, execute_workflow_loop, inspect_pages_live_state};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

const PROPOSAL_TTL: Duration = Duration::from_secs(300);
const MAX_PENDING_WORKFLOW_PROPOSALS: usize = 16;

#[derive(Clone)]
struct PendingWorkflowProposal {
    proposal_id: String,
    entry_point: String,
    folder: String,
    lang: String,
    pages: Vec<String>,
    scope_json: String,
    scope_digest: String,
    plan: WorkflowPlanSpec,
    plan_hash: String,
    requires_plan_adjustment: bool,
    valid: bool,
    expires: Instant,
}

#[derive(Default)]
pub(super) struct WorkflowSession {
    proposals: HashMap<String, PendingWorkflowProposal>,
}

impl WorkflowSession {
    pub(super) fn clear(&mut self) {
        self.proposals.clear();
    }
}

/// Shared coordinator runtime across tabs for active workflow cancellation flags.
#[derive(Default)]
pub(crate) struct WorkflowRuntime {
    cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl WorkflowRuntime {
    pub(super) fn register(&self, wf_id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut g) = self.cancel_flags.lock() {
            g.insert(wf_id.to_string(), flag.clone());
        }
        flag
    }

    pub(super) fn trigger_stop(&self, wf_id: &str) -> bool {
        if let Ok(g) = self.cancel_flags.lock() {
            if let Some(f) = g.get(wf_id) {
                f.store(true, Ordering::Release);
                return true;
            }
        }
        false
    }

    pub(super) fn is_active(&self, wf_id: &str) -> bool {
        self.cancel_flags
            .lock()
            .is_ok_and(|g| g.contains_key(wf_id))
    }

    pub(super) fn finish(&self, wf_id: &str) {
        if let Ok(mut g) = self.cancel_flags.lock() {
            g.remove(wf_id);
        }
    }

    pub(super) fn cancel_all(&self) {
        if let Ok(g) = self.cancel_flags.lock() {
            for f in g.values() {
                f.store(true, Ordering::Release);
            }
        }
    }
}

fn spawn_workflow_task(state: Arc<AppState>, wf_id: String) {
    let flag = state.ai_sessions.workflows.register(&wf_id);
    let st_bg = state.clone();
    let id_bg = wf_id.clone();
    tokio::spawn(async move {
        execute_workflow_loop(st_bg.clone(), id_bg.clone(), flag).await;
        st_bg.ai_sessions.workflows.finish(&id_bg);
    });
}

fn build_readiness(
    state: &AppState,
    folder: &str,
    lang: &str,
    pages: &[String],
    rows: &[Value],
    has_unsaved_edits: bool,
    series_id: Option<&str>,
) -> PlanReadiness {
    let sel = selection(state);
    let local_model_id = sel.as_ref().ok().map(|p| format!("llamacpp::{}", p.model));
    let local_model_ready = sel.is_ok();
    let model_reason = sel.as_ref().err().map(|s| (*s).to_string());
    let device = state.translator.llamacpp().device_status();
    let waiting = state
        .db
        .operations
        .current()
        .ok()
        .flatten()
        .filter(|r| r.state == "unknown" || device.owner.is_none())
        .map(|r| r.id);

    let (vision_verified, lama_available) = {
        let vv = if state.vision_enabled() {
            if let Some(ref mid) = local_model_id {
                let pair = state.translator.llamacpp().inspect_vision_pair(mid);
                pair.verified && pair.state == miko_translator::VisionState::Available
            } else {
                false
            }
        } else {
            false
        };
        let (lama_ok, _) = detect_lama_capability(state);
        (vv, lama_ok)
    };

    let memory_series_bound = if let Some(sid) = series_id {
        state
            .db
            .list_series_chapters(sid)
            .ok()
            .is_some_and(|chaps| {
                chaps.iter().any(|c| {
                    chapter_book::snapshot::path_key(&c.folder_path)
                        == chapter_book::snapshot::path_key(folder)
                        && c.target_lang.eq_ignore_ascii_case(lang)
                })
            })
    } else {
        false
    };

    let already_translated = rows
        .iter()
        .filter(|r| r["translated_ready"] == true)
        .count();
    let remaining = rows.len().saturating_sub(already_translated);
    let free_disk = chapter_book::paths(state, folder, lang)
        .ok()
        .and_then(|(_, out_dir)| available_disk_bytes(&out_dir));

    let (artist_available, artist_unavailable_reason, _, _) =
        super::artist::artist_availability(state);

    PlanReadiness {
        local_model_id,
        local_model_ready,
        model_reason,
        device_uncertain_review: waiting,
        reading_enabled: state.reading_enabled(),
        actions_enabled: state.actions_enabled(),
        qa_enabled: state.qa_enabled(),
        layers_editor_enabled: state.layers_editor_enabled(),
        smart_redraw_enabled: state.smart_redraw_enabled(),
        memory_enabled: state.memory_enabled(),
        memory_series_bound,
        vision_enabled: state.vision_enabled(),
        vision_verified,
        artist_available,
        artist_unavailable_reason,
        lama_available,
        free_disk_bytes: free_disk,
        has_unsaved_edits,
        total_pages: pages.len(),
        already_translated_pages: already_translated,
        pages_remaining_translate: remaining,
        valid_page_names: pages.to_vec(),
    }
}

fn format_workflow_view(wf: &WorkflowWithSteps, active_in_memory: bool) -> Value {
    let w = &wf.workflow;
    let display_label = if w.state == WorkflowState::Running && w.subphase == "stopping" {
        "останавливается"
    } else {
        w.state.label_ru()
    };
    let steps_json: Vec<Value> = wf
        .steps
        .iter()
        .map(|s| {
            let deps: Value = serde_json::from_str(&s.depends_on_json).unwrap_or(json!([]));
            let params: Value = serde_json::from_str(&s.params_json).unwrap_or(json!({}));
            let chk: Value = serde_json::from_str(&s.checkpoint_json).unwrap_or(json!({}));
            let res: Value = serde_json::from_str(&s.result_json).unwrap_or(json!({}));
            json!({
                "id": s.id,
                "step_key": s.step_key,
                "phase": s.phase,
                "action_kind": s.action_kind,
                "depends_on": deps,
                "enabled": s.enabled,
                "params": params,
                "input_version_hash": s.input_version_hash,
                "state": s.state.as_str(),
                "state_label": s.state.label_ru(),
                "child_operation_id": s.child_operation_id,
                "checkpoint": chk,
                "result": res,
                "error_text": s.error_text,
                "started_at": s.started_at,
                "updated_at": s.updated_at,
            })
        })
        .collect();
    let scope_val: Value = serde_json::from_str(&w.scope_json).unwrap_or(json!({}));
    let options_val: Value = serde_json::from_str(&w.options_json).unwrap_or(json!({}));
    let report_val: Value = serde_json::from_str(&w.report_json).unwrap_or(json!({}));

    json!({
        "id": w.id,
        "operation_key": w.operation_key,
        "schema_version": w.schema_version,
        "preset": w.preset,
        "title": w.title,
        "entry_point": w.entry_point,
        "folder_path": w.folder_path,
        "target_lang": w.target_lang,
        "plan_hash": w.plan_hash,
        "state": w.state.as_str(),
        "state_label": display_label,
        "subphase": w.subphase,
        "uncertain_reason": w.uncertain_reason,
        "blocked_uncertain": !w.uncertain_reason.is_empty(),
        "folder_run_id": w.folder_run_id,
        "active_in_memory": active_in_memory,
        "scope": scope_val,
        "options": options_val,
        "report": report_val,
        "steps": steps_json,
        "created_at": w.created_at,
        "updated_at": w.updated_at,
    })
}

fn format_workflow_summary(w: &WorkflowRecord, active_in_memory: bool) -> Value {
    let display_label = if w.state == WorkflowState::Running && w.subphase == "stopping" {
        "останавливается"
    } else {
        w.state.label_ru()
    };
    json!({
        "id": w.id,
        "preset": w.preset,
        "title": w.title,
        "entry_point": w.entry_point,
        "folder_path": w.folder_path,
        "target_lang": w.target_lang,
        "plan_hash": w.plan_hash,
        "state": w.state.as_str(),
        "state_label": display_label,
        "subphase": w.subphase,
        "blocked_uncertain": !w.uncertain_reason.is_empty(),
        "active_in_memory": active_in_memory,
        "created_at": w.created_at,
        "updated_at": w.updated_at,
    })
}

// ---------------------------------------------------------------------------
// 1. POST /ai/workflows/presets
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PresetsRequest {
    conversation_id: String,
}

pub(crate) async fn presets(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: PresetsRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let enabled = state.workflows_enabled();
    let templates = load_workflow_templates(&state.base_dir);
    let preset_list: Vec<Value> = [
        WorkflowPreset::TranslateAndStory,
        WorkflowPreset::CheckReadyChapter,
        WorkflowPreset::RedrawProposalsOnly,
        WorkflowPreset::FullProcessing,
    ]
    .into_iter()
    .map(|p| {
        let sample = build_preset_plan(p, WorkflowOptions::default());
        json!({
            "id": p.as_str(),
            "title": p.title_ru(),
            "description": p.description_ru(),
            "steps": sample.steps,
        })
    })
    .collect();

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "schema_version": WORKFLOW_SCHEMA_VERSION,
            "workflows_enabled": enabled,
            "rollback_note": if !enabled {
                json!("Создание и запуск новых сценариев отключены (--no-ai-workflows); сверка и доступ к готовым страницам сохранены.")
            } else {
                Value::Null
            },
            "allowed_action_kinds": ALLOWED_WORKFLOW_ACTION_KINDS,
            "presets": preset_list,
            "templates": templates,
        }),
    ))
}

// ---------------------------------------------------------------------------
// 2. POST /ai/workflows/templates
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplatesRequest {
    conversation_id: String,
    /// `"list"` | `"save"` | `"delete"`
    #[serde(default = "default_list_op")]
    op: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    template_id: Option<String>,
    #[serde(default)]
    plan: Option<WorkflowPlanSpec>,
}

fn default_list_op() -> String {
    "list".into()
}

pub(crate) async fn templates(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: TemplatesRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    match req.op.trim().to_ascii_lowercase().as_str() {
        "list" => Ok(no_store_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "templates": load_workflow_templates(&state.base_dir),
            }),
        )),
        "save" => {
            if !state.workflows_enabled() {
                return Err(ActionError::msg(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Редактор сценариев отключён (--no-ai-workflows)",
                ));
            }
            let name = req
                .name
                .as_deref()
                .ok_or_else(|| ActionError::msg(StatusCode::BAD_REQUEST, "Укажите name шаблона"))?;
            let plan = req
                .plan
                .as_ref()
                .ok_or_else(|| ActionError::msg(StatusCode::BAD_REQUEST, "Укажите plan шаблона"))?;
            let list = save_workflow_template(&state.base_dir, name, plan)
                .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
            Ok(no_store_json(
                StatusCode::OK,
                json!({ "status": "ok", "templates": list }),
            ))
        }
        "delete" => {
            if !state.workflows_enabled() {
                return Err(ActionError::msg(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Редактор сценариев отключён (--no-ai-workflows)",
                ));
            }
            let tid = req
                .template_id
                .as_deref()
                .ok_or_else(|| ActionError::msg(StatusCode::BAD_REQUEST, "Укажите template_id"))?;
            let list = delete_workflow_template(&state.base_dir, tid)
                .map_err(|e| ActionError::msg(StatusCode::NOT_FOUND, e))?;
            Ok(no_store_json(
                StatusCode::OK,
                json!({ "status": "ok", "templates": list }),
            ))
        }
        _ => Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Поддерживаются op: list, save, delete",
        )),
    }
}

// ---------------------------------------------------------------------------
// 3. POST /ai/workflows/preview (Unified entry point for chat AND UI buttons!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowPreviewRequest {
    conversation_id: String,
    /// `"button"` | `"chat"`
    #[serde(default = "default_entry_button")]
    entry_point: String,
    /// Natural-language request (e.g. §1) when `entry_point == "chat"`.
    #[serde(default)]
    chat_text: Option<String>,
    /// Preset ID when `entry_point == "button"`.
    #[serde(default)]
    preset: Option<WorkflowPreset>,
    #[serde(default)]
    options: Option<WorkflowOptions>,
    /// Optional explicit step overrides from the UI step editor (strictly MA-05 kinds).
    #[serde(default)]
    steps: Option<Vec<WorkflowStepSpec>>,
    /// Client informs whether the currently open page editor has unsaved changes.
    #[serde(default)]
    has_unsaved_edits: bool,
}

fn default_entry_button() -> String {
    "button".into()
}

pub(crate) async fn preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.workflows_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Запуск новых сценариев отключён (--no-ai-workflows); сверка и доступ к готовым страницам сохранены",
        ));
    }
    let req: WorkflowPreviewRequest = parse_strict_body(&body)?;
    let entry_point = match req.entry_point.trim().to_ascii_lowercase().as_str() {
        "chat" => "chat".to_string(),
        "button" => "button".to_string(),
        _ => {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "entry_point должен быть 'chat' или 'button'",
            ));
        }
    };

    let scope = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Сначала откройте главу в области чтения Мико",
            )
        })
    })?;
    let (src_dir, out_dir) = chapter_book::paths(&state, &scope.folder, &scope.lang).map_err(
        |(code, axum::Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        },
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_dir)
        || !state.allowed_roots.is_within_allowed_roots(&out_dir)
    {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Папка главы вне разрешённых корней",
        ));
    }

    // Determine target pages from authorized scope (never expanding beyond scope!)
    let snap = chapter_book::snapshot::read(&state, &scope.folder, &scope.lang)
        .map_err(ActionError::status)?;
    let pages: Vec<String> = if scope.pages.is_empty() {
        snap.pages.iter().map(|p| p.name.clone()).collect()
    } else {
        scope.pages.clone()
    };

    // Build canonical WorkflowPlanSpec from chat text OR button options
    let mut plan = if entry_point == "chat" {
        let chat_txt = req.chat_text.as_deref().ok_or_else(|| {
            ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Укажите chat_text при entry_point='chat'",
            )
        })?;
        let bp = req.options.as_ref().and_then(|o| o.boundary_page.clone());
        let sid = req.options.as_ref().and_then(|o| o.series_id.clone());
        let mut p = parse_chat_workflow_request(chat_txt, &scope.lang, bp, sid)
            .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
        if let Some(ref extra_opts) = req.options {
            if extra_opts.allow_partial {
                p.options.allow_partial = true;
            }
            if extra_opts.boundary_page.is_some() {
                p.options.boundary_page = extra_opts.boundary_page.clone();
            }
            if extra_opts.series_id.is_some() {
                p.options.series_id = extra_opts.series_id.clone();
            }
            p.options.normalize();
            p = build_preset_plan(p.preset, p.options);
        }
        p
    } else {
        let preset = req.preset.unwrap_or(WorkflowPreset::FullProcessing);
        let mut opts = req.options.clone().unwrap_or_else(|| WorkflowOptions {
            target_lang: scope.lang.clone(),
            ..Default::default()
        });
        if opts.target_lang.trim().is_empty() {
            opts.target_lang = scope.lang.clone();
        }
        build_preset_plan(preset, opts)
    };

    if let Some(custom_steps) = req.steps {
        plan.steps = custom_steps;
        if plan.preset != WorkflowPreset::Custom {
            // Keep preset metadata when toggling optional steps
        }
    }

    // Enforce target language matches open chapter scope
    if !plan.options.target_lang.eq_ignore_ascii_case(&scope.lang) {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Язык сценария '{}' не совпадает с открытой областью '{}'",
                plan.options.target_lang, scope.lang
            ),
        ));
    }

    let sd = src_dir.clone();
    let od = out_dir.clone();
    let pg = pages.clone();
    let (page_rows, scope_digest) =
        tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
            .await
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let readiness = build_readiness(
        &state,
        &scope.folder,
        &scope.lang,
        &pages,
        &page_rows,
        req.has_unsaved_edits,
        plan.options.series_id.as_deref(),
    );
    let validation = validate_workflow_plan(&plan, &readiness);

    let page_revs: Vec<(String, u64)> = page_rows
        .iter()
        .map(|r| {
            (
                r["page"].as_str().unwrap_or("").to_string(),
                r["revision"].as_u64().unwrap_or(0),
            )
        })
        .collect();
    let folder_key = chapter_book::snapshot::path_key(&src_dir.to_string_lossy());
    let plan_hash = canonical_plan_hash(&plan, &folder_key, &pages, &page_revs);

    // Estimate disk writes, skips, cost bounds, and pause points
    let p3_enabled = plan
        .steps
        .iter()
        .any(|s| s.step_key == "phase3_translate" && s.enabled);
    let p4_enabled = plan
        .steps
        .iter()
        .any(|s| s.step_key == "phase4_choice" && s.enabled);
    let p6_enabled = plan
        .steps
        .iter()
        .any(|s| s.step_key == "phase6_summary" && s.enabled);

    let mut disk_writes = Vec::new();
    if p3_enabled && readiness.pages_remaining_translate > 0 {
        disk_writes.push(format!(
            "Перевод и публикация до {} стр. в {} (исходники не меняются)",
            readiness.pages_remaining_translate,
            out_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("output")
        ));
    }
    if p4_enabled {
        disk_writes.push(
            "Слои ретуши и SFX записываются в .miko/redraw/ ТОЛЬКО после явного выбора пользователя в фазе 4"
                .into(),
        );
    }
    if p6_enabled && !plan.options.story_types.is_empty() {
        disk_writes.push(format!(
            "Однократная запись {} текстов в .miko/story/ после фазы 5",
            plan.options.story_types.len()
        ));
    }
    if p6_enabled && plan.options.export_report {
        disk_writes.push("Отчёт сценария в .miko/workflow_reports/wf_<id>.json".into());
    }
    if disk_writes.is_empty() {
        disk_writes.push("Только чтение (0 записей в файлы страниц)".into());
    }

    let mut pause_points: Vec<String> = Vec::new();
    if p4_enabled {
        pause_points.push(
            "Фаза 4 («ждёт выбора»): пауза для выбора вариантов ретуши и SFX без удержания GPU"
                .into(),
        );
    }

    let scope_obj = json!({
        "folder_path": scope.folder,
        "target_lang": scope.lang,
        "snapshot_version": snap.version,
        "scope_digest": scope_digest,
        "pages": pages,
        "total_pages": pages.len(),
        "already_translated_pages": readiness.already_translated_pages,
        "pages_remaining_translate": readiness.pages_remaining_translate,
        "page_revisions": page_revs,
    });

    let proposal_id = format!(
        "wfp_{}",
        &super::chat::id().map_err(ActionError::status)?[..18]
    );
    let pending = PendingWorkflowProposal {
        proposal_id: proposal_id.clone(),
        entry_point: entry_point.clone(),
        folder: scope.folder.clone(),
        lang: scope.lang.clone(),
        pages: pages.clone(),
        scope_json: scope_obj.to_string(),
        scope_digest: scope_digest.clone(),
        plan: plan.clone(),
        plan_hash: plan_hash.clone(),
        requires_plan_adjustment: validation.requires_plan_adjustment,
        valid: validation.valid,
        expires: Instant::now() + PROPOSAL_TTL,
    };

    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let now = Instant::now();
        session.workflows.proposals.retain(|_, p| p.expires > now);
        if session.workflows.proposals.len() >= MAX_PENDING_WORKFLOW_PROPOSALS {
            let oldest = session
                .workflows
                .proposals
                .iter()
                .min_by_key(|(_, p)| p.expires)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                session.workflows.proposals.remove(&k);
            }
        }
        session
            .workflows
            .proposals
            .insert(proposal_id.clone(), pending);
        Ok(())
    })?;

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "proposal_id": proposal_id,
            "entry_point": entry_point,
            "plan_hash": plan_hash,
            "plan": plan,
            "scope": scope_obj,
            "validation": validation,
            "can_confirm": validation.valid,
            "cost_bounds": {
                "local_only_locked": true,
                "cloud_calls": 0,
                "local_model": readiness.local_model_id,
                "comfyui_used": false,
            },
            "skips": {
                "already_translated_pages": readiness.already_translated_pages,
                "reused_without_reocr": readiness.already_translated_pages,
            },
            "disk_writes": disk_writes,
            "pause_points": pause_points,
            "disk_writes_during_preview": 0,
        }),
    ))
}

// ---------------------------------------------------------------------------
// 4. POST /ai/workflows/confirm (Idempotent X13 + drift guard + launch!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowConfirmRequest {
    conversation_id: String,
    proposal_id: String,
    /// Optional explicit hash check to distinguish plan approval vs changes outside preview (MA-13.4).
    #[serde(default)]
    expected_plan_hash: Option<String>,
    /// Optional client idempotency key (X13 double-delivery protection).
    #[serde(default)]
    operation_key: Option<String>,
}

pub(crate) async fn confirm(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.workflows_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Запуск новых сценариев отключён (--no-ai-workflows)",
        ));
    }
    let req: WorkflowConfirmRequest = parse_strict_body(&body)?;
    let tab = one(&h, TAB)
        .ok_or_else(|| ActionError::status(StatusCode::UNAUTHORIZED))?
        .to_string();

    // X13 double-delivery protection: check operation_key in SQLite BEFORE requiring an
    // unconsumed in-memory proposal (so retries after a dropped response replay cleanly).
    if let Some(op_key) = req
        .operation_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
        if let Some(existing) = state
            .db
            .get_workflow_by_operation_key(op_key)
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        {
            if let Some(ref exp_h) = req.expected_plan_hash {
                if exp_h.trim() != existing.workflow.plan_hash {
                    return Err(ActionError::msg(
                        StatusCode::CONFLICT,
                        "Ключ операции operation_key уже использован с другим планом (X13)",
                    ));
                }
            }
            let active = state.ai_sessions.workflows.is_active(&existing.workflow.id);
            return Ok(no_store_json(
                StatusCode::OK,
                json!({
                    "status": "replayed",
                    "replayed": true,
                    "workflow_id": existing.workflow.id,
                    "workflow": format_workflow_view(&existing, active),
                }),
            ));
        }
    }

    let proposal = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let now = Instant::now();
        session.workflows.proposals.retain(|_, p| p.expires > now);
        session
            .workflows
            .proposals
            .get(&req.proposal_id)
            .cloned()
            .ok_or_else(|| {
                ActionError::msg(
                    StatusCode::CONFLICT,
                    "Предпросмотр сценария истёк или не найден — выполните предпросмотр заново",
                )
            })
    })?;

    // MA-13.4: distinguish plan confirmation from post-preview mutations
    if let Some(ref exp_h) = req.expected_plan_hash {
        if exp_h.trim() != proposal.plan_hash {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "План изменился после предпросмотра (несовпадение plan_hash) — требуется новый просмотр",
            ));
        }
    }
    // MA-13.2: NEVER silently skip an unavailable promised step!
    if !proposal.valid || proposal.requires_plan_adjustment {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "В плане есть недоступные шаги или ошибки — измените план в предпросмотре перед запуском",
        ));
    }

    // Re-verify live disk state before launch (X01/X03)
    let (src_dir, out_dir) = chapter_book::paths(&state, &proposal.folder, &proposal.lang)
        .map_err(|(code, axum::Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    let sd = src_dir.clone();
    let od = out_dir.clone();
    let pg = proposal.pages.clone();
    let (_, live_digest) =
        tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
            .await
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
    if live_digest != proposal.scope_digest {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Ревизии или исходники страниц изменились после предпросмотра — обновите просмотр плана",
        ));
    }

    // Check uncertain device lock (MA-13.4)
    let dev_q = state.translator.llamacpp().device_status();
    if let Some(unfin) = state
        .db
        .operations
        .current()
        .ok()
        .flatten()
        .filter(|r| r.state == "unknown" || dev_q.owner.is_none())
    {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Допуск заблокирован из-за неопределённого исхода ({}): сначала выполните сверку",
                unfin.id
            ),
        ));
    }

    let op_key = req
        .operation_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("wf_{}", proposal.proposal_id));

    let new_wf = NewWorkflowInput {
        operation_key: op_key,
        schema_version: proposal.plan.schema_version,
        preset: proposal.plan.preset.as_str().to_string(),
        title: proposal.plan.title.clone(),
        entry_point: proposal.entry_point.clone(),
        owner_tab: tab,
        folder_path: proposal.folder.clone(),
        target_lang: proposal.lang.clone(),
        scope_json: proposal.scope_json.clone(),
        plan_json: serde_json::to_string(&proposal.plan).unwrap_or_else(|_| "{}".into()),
        plan_hash: proposal.plan_hash.clone(),
        options_json: serde_json::to_string(&proposal.plan.options).unwrap_or_else(|_| "{}".into()),
        initial_state: WorkflowState::Queued,
    };
    let new_steps: Vec<NewStepInput> = proposal
        .plan
        .steps
        .iter()
        .map(|s| NewStepInput {
            step_key: s.step_key.clone(),
            phase: s.phase,
            action_kind: s.action_kind.clone(),
            depends_on_json: serde_json::to_string(&s.depends_on).unwrap_or_else(|_| "[]".into()),
            enabled: s.enabled,
            params_json: s.params.to_string(),
            input_version_hash: proposal.scope_digest.clone(),
            initial_state: if s.enabled {
                WorkflowStepState::Queued
            } else {
                WorkflowStepState::Skipped
            },
            result_json: "{}".into(),
            error_text: String::new(),
        })
        .collect();

    let (created, replayed) = state
        .db
        .create_workflow_with_steps(&new_wf, &new_steps)
        .map_err(|e| match e {
            StorageError::Conflict => ActionError::msg(
                StatusCode::CONFLICT,
                "Ключ операции operation_key уже использован с другим планом (X13)",
            ),
            other => ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
        })?;

    // Consume proposal on fresh start (keep replay-safe when replayed with same operation_key!)
    if !replayed {
        let _ = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
            session.workflows.proposals.remove(&req.proposal_id);
            Ok(())
        });
        spawn_workflow_task(state.clone(), created.workflow.id.clone());
    }

    let active = state.ai_sessions.workflows.is_active(&created.workflow.id);
    Ok(no_store_json(
        if replayed {
            StatusCode::OK
        } else {
            StatusCode::ACCEPTED
        },
        json!({
            "status": if replayed { "replayed" } else { "accepted" },
            "replayed": replayed,
            "workflow_id": created.workflow.id,
            "workflow": format_workflow_view(&created, active),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 5. POST /ai/workflows/list (Read-only; works even under --no-ai-workflows!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowListRequest {
    conversation_id: String,
    #[serde(default)]
    current_chapter_only: bool,
    #[serde(default)]
    limit: Option<usize>,
}

pub(crate) async fn list(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: WorkflowListRequest = parse_strict_body(&body)?;
    let scope = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        Ok(resolve_authorized_chapter(s))
    })?;
    let lim = req.limit.unwrap_or(20).clamp(1, 100);
    let rows = if req.current_chapter_only {
        if let Some(sc) = scope {
            state
                .db
                .list_workflows(Some(&sc.folder), Some(&sc.lang), lim)
                .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        } else {
            Vec::new()
        }
    } else {
        state
            .db
            .list_workflows(None, None, lim)
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    };

    let items: Vec<Value> = rows
        .iter()
        .map(|w| {
            let active = state.ai_sessions.workflows.is_active(&w.id);
            format_workflow_summary(w, active)
        })
        .collect();

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "workflows_enabled": state.workflows_enabled(),
            "workflows": items,
        }),
    ))
}

// ---------------------------------------------------------------------------
// 6. POST /ai/workflows/status (Read-only; works even under --no-ai-workflows!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowIdRequest {
    conversation_id: String,
    workflow_id: String,
}

pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: WorkflowIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(wf) = state
        .db
        .get_workflow(&req.workflow_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Сценарий не найден",
        ));
    };
    let active = state.ai_sessions.workflows.is_active(&wf.workflow.id);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "workflows_enabled": state.workflows_enabled(),
            "workflow": format_workflow_view(&wf, active),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 7. POST /ai/workflows/decide (Phase 4 accept/reject human choices & proceed)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowDecideRequest {
    conversation_id: String,
    workflow_id: String,
    #[serde(default)]
    accept_ids: Vec<String>,
    #[serde(default)]
    reject_ids: Vec<String>,
    /// When true, completes Phase 4 and continues to Phases 5–6.
    #[serde(default)]
    proceed: bool,
}

pub(crate) async fn decide(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.workflows_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Выполнение сценариев отключено (--no-ai-workflows)",
        ));
    }
    let req: WorkflowDecideRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(wf) = state
        .db
        .get_workflow(&req.workflow_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Сценарий не найден",
        ));
    };
    if wf.workflow.state != WorkflowState::WaitingChoice {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Сценарий не ожидает выбора (текущее состояние: {})",
                wf.workflow.state.label_ru()
            ),
        ));
    }
    let Some(p4) = wf.steps.iter().find(|s| s.step_key == "phase4_choice") else {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Фаза выбора отсутствует в сценарии",
        ));
    };

    let mut chk: Value = serde_json::from_str(&p4.checkpoint_json).unwrap_or_else(|_| json!({}));
    let mut accepted: Vec<String> = chk["accepted_ids"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();
    let mut rejected: Vec<String> = chk["rejected_ids"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    for id in &req.accept_ids {
        rejected.retain(|x| x != id);
        if !accepted.contains(id) {
            accepted.push(id.clone());
        }
    }
    for id in &req.reject_ids {
        accepted.retain(|x| x != id);
        if !rejected.contains(id) {
            rejected.push(id.clone());
        }
    }
    if let Some(arr) = chk["proposals"].as_array_mut() {
        for item in arr {
            if let Some(pid) = item["id"].as_str() {
                if accepted.iter().any(|x| x == pid) {
                    item["decision"] = json!("accepted");
                } else if rejected.iter().any(|x| x == pid) {
                    item["decision"] = json!("rejected");
                }
            }
        }
    }
    chk["accepted_ids"] = json!(accepted);
    chk["rejected_ids"] = json!(rejected);

    // MA-15.4: If Artist profile was requested in this workflow but became disabled/unavailable
    // before proceeding, return local Fast/Smart proposals and require a fresh user choice!
    let artist_requested = chk["artist_requested"].as_bool() == Some(true);
    let prev_fallback = chk["artist_profile_fallback_to_local"].as_bool() == Some(true);
    let (artist_now_avail, artist_reason, _, _) = super::artist::artist_availability(&state);
    let artist_just_lost = req.proceed && artist_requested && !artist_now_avail && !prev_fallback;

    if artist_just_lost {
        chk["artist_profile_active"] = json!(false);
        chk["artist_profile_fallback_to_local"] = json!(true);
        chk["confirmed_proceed"] = json!(false);
        chk["artist_fallback_note"] = json!(format!(
            "Профиль Artist отключён ({}) — возвращены локальные предложения Fast/Smart, требуется новый выбор (статус частичной работы будет сохранён).",
            artist_reason.unwrap_or_else(|| "ComfyUI недоступен".into())
        ));
        if let Some(arr) = chk["proposals"].as_array_mut() {
            for item in arr {
                item["available_methods"] = json!(["fast_auto", "smart_auto"]);
                item["decision"] = json!("pending");
            }
        }
        state
            .db
            .update_step(
                &wf.workflow.id,
                "phase4_choice",
                &StepUpdatePatch {
                    state: Some(WorkflowStepState::WaitingChoice),
                    checkpoint_json: Some(chk.to_string()),
                    result_json: Some(
                        json!({
                            "artist_profile_fallback_to_local": true,
                            "requires_new_choice": true,
                            "gpu_held": false,
                        })
                        .to_string(),
                    ),
                    ..Default::default()
                },
            )
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let refreshed = state
            .db
            .get_workflow(&wf.workflow.id)
            .ok()
            .flatten()
            .unwrap_or(wf);
        return Ok(no_store_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "artist_fallback_requires_new_choice": true,
                "workflow": format_workflow_view(&refreshed, false),
            }),
        ));
    }

    chk["confirmed_proceed"] = json!(req.proceed);

    let next_step_state = if req.proceed {
        WorkflowStepState::Done
    } else {
        WorkflowStepState::WaitingChoice
    };
    state
        .db
        .update_step(
            &wf.workflow.id,
            "phase4_choice",
            &StepUpdatePatch {
                state: Some(next_step_state),
                checkpoint_json: Some(chk.to_string()),
                result_json: Some(
                    json!({
                        "accepted_count": accepted.len(),
                        "rejected_count": rejected.len(),
                        "confirmed_proceed": req.proceed,
                    })
                    .to_string(),
                ),
                ..Default::default()
            },
        )
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if req.proceed {
        let _ = state.db.update_workflow_state(
            &wf.workflow.id,
            WorkflowState::Running,
            "phase_5_control",
            "",
            None,
            None,
        );
        spawn_workflow_task(state.clone(), wf.workflow.id.clone());
    }

    let updated = state
        .db
        .get_workflow(&wf.workflow.id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    let active = state.ai_sessions.workflows.is_active(&updated.workflow.id);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "workflow": format_workflow_view(&updated, active),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 8. POST /ai/workflows/stop (MA-13.4 / X12 safe stop, subphase="stopping")
// ---------------------------------------------------------------------------

pub(crate) async fn stop(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: WorkflowIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(wf) = state
        .db
        .get_workflow(&req.workflow_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Сценарий не найден",
        ));
    };

    if wf.workflow.state.is_terminal() {
        let active = state.ai_sessions.workflows.is_active(&wf.workflow.id);
        return Ok(no_store_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "already_terminal": true,
                "workflow": format_workflow_view(&wf, active),
            }),
        ));
    }

    let had_runner = state.ai_sessions.workflows.trigger_stop(&wf.workflow.id);
    if had_runner && wf.workflow.state == WorkflowState::Running {
        // Show "останавливается" as a running subphase until settled cleanly (MA-13.4)
        let _ = state.db.update_workflow_state(
            &wf.workflow.id,
            WorkflowState::Running,
            "stopping",
            "",
            None,
            None,
        );
    } else {
        // Queued / waiting_choice / detached -> immediately transition to stopped; never publish unaccepted drawings!
        for s in &wf.steps {
            if matches!(
                s.state,
                WorkflowStepState::Queued
                    | WorkflowStepState::Running
                    | WorkflowStepState::WaitingChoice
            ) {
                let _ = state.db.update_step(
                    &wf.workflow.id,
                    &s.step_key,
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Stopped),
                        ..Default::default()
                    },
                );
            }
        }
        let _ = state.db.update_workflow_state(
            &wf.workflow.id,
            WorkflowState::Stopped,
            "",
            "",
            None,
            Some(
                &json!({
                    "stopped": true,
                    "unaccepted_drawings_published": false,
                    "published_preserved": true,
                })
                .to_string(),
            ),
        );
    }

    let updated = state
        .db
        .get_workflow(&wf.workflow.id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    let active = state.ai_sessions.workflows.is_active(&updated.workflow.id);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "workflow": format_workflow_view(&updated, active),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 9. POST /ai/workflows/reconcile (MA-13.5 crash/restart check — works even under --no-ai-workflows!)
// ---------------------------------------------------------------------------

pub(crate) async fn reconcile(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: WorkflowIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(wf) = state
        .db
        .get_workflow(&req.workflow_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Сценарий не найден",
        ));
    };

    let scope_val: Value =
        serde_json::from_str(&wf.workflow.scope_json).unwrap_or_else(|_| json!({}));
    let pages: Vec<String> = scope_val["pages"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (src_dir, out_dir) =
        chapter_book::paths(&state, &wf.workflow.folder_path, &wf.workflow.target_lang).map_err(
            |(code, axum::Json(v))| {
                ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
            },
        )?;
    let sd = src_dir.clone();
    let od = out_dir.clone();
    let pg = pages.clone();
    let (live_pages, live_digest) =
        tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
            .await
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let active = state.ai_sessions.workflows.is_active(&wf.workflow.id);
    let dev_q = state.translator.llamacpp().device_status();
    let device_unfinished = state
        .db
        .operations
        .current()
        .ok()
        .flatten()
        .filter(|r| r.state == "unknown" || dev_q.owner.is_none());
    let folder_rec = state.db.folder_recovery().ok().flatten();
    let drifted_steps = detect_drifted_steps(&wf, &live_digest);
    let interrupted_after_crash = !active
        && matches!(
            wf.workflow.state,
            WorkflowState::Running | WorkflowState::Queued
        );

    // If the server crashed while steps were running, mark interrupted steps as `stopped` (not `done`!)
    // so resume continues ONLY provably unfinished work without repeating verified `done` steps.
    if interrupted_after_crash {
        for s in &wf.steps {
            if s.state == WorkflowStepState::Running {
                let _ = state.db.update_step(
                    &wf.workflow.id,
                    &s.step_key,
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Stopped),
                        error_text: Some(
                            "Прервано из-за перезапуска сервера; требуется сверка/продолжение"
                                .into(),
                        ),
                        ..Default::default()
                    },
                );
            }
        }
        let uncertain = if let Some(ref op) = device_unfinished {
            format!(
                "Незавершённая операция устройства {} ({})",
                op.id,
                op.kind.as_str()
            )
        } else {
            String::new()
        };
        let next_st = if !uncertain.is_empty() {
            WorkflowState::Stopped
        } else if wf.steps.iter().any(|s| s.state == WorkflowStepState::Done) {
            WorkflowState::Partial
        } else {
            WorkflowState::Stopped
        };
        let _ =
            state
                .db
                .update_workflow_state(&wf.workflow.id, next_st, "", &uncertain, None, None);
    } else if device_unfinished.is_none() && !wf.workflow.uncertain_reason.is_empty() {
        // Clear resolved uncertain lock once ai_device is verified clean
        let _ = state.db.update_workflow_state(
            &wf.workflow.id,
            wf.workflow.state,
            &wf.workflow.subphase,
            "",
            None,
            None,
        );
    }

    let updated = state
        .db
        .get_workflow(&wf.workflow.id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;

    let unfinished_steps: Vec<String> = updated
        .steps
        .iter()
        .filter(|s| {
            s.enabled
                && !matches!(
                    s.state,
                    WorkflowStepState::Done | WorkflowStepState::Skipped
                )
        })
        .map(|s| s.step_key.clone())
        .collect();
    let verified_done_steps: Vec<String> = updated
        .steps
        .iter()
        .filter(|s| s.enabled && s.state == WorkflowStepState::Done)
        .map(|s| s.step_key.clone())
        .collect();

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "workflows_enabled": state.workflows_enabled(),
            "interrupted_after_crash": interrupted_after_crash,
            "device_blocked": device_unfinished.is_some(),
            "device_operation": device_unfinished.map(|o| json!({"id": o.id, "kind": o.kind.as_str(), "state": o.state.as_str()})),
            "folder_recovery": folder_rec,
            "live_digest": live_digest,
            "drifted_steps": drifted_steps,
            "requires_new_preview": !drifted_steps.is_empty(),
            "verified_done_steps": verified_done_steps,
            "unfinished_steps": unfinished_steps,
            "live_pages": live_pages,
            "workflow": format_workflow_view(&updated, active),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 10. POST /ai/workflows/resume (MA-13.5 continue ONLY provably unfinished steps!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowResumeRequest {
    conversation_id: String,
    workflow_id: String,
    /// Must be true when disk inputs drifted and user explicitly reviewed dependent step recalculation.
    #[serde(default)]
    repreview_confirmed: bool,
}

pub(crate) async fn resume(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.workflows_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Продолжение сценариев отключено (--no-ai-workflows); сверка и доступ к готовым страницам сохранены",
        ));
    }
    let req: WorkflowResumeRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(wf) = state
        .db
        .get_workflow(&req.workflow_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Сценарий не найден",
        ));
    };

    if state.ai_sessions.workflows.is_active(&wf.workflow.id) {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Сценарий уже выполняется",
        ));
    }
    let dev_q = state.translator.llamacpp().device_status();
    if !wf.workflow.uncertain_reason.is_empty()
        || state
            .db
            .operations
            .current()
            .ok()
            .flatten()
            .is_some_and(|r| r.state == "unknown" || dev_q.owner.is_none())
    {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Продолжение запрещено из-за неопределённого эффекта — сначала выполните сверку",
        ));
    }

    let scope_val: Value =
        serde_json::from_str(&wf.workflow.scope_json).unwrap_or_else(|_| json!({}));
    let pages: Vec<String> = scope_val["pages"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (src_dir, out_dir) =
        chapter_book::paths(&state, &wf.workflow.folder_path, &wf.workflow.target_lang).map_err(
            |(code, axum::Json(v))| {
                ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
            },
        )?;
    let sd = src_dir.clone();
    let od = out_dir.clone();
    let pg = pages.clone();
    let (live_pages, live_digest) =
        tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
            .await
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let drifted_steps = detect_drifted_steps(&wf, &live_digest);
    if !drifted_steps.is_empty() && !req.repreview_confirmed {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Входные файлы или ревизии изменились; затронуты шаги: {}. Выполните новый просмотр и подтвердите пересчёт (repreview_confirmed=true).",
                drifted_steps.join(", ")
            ),
        ));
    }

    // Reset drifted dependent steps (and any stopped/failed steps) to Queued while PRESERVING
    // verified unaffected `Done` steps (zero duplicate work!).
    let mut reset_steps = Vec::new();
    for s in &wf.steps {
        if !s.enabled {
            continue;
        }
        let must_recompute = drifted_steps.contains(&s.step_key)
            || matches!(
                s.state,
                WorkflowStepState::Stopped | WorkflowStepState::Failed | WorkflowStepState::Partial
            );
        if must_recompute {
            reset_steps.push(s.step_key.clone());
            let _ = state.db.update_step(
                &wf.workflow.id,
                &s.step_key,
                &StepUpdatePatch {
                    state: Some(WorkflowStepState::Queued),
                    input_version_hash: Some(live_digest.clone()),
                    error_text: Some(String::new()),
                    ..Default::default()
                },
            );
        }
    }

    if !drifted_steps.is_empty() {
        let mut next_scope = scope_val;
        next_scope["scope_digest"] = json!(live_digest);
        next_scope["live_pages"] = json!(live_pages);
        if let Ok(plan) = serde_json::from_str::<WorkflowPlanSpec>(&wf.workflow.plan_json) {
            let page_revs: Vec<(String, u64)> = live_pages
                .iter()
                .map(|r| {
                    (
                        r["page"].as_str().unwrap_or("").to_string(),
                        r["revision"].as_u64().unwrap_or(0),
                    )
                })
                .collect();
            let new_hash = canonical_plan_hash(
                &plan,
                &chapter_book::snapshot::path_key(&src_dir.to_string_lossy()),
                &pages,
                &page_revs,
            );
            let _ = state.db.update_workflow_reconciled_scope(
                &wf.workflow.id,
                &next_scope.to_string(),
                &new_hash,
            );
        }
    }

    let _ = state.db.update_workflow_state(
        &wf.workflow.id,
        WorkflowState::Running,
        "resuming",
        "",
        None,
        None,
    );
    spawn_workflow_task(state.clone(), wf.workflow.id.clone());

    let updated = state
        .db
        .get_workflow(&wf.workflow.id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    let active = state.ai_sessions.workflows.is_active(&updated.workflow.id);
    Ok(no_store_json(
        StatusCode::ACCEPTED,
        json!({
            "status": "accepted",
            "recalculated_steps": reset_steps,
            "workflow": format_workflow_view(&updated, active),
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::planner::*;

    #[test]
    fn ma13_chat_and_button_produce_identical_canonical_plan_for_section1_request() {
        let chat_req = "Переведи открытую главу на русский, сохрани обращения, покажи сомнительные места, предложи варианты удаления крупных звуков и отдельно напиши аннотацию без спойлеров, синопсис и связный пересказ.";
        let from_chat =
            parse_chat_workflow_request(chat_req, "ru", Some("01.png".into()), None).unwrap();
        let from_button = build_preset_plan(
            WorkflowPreset::FullProcessing,
            WorkflowOptions {
                target_lang: "ru".into(),
                preserve_address: true,
                include_qa: true,
                sfx_policy: SfxPolicy::ProposeRemove,
                story_types: vec!["annotation".into(), "synopsis".into(), "retelling".into()],
                boundary_page: Some("01.png".into()),
                use_memory: false,
                series_id: None,
                use_vision: false,
                use_artist: false,
                update_memory: false,
                allow_partial: false,
                export_report: true,
            },
        );
        assert_eq!(from_chat, from_button);
        let h_chat = canonical_plan_hash(
            &from_chat,
            "ch01",
            &["01.png".into()],
            &[("01.png".into(), 1)],
        );
        let h_btn = canonical_plan_hash(
            &from_button,
            "ch01",
            &["01.png".into()],
            &[("01.png".into(), 1)],
        );
        assert_eq!(h_chat, h_btn);
    }

    #[test]
    fn ma13_validator_rejects_cycles_forbidden_kinds_and_flags_unavailable_steps() {
        // 1. Rejects shell/code in chat
        assert!(
            parse_chat_workflow_request("Переведи и запусти shell rm -rf", "ru", None, None)
                .is_err()
        );
        assert!(
            parse_chat_workflow_request("Используй comfy_graph для ретуши", "ru", None, None)
                .is_err()
        );

        // 2. Rejects cycle in DAG & forbidden action_kind
        let mut plan = build_preset_plan(
            WorkflowPreset::CheckReadyChapter,
            WorkflowOptions::default(),
        );
        plan.steps[0].depends_on = vec!["phase5_control".into()];
        let ready_env = PlanReadiness {
            local_model_id: None,
            local_model_ready: false,
            model_reason: Some("select_gguf".into()),
            device_uncertain_review: None,
            reading_enabled: true,
            actions_enabled: true,
            qa_enabled: true,
            layers_editor_enabled: true,
            smart_redraw_enabled: true,
            memory_enabled: true,
            memory_series_bound: false,
            vision_enabled: true,
            vision_verified: false,
            artist_available: false,
            artist_unavailable_reason: None,
            lama_available: false,
            free_disk_bytes: Some(1024 * 1024 * 1024),
            has_unsaved_edits: false,
            total_pages: 2,
            already_translated_pages: 2,
            pages_remaining_translate: 0,
            valid_page_names: vec!["01.png".into(), "02.png".into()],
        };
        let cyc = validate_workflow_plan(&plan, &ready_env);
        assert!(!cyc.valid);
        assert!(cyc.errors.iter().any(|e| e.contains("цикл")));

        // 3. Never silently skips unavailable Vision/Memory/Story model
        let mut full = build_preset_plan(
            WorkflowPreset::FullProcessing,
            WorkflowOptions {
                use_vision: true,
                use_memory: true,
                story_types: vec!["annotation".into(), "synopsis".into()],
                boundary_page: None,
                ..Default::default()
            },
        );
        full.steps[0].action_kind = "read_status".into();
        let res = validate_workflow_plan(&full, &ready_env);
        assert!(!res.valid);
        assert!(res.requires_plan_adjustment);
        assert!(res.unavailable_steps.len() >= 3);
    }
}
