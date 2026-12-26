//! MA-13.3, MA-13.4 & MA-13.5: Six-phase local workflow runner, single Story trigger ownership,
//! Phase 4 human-choice pause without GPU, X11 partial-status preservation, X12 safe stop,
//! and durable per-phase checkpoints/reports.
use super::planner::WorkflowPlanSpec;
use crate::{
    ai::{qa, selection, story},
    chapter_book,
    folder_job::{self, FolderControlCmd, TranslateFolderPayload},
    page_store as store,
    redraw_store::{available_disk_bytes, file_sha256, parse_page_redraw_candidates},
    AppState,
};
use miko_cleaner::detect_visual_candidates;
use miko_core::{
    atomic::StagedFile,
    storage::workflow::{
        StepUpdatePatch, WorkflowState, WorkflowStepRecord, WorkflowStepState, WorkflowWithSteps,
    },
    suggested_sfx_exclusions, TextBlock,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

const WORKFLOW_REPORTS_SUBDIR: &str = "workflow_reports";
/// MA-15.4: Bounded tile height for long-strip pages so RAM stays capped across series.
const MAX_WORKFLOW_STRIP_TILE_HEIGHT: u32 = 2048;
/// MA-15.4: Process and drop decoded page buffers strictly one page at a time.
const MAX_WORKFLOW_CONCURRENT_PAGE_BUFFERS: usize = 1;

/// RAII guard registering this workflow as the single owner of Story trigger for `(folder, lang)`,
/// suppressing early MA-04 `auto::after_translation` during Phase 3 (MA-13.3 / R07.7).
struct WorkflowStoryOwnerGuard {
    state: Arc<AppState>,
    folder: String,
    lang: String,
}

impl WorkflowStoryOwnerGuard {
    fn acquire(state: Arc<AppState>, folder: &str, lang: &str) -> Self {
        state.claim_workflow_story_owner(folder, lang);
        Self {
            state,
            folder: folder.to_string(),
            lang: lang.to_string(),
        }
    }
}

impl Drop for WorkflowStoryOwnerGuard {
    fn drop(&mut self) {
        self.state
            .release_workflow_story_owner(&self.folder, &self.lang);
    }
}

/// Captures a deterministic live digest of all target pages on disk (revision, source_sha256,
/// output_sha256, output_integrity, missing_blocks).
pub(super) fn inspect_pages_live_state(
    src_dir: &Path,
    out_dir: &Path,
    pages: &[String],
) -> Result<(Vec<Value>, String), String> {
    let manifest = store::read(out_dir).map_err(|e| format!("Ошибка манифеста: {e}"))?;
    let mut rows = Vec::with_capacity(pages.len());
    let mut hash_items = Vec::with_capacity(pages.len());
    for page_name in pages {
        let src_p = src_dir.join(page_name);
        if !src_p.is_file() {
            rows.push(json!({
                "page": page_name,
                "exists": false,
                "revision": 0,
                "source_sha256": "",
                "output_integrity": "missing_source",
                "translated_ready": false,
            }));
            hash_items.push((page_name.clone(), 0u64, String::new(), String::new()));
            continue;
        }
        let src_sha = file_sha256(&src_p).unwrap_or_default();
        let pval = &manifest["pages"][page_name];
        let rev = if pval.is_object() {
            store::revision(pval)
        } else {
            0
        };
        let integrity = store::inspect_output_state(out_dir, &manifest, page_name);
        let source_current = pval.is_object() && store::current(pval, &src_p);
        let info = if pval.is_object() {
            store::info(&manifest, page_name)
        } else {
            json!({"missing_blocks": 0})
        };
        let missing = info["missing_blocks"].as_u64().unwrap_or(0);
        let blocks_count = pval["blocks"].as_array().map_or(0, Vec::len);
        let out_sha = pval["output_sha256"].as_str().unwrap_or("").to_string();
        let translated_ready = rev > 0
            && source_current
            && missing == 0
            && matches!(
                integrity,
                store::OutputIntegrity::Verified | store::OutputIntegrity::LegacyOk
            );
        rows.push(json!({
            "page": page_name,
            "exists": true,
            "revision": rev,
            "source_sha256": src_sha,
            "output_sha256": out_sha,
            "output_integrity": integrity.as_str(),
            "source_current": source_current,
            "blocks_count": blocks_count,
            "missing_blocks": missing,
            "translated_ready": translated_ready,
        }));
        hash_items.push((page_name.clone(), rev, src_sha, out_sha));
    }
    hash_items.sort_by(|a, b| a.0.cmp(&b.0));
    let digest = hex::encode(Sha256::digest(
        serde_json::to_vec(&hash_items).unwrap_or_default(),
    ));
    Ok((rows, digest))
}

fn step_by_key<'a>(wf: &'a WorkflowWithSteps, key: &str) -> Option<&'a WorkflowStepRecord> {
    wf.steps.iter().find(|s| s.step_key == key)
}

fn step_is_done_or_skipped(step: Option<&WorkflowStepRecord>) -> bool {
    step.is_none_or(|s| {
        !s.enabled
            || matches!(
                s.state,
                WorkflowStepState::Done | WorkflowStepState::Skipped
            )
    })
}

fn check_cancelled(
    state: &AppState,
    wf_id: &str,
    cancel_flag: &AtomicBool,
    partial_any: bool,
) -> bool {
    if cancel_flag.load(Ordering::Acquire) || !state.workflows_enabled() {
        let _ = state.db.update_workflow_state(
            wf_id,
            WorkflowState::Stopped,
            "",
            "",
            None,
            Some(
                &json!({
                    "stopped": true,
                    "partial_before_stop": partial_any,
                    "unaccepted_drawings_published": false,
                })
                .to_string(),
            ),
        );
        return true;
    }
    false
}

/// Runs enabled unfinished phases of a workflow sequentially until either:
/// - Phase 4 enters `waiting_choice` (releases GPU, waits for user `/ai/workflows/decide`),
/// - `cancel_flag` requests stop (`subphase="stopping"` -> `stopped`), or
/// - All enabled phases finish (`done` or `partial` if any page/step had partial outcome).
pub(super) async fn execute_workflow_loop(
    state: Arc<AppState>,
    wf_id: String,
    cancel_flag: Arc<AtomicBool>,
) {
    let Some(loaded) = state.db.get_workflow(&wf_id).ok().flatten() else {
        return;
    };
    let Ok(plan) = serde_json::from_str::<WorkflowPlanSpec>(&loaded.workflow.plan_json) else {
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Failed,
            "",
            "",
            None,
            Some(&json!({"error": "Повреждён сохранённый план сценария"}).to_string()),
        );
        return;
    };
    let scope_val: Value =
        serde_json::from_str(&loaded.workflow.scope_json).unwrap_or_else(|_| json!({}));
    let pages: Vec<String> = scope_val["pages"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let Ok((src_dir, out_dir)) = chapter_book::paths(
        &state,
        &loaded.workflow.folder_path,
        &loaded.workflow.target_lang,
    ) else {
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Failed,
            "",
            "",
            None,
            Some(
                &json!({"error": "Папка главы недоступна или вне разрешённых корней"}).to_string(),
            ),
        );
        return;
    };

    // Single owner of Story trigger for this chapter while workflow is active (MA-13.3 / R07.7)
    let _story_owner = WorkflowStoryOwnerGuard::acquire(
        state.clone(),
        &loaded.workflow.folder_path,
        &loaded.workflow.target_lang,
    );

    let mut partial_any = loaded.workflow.state == WorkflowState::Partial
        || loaded
            .steps
            .iter()
            .any(|s| s.state == WorkflowStepState::Partial);

    let _ = state.db.update_workflow_state(
        &wf_id,
        WorkflowState::Running,
        "phase_1_check",
        "",
        None,
        None,
    );

    // ---- PHASE 1: Проверка ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase1_check")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        let _ = state.db.update_step(
            &wf_id,
            "phase1_check",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Running),
                mark_started: true,
                ..Default::default()
            },
        );
        let sd = src_dir.clone();
        let od = out_dir.clone();
        let pg = pages.clone();
        let check_res =
            tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

        match check_res {
            Ok((rows, digest)) => {
                let free_disk = available_disk_bytes(&out_dir);
                let missing_src = rows.iter().filter(|r| r["exists"] == false).count();
                let tampered = rows
                    .iter()
                    .filter(|r| r["output_integrity"] == "tampered_conflict")
                    .count();
                if missing_src > 0 || tampered > 0 {
                    let msg = format!(
                        "Проверка выявила проблемы: пропавших исходников {missing_src}, конфликтов выхода {tampered}"
                    );
                    let _ = state.db.update_step(
                        &wf_id,
                        "phase1_check",
                        &StepUpdatePatch {
                            state: Some(WorkflowStepState::Failed),
                            error_text: Some(msg.clone()),
                            checkpoint_json: Some(json!({"pages": rows}).to_string()),
                            ..Default::default()
                        },
                    );
                    let _ = state.db.update_workflow_state(
                        &wf_id,
                        WorkflowState::Failed,
                        "",
                        "",
                        None,
                        Some(&json!({"error": msg, "pages": rows}).to_string()),
                    );
                    return;
                }
                let _ = state.db.update_step(
                    &wf_id,
                    "phase1_check",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Done),
                        input_version_hash: Some(digest),
                        checkpoint_json: Some(json!({"pages": rows}).to_string()),
                        result_json: Some(
                            json!({
                                "pages_checked": rows.len(),
                                "free_disk_bytes": free_disk,
                                "plan_hash": loaded.workflow.plan_hash,
                            })
                            .to_string(),
                        ),
                        ..Default::default()
                    },
                );
            }
            Err(err) => {
                let _ = state.db.update_step(
                    &wf_id,
                    "phase1_check",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Failed),
                        error_text: Some(err.clone()),
                        ..Default::default()
                    },
                );
                let _ = state.db.update_workflow_state(
                    &wf_id,
                    WorkflowState::Failed,
                    "",
                    "",
                    None,
                    Some(&json!({"error": err}).to_string()),
                );
                return;
            }
        }
    }

    // Reload workflow state before Phase 2
    let loaded = match state.db.get_workflow(&wf_id).ok().flatten() {
        Some(w) => w,
        None => return,
    };

    // ---- PHASE 2: Чтение (OCR-сверка, кандидаты SFX/ретуши, защита до очистки) ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase2_read")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Running,
            "phase_2_read",
            "",
            None,
            None,
        );
        let _ = state.db.update_step(
            &wf_id,
            "phase2_read",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Running),
                mark_started: true,
                ..Default::default()
            },
        );

        let sd = src_dir.clone();
        let od = out_dir.clone();
        let pg = pages.clone();
        let sfx_pol = plan.options.sfx_policy;
        let plan_use_mem = plan.options.use_memory && state.memory_enabled();
        let plan_series_id = plan.options.series_id.clone();
        let st_mem_p2 = state.clone();
        let read_res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let manifest = store::read(&od).map_err(|e| e.to_string())?;
            let (_, live_digest) = inspect_pages_live_state(&sd, &od, &pg)?;
            let mut ocr_reused_pages = 0usize;
            let mut ocr_needed_pages = 0usize;
            let mut all_candidates = Vec::new();
            let mut sfx_protected_count = 0usize;

            for page_name in &pg {
                let src_p = sd.join(page_name);
                if !src_p.is_file() {
                    continue;
                }
                let pval = &manifest["pages"][page_name];
                let has_verified_ocr =
                    pval.is_object() && store::current(pval, &src_p) && pval["blocks"].is_array();
                if has_verified_ocr {
                    ocr_reused_pages += 1;
                } else {
                    ocr_needed_pages += 1;
                }
                let blocks: Vec<TextBlock> = if pval.is_object() {
                    serde_json::from_value(pval["blocks"].clone()).unwrap_or_default()
                } else {
                    Vec::new()
                };
                let manifest_cands = if pval.is_object() {
                    parse_page_redraw_candidates(pval)
                } else {
                    Vec::new()
                };
                let mut long_strip_pages_tiled = 0usize;
                if let Ok(img) = image::open(&src_p) {
                    let rgb = img.to_rgb8();
                    let (rw_img, rh_img) = rgb.dimensions();
                    let found = if rh_img > MAX_WORKFLOW_STRIP_TILE_HEIGHT {
                        long_strip_pages_tiled += 1;
                        let mut tiled_found = Vec::new();
                        let mut y0 = 0u32;
                        while y0 < rh_img {
                            let y1 = (y0 + MAX_WORKFLOW_STRIP_TILE_HEIGHT).min(rh_img);
                            let tile_h = y1 - y0;
                            let sub =
                                image::imageops::crop_imm(&rgb, 0, y0, rw_img, tile_h).to_image();
                            let tile_blocks: Vec<TextBlock> = blocks
                                .iter()
                                .filter(|b| b.bbox[3] > y0 as i32 && b.bbox[1] < y1 as i32)
                                .cloned()
                                .map(|mut b| {
                                    b.bbox[1] = (b.bbox[1] - y0 as i32).max(0);
                                    b.bbox[3] = (b.bbox[3] - y0 as i32).min(tile_h as i32);
                                    b
                                })
                                .collect();
                            for mut c in detect_visual_candidates(&sub, &tile_blocks, &[]) {
                                c.rect[1] += y0;
                                c.rect[3] += y0;
                                c.id = format!("{}_y{}", c.id, y0);
                                tiled_found.push(c);
                            }
                            y0 = y1;
                        }
                        tiled_found.extend(manifest_cands);
                        tiled_found
                    } else {
                        detect_visual_candidates(&rgb, &blocks, &manifest_cands)
                    };
                    drop(rgb); // Explicitly release page buffer before next page in series!
                    let excls = suggested_sfx_exclusions(&found, true);
                    sfx_protected_count += excls.len();
                    for c in found {
                        all_candidates.push(json!({
                            "page": page_name,
                            "candidate_id": c.id,
                            "kind": c.kind.as_str(),
                            "rect": c.rect,
                            "reason": c.reason,
                            "restricted_d05": c.kind.is_restricted_occluded(),
                            "sfx_protect_suggested": c.sfx_protect_suggested,
                            "source": c.source,
                        }));
                    }
                }
                let _ = long_strip_pages_tiled;
            }
            // MA-15.4: Attach permitted spoiler-safe Series Memory facts summary (never guesses/novelization)
            let permitted_memory_facts = if plan_use_mem {
                if let Some(ref sid) = plan_series_id {
                    st_mem_p2
                        .db
                        .list_all_series_facts(sid)
                        .map(|v| v.len())
                        .unwrap_or(0)
                } else {
                    0
                }
            } else {
                0
            };
            Ok(json!({
                "input_digest": live_digest,
                "ocr_reused_pages": ocr_reused_pages,
                "ocr_needed_pages": ocr_needed_pages,
                "sfx_policy": sfx_pol.as_str(),
                "sfx_protected_count": sfx_protected_count,
                "candidates_count": all_candidates.len(),
                "candidates": all_candidates,
                "permitted_memory_facts_count": permitted_memory_facts,
                "buffer_limits": {
                    "max_strip_tile_px": MAX_WORKFLOW_STRIP_TILE_HEIGHT,
                    "max_concurrent_page_buffers": MAX_WORKFLOW_CONCURRENT_PAGE_BUFFERS,
                },
            }))
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);

        match read_res {
            Ok(val) => {
                let in_hash = val["input_digest"].as_str().unwrap_or("").to_string();
                let _ = state.db.update_step(
                    &wf_id,
                    "phase2_read",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Done),
                        input_version_hash: Some(in_hash),
                        checkpoint_json: Some(val.to_string()),
                        result_json: Some(
                            json!({
                                "ocr_reused_pages": val["ocr_reused_pages"],
                                "ocr_needed_pages": val["ocr_needed_pages"],
                                "candidates_count": val["candidates_count"],
                                "sfx_protected_count": val["sfx_protected_count"],
                            })
                            .to_string(),
                        ),
                        ..Default::default()
                    },
                );
            }
            Err(err) => {
                let _ = state.db.update_step(
                    &wf_id,
                    "phase2_read",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Failed),
                        error_text: Some(err.clone()),
                        ..Default::default()
                    },
                );
                let _ = state.db.update_workflow_state(
                    &wf_id,
                    WorkflowState::Failed,
                    "",
                    "",
                    None,
                    Some(&json!({"error": err}).to_string()),
                );
                return;
            }
        }
    }

    let loaded = match state.db.get_workflow(&wf_id).ok().flatten() {
        Some(w) => w,
        None => return,
    };

    // ---- PHASE 3: Перевод (переиспользование готовых, слияние с активным запуском, local_only) ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase3_translate")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Running,
            "phase_3_translate",
            "",
            None,
            None,
        );
        let _ = state.db.update_step(
            &wf_id,
            "phase3_translate",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Running),
                mark_started: true,
                ..Default::default()
            },
        );

        let sd = src_dir.clone();
        let od = out_dir.clone();
        let pg = pages.clone();
        let live_state =
            tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

        let (rows, in_digest) = match live_state {
            Ok(v) => v,
            Err(err) => {
                let _ = state.db.update_step(
                    &wf_id,
                    "phase3_translate",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Failed),
                        error_text: Some(err.clone()),
                        ..Default::default()
                    },
                );
                let _ = state.db.update_workflow_state(
                    &wf_id,
                    WorkflowState::Failed,
                    "",
                    "",
                    None,
                    Some(&json!({"error": err}).to_string()),
                );
                return;
            }
        };

        let pending_files: Vec<String> = rows
            .iter()
            .filter(|r| r["translated_ready"] != true)
            .filter_map(|r| r["page"].as_str().map(ToString::to_string))
            .collect();
        let already_done_count = rows.len().saturating_sub(pending_files.len());

        if pending_files.is_empty() {
            // All target pages already translated and verified on disk -> ZERO duplicate OCR/translate!
            let _ = state.db.update_step(
                &wf_id,
                "phase3_translate",
                &StepUpdatePatch {
                    state: Some(WorkflowStepState::Done),
                    input_version_hash: Some(in_digest),
                    checkpoint_json: Some(
                        json!({
                            "already_done_pages": already_done_count,
                            "translated_now": 0,
                            "coalesced_run_id": Value::Null,
                        })
                        .to_string(),
                    ),
                    result_json: Some(
                        json!({
                            "skipped_already_done": already_done_count,
                            "translated_now": 0,
                            "status": "reused_verified",
                        })
                        .to_string(),
                    ),
                    ..Default::default()
                },
            );
        } else {
            // Check if a matching active folder job is ALREADY running for this (folder, lang) -> coalesce!
            let existing_run_id: Option<String> = {
                let st = state.folder_job.read().unwrap_or_else(|e| e.into_inner());
                let active = matches!(
                    st.status.as_str(),
                    "running" | "starting" | "paused" | "pause_requested" | "stopping"
                );
                let live_run = st.live.get("run_id").and_then(|v| v.as_str()).unwrap_or("");
                let src_key = chapter_book::snapshot::path_key(&src_dir.to_string_lossy());
                if active
                    && chapter_book::snapshot::path_key(&st.source_dir) == src_key
                    && st
                        .target_lang
                        .eq_ignore_ascii_case(&loaded.workflow.target_lang)
                    && !live_run.is_empty()
                {
                    Some(live_run.to_string())
                } else {
                    None
                }
            };

            let run_id_res: Result<(String, bool), String> = if let Some(rid) = existing_run_id {
                Ok((rid, true))
            } else {
                let pinned_local = selection(&state)
                    .ok()
                    .map(|p| format!("llamacpp::{}", p.model));
                let payload_res: Result<TranslateFolderPayload, String> =
                    serde_json::from_value(json!({
                        "folder_path": loaded.workflow.folder_path,
                        "target_lang": loaded.workflow.target_lang,
                        "skip_existing": true,
                        "force_retranslate": false,
                        "selected_files": pending_files,
                        "use_series_memory": plan.options.use_memory,
                        "series_id": plan.options.series_id,
                    }))
                    .map_err(|e| format!("Ошибка сборки параметров перевода: {e}"));
                match payload_res {
                    Ok(mut payload) => {
                        payload.enforce_local_only = true;
                        payload.pinned_local_model = pinned_local;
                        match folder_job::start_folder_job(state.clone(), payload) {
                            Ok(v) => Ok((v["run_id"].as_str().unwrap_or("").to_string(), false)),
                            Err((_, e)) => Err(e["detail"]
                                .as_str()
                                .unwrap_or("Не удалось запустить перевод главы")
                                .to_string()),
                        }
                    }
                    Err(err) => Err(err),
                }
            };

            match run_id_res {
                Ok((run_id, coalesced)) => {
                    let _ = state.db.update_workflow_state(
                        &wf_id,
                        WorkflowState::Running,
                        "phase_3_translate",
                        "",
                        Some(&run_id),
                        None,
                    );
                    let _ = state.db.update_step(
                        &wf_id,
                        "phase3_translate",
                        &StepUpdatePatch {
                            child_operation_id: Some(run_id.clone()),
                            input_version_hash: Some(in_digest.clone()),
                            ..Default::default()
                        },
                    );

                    // Wait for the child folder run while observing stop requests (X12)
                    let mut stop_sent = false;
                    let final_job_status: String;
                    let failed_files: Vec<String>;
                    loop {
                        if cancel_flag.load(Ordering::Acquire) && !stop_sent {
                            stop_sent = true;
                            // Show "останавливается" while agreed translated batches finish cleanly (MA-13.4 / X12)
                            let _ = state.db.update_workflow_state(
                                &wf_id,
                                WorkflowState::Running,
                                "stopping",
                                "",
                                Some(&run_id),
                                None,
                            );
                            let _ = folder_job::control_folder_run(
                                &state,
                                Some(&run_id),
                                FolderControlCmd::Stop,
                            );
                        }
                        let (status, ffiles) = {
                            let st = state.folder_job.read().unwrap_or_else(|e| e.into_inner());
                            (st.status.clone(), st.failed_files.clone())
                        };
                        if matches!(
                            status.as_str(),
                            "completed" | "partial" | "stopped" | "error" | "idle"
                        ) {
                            final_job_status = status;
                            failed_files = ffiles;
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(120)).await;
                    }

                    if stop_sent || final_job_status == "stopped" {
                        let _ = state.db.update_step(
                            &wf_id,
                            "phase3_translate",
                            &StepUpdatePatch {
                                state: Some(WorkflowStepState::Stopped),
                                result_json: Some(
                                    json!({
                                        "run_id": run_id,
                                        "coalesced": coalesced,
                                        "status": "stopped",
                                    })
                                    .to_string(),
                                ),
                                ..Default::default()
                            },
                        );
                        let _ = state.db.update_workflow_state(
                            &wf_id,
                            WorkflowState::Stopped,
                            "",
                            "",
                            Some(&run_id),
                            Some(
                                &json!({
                                    "stopped": true,
                                    "run_id": run_id,
                                    "unaccepted_drawings_published": false,
                                })
                                .to_string(),
                            ),
                        );
                        return;
                    }

                    let step_st = if final_job_status == "completed" && failed_files.is_empty() {
                        WorkflowStepState::Done
                    } else if final_job_status == "partial" {
                        partial_any = true;
                        WorkflowStepState::Partial
                    } else {
                        WorkflowStepState::Failed
                    };
                    let _ = state.db.update_step(
                        &wf_id,
                        "phase3_translate",
                        &StepUpdatePatch {
                            state: Some(step_st),
                            result_json: Some(
                                json!({
                                    "run_id": run_id,
                                    "coalesced": coalesced,
                                    "status": final_job_status,
                                    "skipped_already_done": already_done_count,
                                    "failed_files": failed_files,
                                })
                                .to_string(),
                            ),
                            error_text: (step_st == WorkflowStepState::Failed).then(|| {
                                format!("Перевод главы завершился со статусом '{final_job_status}'")
                            }),
                            ..Default::default()
                        },
                    );
                    if step_st == WorkflowStepState::Failed {
                        let _ = state.db.update_workflow_state(
                            &wf_id,
                            WorkflowState::Failed,
                            "",
                            "",
                            Some(&run_id),
                            Some(&json!({"error": "Ошибка фазы перевода", "failed_files": failed_files}).to_string()),
                        );
                        return;
                    }
                }
                Err(err) => {
                    let _ = state.db.update_step(
                        &wf_id,
                        "phase3_translate",
                        &StepUpdatePatch {
                            state: Some(WorkflowStepState::Failed),
                            error_text: Some(err.clone()),
                            ..Default::default()
                        },
                    );
                    let _ = state.db.update_workflow_state(
                        &wf_id,
                        WorkflowState::Failed,
                        "",
                        "",
                        None,
                        Some(&json!({"error": err}).to_string()),
                    );
                    return;
                }
            }
        }
    }

    let loaded = match state.db.get_workflow(&wf_id).ok().flatten() {
        Some(w) => w,
        None => return,
    };

    // ---- PHASE 4: Выбор (варианты ретуши и SFX, пауза БЕЗ удержания GPU!) ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase4_choice")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        // Pull Phase 2 candidates into Phase 4 durable proposals checkpoint
        let p2_chk: Value = step_by_key(&loaded, "phase2_read")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let candidates = p2_chk["candidates"].as_array().cloned().unwrap_or_default();
        let existing_p4_chk: Value = step_by_key(&loaded, "phase4_choice")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let decided_done = existing_p4_chk["confirmed_proceed"].as_bool() == Some(true);
        let (artist_now_avail, artist_unavail_reason, artist_ckpt, _) =
            crate::ai::artist::artist_availability(&state);
        // MA-15.4: If Artist profile was requested in plan but became disabled/unavailable,
        // force return to local Fast/Smart proposals after a new choice while preserving partial!
        let artist_profile_lost = plan.options.use_artist && !artist_now_avail;
        let prev_was_fallback =
            existing_p4_chk["artist_profile_fallback_to_local"].as_bool() == Some(true);
        if artist_profile_lost {
            partial_any = true;
        }
        let needs_new_local_choice = artist_profile_lost && !prev_was_fallback;

        if !decided_done || needs_new_local_choice {
            let sd = src_dir.clone();
            let od = out_dir.clone();
            let pg = pages.clone();
            let (_, live_digest) =
                tokio::task::spawn_blocking(move || inspect_pages_live_state(&sd, &od, &pg))
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .unwrap_or_default();

            let available_methods = if plan.options.use_artist && artist_now_avail {
                json!(["fast_auto", "smart_auto", "artist"])
            } else {
                json!(["fast_auto", "smart_auto"])
            };

            let mut proposals = Vec::new();
            for c in &candidates {
                let restricted = c["restricted_d05"].as_bool().unwrap_or(false);
                proposals.push(json!({
                    "id": c["candidate_id"],
                    "page": c["page"],
                    "kind": c["kind"],
                    "rect": c["rect"],
                    "reason": c["reason"],
                    "restricted_d05": restricted,
                    "available_methods": available_methods,
                    "manual_only_note": if restricted {
                        json!("Полосы и мозаика обрабатываются только вручную с подтверждением 18+ (D05)")
                    } else {
                        Value::Null
                    },
                    "decision": "pending",
                }));
            }
            let p4_checkpoint = json!({
                "proposals": proposals,
                "accepted_ids": existing_p4_chk["accepted_ids"].as_array().cloned().unwrap_or_default(),
                "rejected_ids": existing_p4_chk["rejected_ids"].as_array().cloned().unwrap_or_default(),
                "confirmed_proceed": false,
                "gpu_held": false,
                "artist_requested": plan.options.use_artist,
                "artist_profile_active": plan.options.use_artist && artist_now_avail,
                "artist_checkpoint": artist_ckpt,
                "artist_profile_fallback_to_local": artist_profile_lost,
                "artist_fallback_note": if artist_profile_lost {
                    json!(format!(
                        "Профиль Artist отключён ({}) — возвращены локальные предложения Fast/Smart, требуется новый выбор (частичный статус сохранён).",
                        artist_unavail_reason.unwrap_or_else(|| "ComfyUI недоступен".into())
                    ))
                } else {
                    Value::Null
                },
            });
            let _ = state.db.update_step(
                &wf_id,
                "phase4_choice",
                &StepUpdatePatch {
                    state: Some(WorkflowStepState::WaitingChoice),
                    input_version_hash: Some(live_digest),
                    checkpoint_json: Some(p4_checkpoint.to_string()),
                    result_json: Some(
                        json!({
                            "proposals_count": proposals.len(),
                            "gpu_held": false,
                            "awaiting_human_decision": true,
                        })
                        .to_string(),
                    ),
                    mark_started: true,
                    ..Default::default()
                },
            );
            // Pause workflow cleanly in `waiting_choice` — zero GPU held, survives tab close & restart!
            let _ = state.db.update_workflow_state(
                &wf_id,
                WorkflowState::WaitingChoice,
                "phase_4_choice",
                "",
                None,
                None,
            );
            return;
        }
    }

    let loaded = match state.db.get_workflow(&wf_id).ok().flatten() {
        Some(w) => w,
        None => return,
    };

    // ---- PHASE 5: Контроль (публикация подтверждённого, QA и перепроверка, связи QA → маска) ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase5_control")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Running,
            "phase_5_control",
            "",
            None,
            None,
        );
        let _ = state.db.update_step(
            &wf_id,
            "phase5_control",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Running),
                mark_started: true,
                ..Default::default()
            },
        );

        let p1_chk: Value = step_by_key(&loaded, "phase1_check")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let expected_src_shas: HashMap<String, String> = p1_chk["pages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| {
                Some((
                    p["page"].as_str()?.to_string(),
                    p["source_sha256"].as_str()?.to_string(),
                ))
            })
            .collect();

        let st_c = state.clone();
        let folder_c = loaded.workflow.folder_path.clone();
        let lang_c = loaded.workflow.target_lang.clone();
        let sd = src_dir.clone();
        let od = out_dir.clone();
        let pg = pages.clone();
        let run_qa = plan.options.include_qa && state.qa_enabled();

        let ctrl_res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let (rows, live_digest) = inspect_pages_live_state(&sd, &od, &pg)?;
            let mut conflicted_pages = Vec::new();
            let mut ok_pages = Vec::new();
            for row in &rows {
                let pname = row["page"].as_str().unwrap_or("");
                let cur_sha = row["source_sha256"].as_str().unwrap_or("");
                let integrity = row["output_integrity"].as_str().unwrap_or("");
                let src_changed = expected_src_shas
                    .get(pname)
                    .is_some_and(|exp| !exp.is_empty() && exp != cur_sha);
                if src_changed || integrity == "tampered_conflict" || row["exists"] == false {
                    conflicted_pages.push(json!({
                        "page": pname,
                        "reason": if src_changed {
                            "Исходник страницы изменился во время сценария (X03)"
                        } else if integrity == "tampered_conflict" {
                            "Обнаружена внешняя подмена файла вывода"
                        } else {
                            "Исходный файл отсутствует"
                        },
                    }));
                } else {
                    ok_pages.push(pname.to_string());
                }
            }

            let qa_summary = if run_qa {
                Some(qa::compute_workflow_qa_summary(
                    &st_c, &folder_c, &lang_c, &pg,
                )?)
            } else {
                None
            };

            Ok(json!({
                "input_digest": live_digest,
                "checked_pages": rows.len(),
                "ok_pages": ok_pages,
                "conflicted_pages": conflicted_pages,
                "qa": qa_summary,
            }))
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);

        match ctrl_res {
            Ok(val) => {
                let conflicts = val["conflicted_pages"].as_array().map_or(0, Vec::len);
                let step_st = if conflicts > 0 {
                    partial_any = true;
                    WorkflowStepState::Partial
                } else {
                    WorkflowStepState::Done
                };
                let _ = state.db.update_step(
                    &wf_id,
                    "phase5_control",
                    &StepUpdatePatch {
                        state: Some(step_st),
                        input_version_hash: Some(
                            val["input_digest"].as_str().unwrap_or("").to_string(),
                        ),
                        checkpoint_json: Some(val.to_string()),
                        result_json: Some(
                            json!({
                                "checked_pages": val["checked_pages"],
                                "conflicted_pages": val["conflicted_pages"],
                                "qa_findings_count": val["qa"]["findings_count"],
                                "qa_open_mask_links": val["qa"]["open_mask_links"],
                            })
                            .to_string(),
                        ),
                        ..Default::default()
                    },
                );
            }
            Err(err) => {
                let _ = state.db.update_step(
                    &wf_id,
                    "phase5_control",
                    &StepUpdatePatch {
                        state: Some(WorkflowStepState::Failed),
                        error_text: Some(err.clone()),
                        ..Default::default()
                    },
                );
                let _ = state.db.update_workflow_state(
                    &wf_id,
                    WorkflowState::Failed,
                    "",
                    "",
                    None,
                    Some(&json!({"error": err}).to_string()),
                );
                return;
            }
        }
    }

    let loaded = match state.db.get_workflow(&wf_id).ok().flatten() {
        Some(w) => w,
        None => return,
    };

    // ---- PHASE 6: Итог (перечтение книги, однократная «История», память, экспорт и отчёт) ----
    if !step_is_done_or_skipped(step_by_key(&loaded, "phase6_summary")) {
        if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
            return;
        }
        let _ = state.db.update_workflow_state(
            &wf_id,
            WorkflowState::Running,
            "phase_6_summary",
            "",
            None,
            None,
        );
        let _ = state.db.update_step(
            &wf_id,
            "phase6_summary",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Running),
                mark_started: true,
                ..Default::default()
            },
        );

        // 6a. Re-read live chapter book snapshot AFTER Phase 5!
        let st_snap = state.clone();
        let f_snap = loaded.workflow.folder_path.clone();
        let l_snap = loaded.workflow.target_lang.clone();
        let snap_res = tokio::task::spawn_blocking(move || {
            chapter_book::snapshot::read(&st_snap, &f_snap, &l_snap)
        })
        .await;
        let final_snapshot_version = match snap_res {
            Ok(Ok(s)) => s.version,
            _ => String::new(),
        };

        // 6b. Generate each requested Story kind ONCE (never duplicate already-generated editions!)
        let existing_p6_chk: Value = step_by_key(&loaded, "phase6_summary")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let mut story_results: HashMap<String, Value> = existing_p6_chk["story_results"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();

        for kind_code in &plan.options.story_types {
            if check_cancelled(&state, &wf_id, &cancel_flag, partial_any) {
                return;
            }
            if story_results.get(kind_code).is_some_and(|v| {
                v["status"] == "done"
                    && v["snapshot_version"].as_str() == Some(final_snapshot_version.as_str())
            }) {
                continue;
            }
            let gen_res = story::generate_story_for_workflow(
                state.clone(),
                &loaded.workflow.folder_path,
                &loaded.workflow.target_lang,
                &wf_id,
                kind_code,
                plan.options.boundary_page.clone(),
                plan.options.allow_partial,
            )
            .await;
            match gen_res {
                Ok(edition_info) => {
                    story_results.insert(
                        kind_code.clone(),
                        json!({
                            "status": "done",
                            "snapshot_version": final_snapshot_version,
                            "edition_id": edition_info["edition_id"],
                            "reused": edition_info["reused"],
                        }),
                    );
                }
                Err(reason) => {
                    partial_any = true;
                    story_results.insert(
                        kind_code.clone(),
                        json!({
                            "status": "partial",
                            "snapshot_version": final_snapshot_version,
                            "reason": reason,
                        }),
                    );
                }
            }
        }

        // 6c. MA-15.4: Series Memory update candidates (grounded strictly in re-read book, MA-05 confirm required!)
        let memory_update_summary = if plan.options.update_memory && state.memory_enabled() {
            if let Some(ref sid) = plan.options.series_id {
                let existing_cnt = state
                    .db
                    .list_all_series_facts(sid)
                    .map(|v| v.len())
                    .unwrap_or(0);
                json!({
                    "status": "ready_for_ma05_confirm",
                    "series_id": sid,
                    "snapshot_version": final_snapshot_version,
                    "existing_facts_count": existing_cnt,
                    "auto_mutated_without_confirm": false,
                    "note": "Книга главы пересчитана; новые факты памяти применяются через подтверждение MA-05 (без догадок и новеллизации).",
                })
            } else {
                json!({ "status": "skipped_no_series" })
            }
        } else {
            json!({ "status": "not_requested" })
        };

        // 6d. Persist atomic workflow report JSON in `<out_dir>/.miko/workflow_reports/<wf_id>.json`
        let p1_chk_r: Value = step_by_key(&loaded, "phase1_check")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let p2_chk_r: Value = step_by_key(&loaded, "phase2_read")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let p4_chk: Value = step_by_key(&loaded, "phase4_choice")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        let p5_chk: Value = step_by_key(&loaded, "phase5_control")
            .and_then(|s| serde_json::from_str(&s.checkpoint_json).ok())
            .unwrap_or_else(|| json!({}));
        if p4_chk["artist_profile_fallback_to_local"].as_bool() == Some(true) {
            partial_any = true;
        }

        let final_state = if partial_any {
            WorkflowState::Partial
        } else {
            WorkflowState::Done
        };
        let report_payload = json!({
            "schema_version": 1,
            "workflow_id": wf_id,
            "preset": plan.preset.as_str(),
            "entry_point": loaded.workflow.entry_point,
            "folder_path": loaded.workflow.folder_path,
            "target_lang": loaded.workflow.target_lang,
            "plan_hash": loaded.workflow.plan_hash,
            "final_snapshot_version": final_snapshot_version,
            "final_state": final_state.as_str(),
            "final_state_label": final_state.label_ru(),
            "partial_preserved": partial_any,
            "phase_versions": {
                "phase1_digest": p1_chk_r["input_digest"],
                "phase2_digest": p2_chk_r["input_digest"],
                "phase5_digest": p5_chk["input_digest"],
                "phase6_snapshot_version": final_snapshot_version,
            },
            "buffer_limits": p2_chk_r["buffer_limits"],
            "permitted_memory_facts_count": p2_chk_r["permitted_memory_facts_count"],
            "artist_profile_active": p4_chk["artist_profile_active"],
            "artist_profile_fallback_to_local": p4_chk["artist_profile_fallback_to_local"],
            "accepted_choices_count": p4_chk["accepted_ids"].as_array().map_or(0, Vec::len),
            "rejected_choices_count": p4_chk["rejected_ids"].as_array().map_or(0, Vec::len),
            "conflicted_pages": p5_chk["conflicted_pages"],
            "qa_findings_count": p5_chk["qa"]["findings_count"],
            "visual_qa_available": p5_chk["qa"]["visual_qa_available"],
            "visual_checked_pages": p5_chk["qa"]["visual_checked_pages"],
            "story_results": story_results,
            "memory_update_summary": memory_update_summary,
        });

        let mut report_file_path: Option<String> = None;
        if plan.options.export_report && state.allowed_roots.is_within_allowed_roots(&out_dir) {
            let rdir = out_dir.join(".miko").join(WORKFLOW_REPORTS_SUBDIR);
            if fs::create_dir_all(&rdir).is_ok() {
                let target = rdir.join(format!("wf_{wf_id}.json"));
                if let Ok(bytes) = serde_json::to_vec_pretty(&report_payload) {
                    if let Ok(staged) = StagedFile::new(&target, &bytes) {
                        if staged.commit().is_ok() {
                            report_file_path = Some(target.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }

        let p6_state = if story_results
            .values()
            .any(|v| v["status"] == "partial" || v["status"] == "failed")
        {
            WorkflowStepState::Partial
        } else {
            WorkflowStepState::Done
        };

        let mut final_report = report_payload;
        final_report["report_path"] = json!(report_file_path);

        let _ = state.db.update_step(
            &wf_id,
            "phase6_summary",
            &StepUpdatePatch {
                state: Some(p6_state),
                input_version_hash: Some(final_snapshot_version),
                checkpoint_json: Some(
                    json!({
                        "story_results": final_report["story_results"],
                        "report_path": report_file_path,
                    })
                    .to_string(),
                ),
                result_json: Some(final_report.to_string()),
                ..Default::default()
            },
        );

        // X11 invariant: successful export/report NEVER upgrades `partial` to `done`!
        let _ = state.db.update_workflow_state(
            &wf_id,
            final_state,
            "",
            "",
            None,
            Some(&final_report.to_string()),
        );
        return;
    }

    // All enabled steps were already finished; set final state cleanly (preserving partial!)
    let final_state = if partial_any {
        WorkflowState::Partial
    } else {
        WorkflowState::Done
    };
    let _ = state
        .db
        .update_workflow_state(&wf_id, final_state, "", "", None, None);
}

/// Computes which downstream steps became stale when page revisions or source files drifted on disk (MA-13.5).
pub(super) fn detect_drifted_steps(wf: &WorkflowWithSteps, live_digest: &str) -> Vec<String> {
    let mut drifted = HashSet::new();
    let mut p1_drifted = false;
    for s in &wf.steps {
        if !s.enabled {
            continue;
        }
        if matches!(
            s.state,
            WorkflowStepState::Done | WorkflowStepState::WaitingChoice | WorkflowStepState::Partial
        ) && !s.input_version_hash.is_empty()
            && s.input_version_hash != live_digest
        {
            drifted.insert(s.step_key.clone());
            if s.phase <= 2 {
                p1_drifted = true;
            }
        }
    }
    if p1_drifted {
        for s in &wf.steps {
            if s.enabled && s.phase >= 2 {
                drifted.insert(s.step_key.clone());
            }
        }
    }
    let mut out: Vec<String> = drifted.into_iter().collect();
    out.sort();
    out
}
